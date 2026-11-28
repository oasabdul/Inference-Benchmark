from __future__ import annotations

import asyncio
import shutil
import time

import httpx
import pytest
from tests.support import resolved_profile

from inference_benchmark.errors import EndpointUnavailableError
from inference_benchmark.loadgen import (
    ExecutorOptions,
    RequestExecutor,
    RequestSpec,
    run_closed_loop,
    run_open_loop,
)
from inference_benchmark.mock_server import MockOpenAIServer, MockServerConfig
from inference_benchmark.models import RequestRecord
from inference_benchmark.prompts import PromptSpec
from inference_benchmark.runner import RunOptions, chat_completions_url, run_benchmark


async def _execute(
    server: MockOpenAIServer,
    *,
    prompt: str = "hello",
    stream: bool = True,
    max_tokens: int = 8,
    timeout: float = 5.0,
    include_usage: bool = True,
    sink: list[RequestRecord] | None = None,
) -> RequestRecord:
    sink = sink if sink is not None else []
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), trust_env=False) as client:
        executor = RequestExecutor(
            client,
            ExecutorOptions(
                url=chat_completions_url(server.base_url),
                endpoint_label=server.base_url,
                model="mock-llm",
                stream=stream,
                max_tokens=max_tokens,
                timeout_seconds=timeout,
                include_usage=include_usage,
                temperature=0.0,
                seed=3,
            ),
            sink,
        )
        spec = RequestSpec(
            index=0,
            warmup=False,
            prompt=PromptSpec(text=prompt, mode="text", requested_input_tokens=None),
        )
        await executor.execute(spec, time.perf_counter())
    return sink[-1]


async def test_streaming_success_measurements() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=15.0, itl_ms=1.0)) as server:
        record = await _execute(server, max_tokens=8)
    assert record.status == "success"
    assert record.http_status == 200
    assert record.output_tokens == 8
    assert record.output_tokens_source == "usage"
    assert record.input_tokens is not None
    assert record.input_tokens_source == "usage"
    assert record.usage_reported is True
    assert record.chunk_count == 8
    assert len(record.itl_chunk_ms) == 7
    assert len(record.chunk_times_ms) == 8
    assert record.chunk_times_ms[0] == pytest.approx(record.ttft_ms)
    assert record.chunk_times_ms[-1] <= record.e2e_latency_ms
    assert record.itl_unit == "sse_content_chunk"
    assert record.ttft_status == "measured"
    assert record.ttft_ms is not None and record.ttft_ms >= 5.0
    assert record.e2e_latency_ms > record.ttft_ms
    assert record.output_tokens_per_second is not None and record.output_tokens_per_second > 0
    assert record.finish_reason == "length"
    assert record.sse_event_count >= 9


async def test_streaming_does_not_store_prompt_text() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, prompt="PROMPT_SECRET_XYZ", max_tokens=3)
    dumped = str(record.model_dump())
    assert "PROMPT_SECRET_XYZ" not in dumped
    assert record.prompt_sha256 in dumped


async def test_nonstream_success_has_no_ttft_or_itl() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, stream=False, max_tokens=5)
    assert record.status == "success"
    assert record.output_tokens == 5
    assert record.ttft_ms is None
    assert record.ttft_status == "unavailable_non_streaming"
    assert record.itl_chunk_ms == []
    assert record.chunk_count == 0
    assert record.e2e_latency_ms > 0


async def test_missing_usage_marks_tokens_unavailable() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, prompt="__NO_USAGE__", max_tokens=4)
    assert record.status == "success"
    assert record.output_tokens is None
    assert record.input_tokens is None
    assert record.output_tokens_source == "unavailable"
    assert record.usage_reported is False
    assert record.output_tokens_per_second is None


async def test_include_usage_false_omits_usage() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, max_tokens=4, include_usage=False)
    assert record.status == "success"
    assert record.output_tokens is None


async def test_http_500_is_recorded_not_retried() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, prompt="__HTTP_500__", max_tokens=4)
    assert record.status == "error"
    assert record.http_status == 500
    assert record.error_type == "http_500"
    assert record.error_code == "mock_internal_error"
    assert "deliberate" in (record.error_message or "")
    assert record.output_tokens is None


async def test_malformed_sse_is_error() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        record = await _execute(server, prompt="__MALFORMED_SSE__", max_tokens=6)
    assert record.status == "error"
    assert record.error_type == "malformed_sse"
    assert record.chunk_count >= 1
    assert record.output_tokens is None


async def test_timeout_is_recorded() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=200.0, itl_ms=1.0)) as server:
        record = await _execute(server, prompt="__SLOW__", timeout=0.05)
    assert record.status == "error"
    assert record.error_type == "timeout"


async def test_cancellation_is_recorded_and_propagated() -> None:
    sink: list = []
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=250.0, itl_ms=1.0)) as server:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0), trust_env=False) as client:
            executor = RequestExecutor(
                client,
                ExecutorOptions(
                    url=chat_completions_url(server.base_url),
                    endpoint_label=server.base_url,
                    model="mock-llm",
                    stream=True,
                    max_tokens=4,
                    timeout_seconds=5.0,
                    include_usage=True,
                    temperature=0.0,
                    seed=4,
                ),
                sink,
            )
            spec = RequestSpec(
                index=0,
                warmup=False,
                prompt=PromptSpec(text="slow", mode="text", requested_input_tokens=None),
            )
            task = asyncio.create_task(executor.execute(spec, time.perf_counter()))
            await asyncio.sleep(0.04)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert len(sink) == 1
    assert sink[0].status == "cancelled"
    assert sink[0].error_type == "cancelled"


async def test_stream_drop_is_connection_error() -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.5)) as server:
        record = await _execute(server, prompt="__STREAM_DROP__", max_tokens=8)
    assert record.status == "error"
    assert record.error_type == "connection_error"


async def test_closed_loop_runs_all_requests() -> None:
    sink: list = []
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0), trust_env=False) as client:
            executor = RequestExecutor(
                client,
                ExecutorOptions(
                    url=chat_completions_url(server.base_url),
                    endpoint_label=server.base_url,
                    model="mock-llm",
                    stream=False,
                    max_tokens=3,
                    timeout_seconds=5.0,
                    include_usage=True,
                    temperature=0.0,
                    seed=5,
                ),
                sink,
            )
            specs = [
                RequestSpec(
                    index=index,
                    warmup=False,
                    prompt=PromptSpec(text="hello", mode="text", requested_input_tokens=None),
                )
                for index in range(6)
            ]
            await run_closed_loop(executor, specs, concurrency=3)
    assert len(sink) == 6
    assert all(record.status == "success" for record in sink)
    assert {record.index for record in sink} == set(range(6))


async def test_open_loop_schedules_requests() -> None:
    sink: list = []
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0), trust_env=False) as client:
            executor = RequestExecutor(
                client,
                ExecutorOptions(
                    url=chat_completions_url(server.base_url),
                    endpoint_label=server.base_url,
                    model="mock-llm",
                    stream=False,
                    max_tokens=3,
                    timeout_seconds=5.0,
                    include_usage=True,
                    temperature=0.0,
                    seed=6,
                ),
                sink,
            )
            specs = [
                RequestSpec(
                    index=index,
                    warmup=False,
                    prompt=PromptSpec(text="hello", mode="text", requested_input_tokens=None),
                )
                for index in range(5)
            ]
            await run_open_loop(executor, specs, rate_per_second=50.0, concurrency=2)
    assert len(sink) == 5
    assert all(record.status == "success" for record in sink)
    assert all(record.client_queue_ms >= 0 for record in sink)


def test_endpoint_unavailable(tmp_path) -> None:
    profile = resolved_profile("http://127.0.0.1:1", num_requests=1, warmup_requests=0)
    with pytest.raises(EndpointUnavailableError):
        run_benchmark(
            profile,
            RunOptions(output_dir=tmp_path / "runs", config_source="test"),
        )


def test_full_run_against_mock(tmp_path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.2)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=5,
            warmup_requests=1,
            concurrency=2,
            input={"mode": "tokens", "tokens": 16, "text": None, "texts": None},
            output={"max_tokens": 6},
        )
        result = run_benchmark(
            profile,
            RunOptions(
                output_dir=tmp_path / "runs",
                config_source="test",
                command=["inference-benchmark", "run", "--profile", "test-profile"],
                extra_warnings=["test warning"],
                api_key="super-secret-token",
            ),
        )
    assert result.status == "success"
    assert result.run_dir is not None and result.run_dir.exists()
    assert result.run_dir.joinpath("run.json").exists()
    assert result.run_dir.joinpath("report.html").exists()
    assert result.run_dir.joinpath("requests.jsonl").exists()
    assert result.run_dir.joinpath("requests.csv").exists()
    assert result.run_dir.joinpath("summary.csv").exists()
    assert result.summary["counts"]["total"] == 5
    assert result.summary["counts"]["warmup_excluded"] == 1
    assert result.manifest["runtime"]["engine"] == "mock-openai"
    assert "test warning" in result.warnings
    assert any("mock inference engine" in warning for warning in result.warnings)
    text = result.run_dir.joinpath("run.json").read_text()
    assert "super-secret-token" not in text
    html = result.run_dir.joinpath("report.html").read_text()
    assert "super-secret-token" not in html


def test_full_run_nonstream(tmp_path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=3,
            warmup_requests=0,
            concurrency=1,
            stream=False,
            output={"max_tokens": 4},
        )
        result = run_benchmark(
            profile, RunOptions(output_dir=tmp_path / "runs", config_source="test")
        )
    assert result.status == "success"
    assert result.summary["latency"]["ttft_ms"]["count"] == 0
    assert any("non-streaming" in warning for warning in result.warnings)


def test_full_run_missing_usage(tmp_path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=2,
            warmup_requests=0,
            concurrency=1,
            input={"mode": "text", "text": "__NO_USAGE__", "tokens": None, "texts": None},
            output={"max_tokens": 4},
        )
        result = run_benchmark(
            profile, RunOptions(output_dir=tmp_path / "runs", config_source="test")
        )
    assert result.status == "success"
    assert result.summary["throughput"]["output"]["status"] == "unavailable_incomplete_usage"
    assert result.summary["throughput"]["output"]["aggregate_per_second"] is None
    assert any("did not report usage" in warning for warning in result.warnings)


def test_gpu_metrics_request_never_requires_a_gpu(tmp_path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=2,
            warmup_requests=0,
            concurrency=1,
            output={"max_tokens": 4},
        )
        result = run_benchmark(
            profile,
            RunOptions(
                output_dir=tmp_path / "runs",
                config_source="test",
                gpu_metrics=True,
                gpu_interval_seconds=0.05,
            ),
        )
    assert result.status == "success"
    assert result.telemetry["gpu"]["requested"] is True
    if shutil.which("nvidia-smi") is None:
        assert result.telemetry["gpu"]["available"] is False
        assert any("GPU telemetry was requested" in warning for warning in result.warnings)


def test_full_run_failed_status(tmp_path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=2,
            warmup_requests=0,
            concurrency=1,
            input={"mode": "text", "text": "__HTTP_500__", "tokens": None, "texts": None},
            output={"max_tokens": 4},
        )
        result = run_benchmark(
            profile, RunOptions(output_dir=tmp_path / "runs", config_source="test")
        )
    assert result.status == "failed"
    assert result.summary["counts"]["success"] == 0
    assert result.summary["counts"]["failure"] == 2
    assert result.run_dir is not None and (result.run_dir / "run.json").exists()
