from __future__ import annotations

import time
from typing import cast

import httpx
import pytest

from inference_benchmark import loadgen
from inference_benchmark.loadgen import (
    ExecutorOptions,
    RequestExecutor,
    RequestSpec,
    run_open_loop,
)
from inference_benchmark.models import RequestRecord
from inference_benchmark.prompts import PromptSpec


def _executor(
    handler: httpx.MockTransport,
    sink: list[RequestRecord],
    *,
    stream: bool = False,
) -> RequestExecutor:
    client = httpx.AsyncClient(transport=handler, trust_env=False)
    return RequestExecutor(
        client,
        ExecutorOptions(
            url="http://mock.test/v1/chat/completions",
            endpoint_label="http://mock.test",
            model="mock-llm",
            stream=stream,
            max_tokens=8,
            timeout_seconds=5.0,
            include_usage=True,
            temperature=0.0,
            seed=9,
        ),
        sink,
    )


def _spec() -> RequestSpec:
    return RequestSpec(
        index=0,
        warmup=False,
        prompt=PromptSpec(text="hello", mode="text", requested_input_tokens=None),
    )


async def test_oversized_nonstream_response_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    body = b'{"id":"x","choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]}'
    monkeypatch.setattr(loadgen, "SUCCESS_BODY_LIMIT", 16)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    sink: list[RequestRecord] = []
    executor = _executor(transport, sink)

    record = await executor.execute(_spec(), time.perf_counter())
    await executor.client.aclose()

    assert record is sink[-1]
    assert record.status == "error"
    assert record.http_status == 200
    assert record.error_type == "response_too_large"
    assert "16-byte safety limit" in (record.error_message or "")
    assert record.output_tokens is None


async def test_invalid_nonstream_json_is_error() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"not json"))
    sink: list[RequestRecord] = []
    executor = _executor(transport, sink)

    record = await executor.execute(_spec(), time.perf_counter())
    await executor.client.aclose()

    assert record.status == "error"
    assert record.http_status == 200
    assert record.error_type == "invalid_response"
    assert "invalid JSON" in (record.error_message or "")
    assert record.output_tokens is None


async def test_http_error_string_envelope_uses_server_message() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(429, json={"error": "rate limited"})
    )
    sink: list[RequestRecord] = []
    executor = _executor(transport, sink)

    record = await executor.execute(_spec(), time.perf_counter())
    await executor.client.aclose()

    assert record.status == "error"
    assert record.http_status == 429
    assert record.error_type == "http_429"
    assert record.error_code is None
    assert record.error_message == "rate limited"


@pytest.mark.parametrize("rate", [0.0, -1.0])
async def test_open_loop_rejects_nonpositive_rate(rate: float) -> None:
    executor = cast(RequestExecutor, None)
    with pytest.raises(ValueError, match="positive"):
        await run_open_loop(executor, [], rate_per_second=rate, concurrency=1)
