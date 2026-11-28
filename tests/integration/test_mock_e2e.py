"""In-process mock end-to-end tests (no GPU and no external service)."""

from __future__ import annotations

from pathlib import Path

from tests.support import resolved_profile

from inference_benchmark.mock_server import MockOpenAIServer, MockServerConfig
from inference_benchmark.runner import RunOptions, run_benchmark


def test_open_loop_run_end_to_end(tmp_path: Path) -> None:
    with MockOpenAIServer(config=MockServerConfig(ttft_ms=1.0, itl_ms=0.1)) as server:
        profile = resolved_profile(
            server.base_url,
            num_requests=5,
            warmup_requests=1,
            concurrency=2,
            arrival={"mode": "open", "rate_per_second": 25.0},
            input={"mode": "tokens", "tokens": 16, "text": None, "texts": None},
            output={"max_tokens": 4},
            stream=True,
        )
        result = run_benchmark(
            profile,
            RunOptions(
                output_dir=tmp_path / "runs",
                config_source="in-process-mock",
                command=["inference-benchmark", "run"],
            ),
        )
    assert result.status == "success"
    assert result.summary["arrival_mode"] == "open"
    assert result.summary["counts"]["total"] == 5
    assert result.summary["counts"]["warmup_excluded"] == 1
    assert result.run_dir is not None
    assert (result.run_dir / "run.json").exists()
    assert (result.run_dir / "report.html").exists()
    assert all(record.client_queue_ms >= 0 for record in result.measured_records)
    assert result.summary["throughput"]["output"]["aggregate_per_second"] is not None
