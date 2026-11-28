from __future__ import annotations

import datetime as dt

from tests.support import small_profile

from inference_benchmark.models import RequestRecord
from inference_benchmark.summary import build_summary

BASE = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def _iso(seconds: float) -> str:
    return (
        (BASE + dt.timedelta(seconds=seconds))
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _record(
    index: int,
    *,
    status: str = "success",
    start: float = 0.0,
    end: float = 0.1,
    output_tokens: int | None = 10,
    input_tokens: int | None = 5,
    ttft_ms: float | None = 20.0,
    itl: list[float] | None = None,
    e2e_ms: float | None = None,
    error_type: str | None = None,
    http_status: int | None = 200,
    warmup: bool = False,
    stream: bool = True,
) -> RequestRecord:
    latency = e2e_ms if e2e_ms is not None else (end - start) * 1000.0
    output_tps = (
        output_tokens / (latency / 1000.0) if output_tokens is not None and latency > 0 else None
    )
    return RequestRecord(
        request_id=f"req_{index:032x}",
        index=index,
        warmup=warmup,
        scheduled_at=_iso(start),
        started_at=_iso(start),
        completed_at=_iso(end),
        status=status,  # type: ignore[arg-type]
        http_status=http_status,
        error_type=error_type,
        model="mock-llm",
        endpoint="http://mock.test",
        stream=stream,
        input_mode="tokens",
        prompt_sha256="a" * 64,
        prompt_chars=128,
        requested_input_tokens=32,
        requested_output_tokens=64,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=(
            output_tokens + input_tokens
            if output_tokens is not None and input_tokens is not None
            else None
        ),
        input_tokens_source="usage" if input_tokens is not None else "unavailable",
        output_tokens_source="usage" if output_tokens is not None else "unavailable",
        usage_reported=output_tokens is not None or input_tokens is not None,
        ttft_ms=ttft_ms,
        ttft_status="measured" if ttft_ms is not None else "unavailable_no_content",
        itl_chunk_ms=itl or [],
        chunk_count=len(itl or []) + 1 if stream else 0,
        e2e_latency_ms=latency,
        output_tokens_per_second=output_tps,
    )


def test_aggregate_throughput_uses_wall_clock_window() -> None:
    records = [
        _record(
            index,
            start=index / 10.0,
            end=index / 10.0 + 0.1,
            output_tokens=10,
            input_tokens=5,
            e2e_ms=100.0,
            ttft_ms=20.0 + index,
            itl=[1.0, 2.0, 3.0],
        )
        for index in range(10)
    ]
    summary = build_summary(records, small_profile())
    assert summary["measurement_window"]["seconds"] == 1.0
    assert summary["throughput"]["output"]["total"] == 100
    assert summary["throughput"]["output"]["aggregate_per_second"] == 100.0
    assert summary["throughput"]["input"]["total"] == 50
    assert summary["throughput"]["input"]["aggregate_per_second"] == 50.0
    assert summary["counts"]["success"] == 10
    assert summary["rates"]["success"] == 1.0
    assert summary["latency"]["e2e_ms"]["count"] == 10
    assert summary["latency"]["ttft_ms"]["count"] == 10
    assert summary["latency"]["itl_ms"]["count"] == 30
    assert summary["per_request"]["output_tokens_per_second"]["count"] == 10
    assert summary["latency"]["e2e_ms"]["sample_status"] == "insufficient_samples"


def test_warmup_excluded() -> None:
    records = [
        _record(0, warmup=True, output_tokens=1000, start=0.0, end=10.0),
        _record(1, start=0.0, end=1.0, output_tokens=10, e2e_ms=1000.0),
    ]
    summary = build_summary(records, small_profile())
    assert summary["counts"]["total"] == 1
    assert summary["counts"]["warmup_excluded"] == 1
    assert summary["throughput"]["output"]["total"] == 10


def test_missing_usage_makes_aggregate_unavailable() -> None:
    records = [
        _record(0, start=0.0, end=0.5, output_tokens=10, input_tokens=5),
        _record(1, start=0.5, end=1.0, output_tokens=None, input_tokens=None, e2e_ms=500.0),
    ]
    summary = build_summary(records, small_profile())
    output = summary["throughput"]["output"]
    assert output["status"] == "unavailable_incomplete_usage"
    assert output["aggregate_per_second"] is None
    assert output["total"] is None
    assert output["measured_subset_total"] == 10
    assert output["measured_requests"] == 1
    assert any(
        "did not report usage.completion_tokens" in warning for warning in summary["warnings"]
    )
    assert summary["throughput"]["input"]["aggregate_per_second"] is None


def test_failures_and_errors_summary() -> None:
    records = [
        _record(0, start=0.0, end=0.2, output_tokens=10),
        _record(1, start=0.2, end=0.4, status="error", error_type="http_500", http_status=500),
        _record(
            2,
            start=0.4,
            end=0.6,
            status="cancelled",
            error_type="cancelled",
            http_status=None,
        ),
    ]
    summary = build_summary(records, small_profile())
    assert summary["counts"] == {
        "total": 3,
        "success": 1,
        "failure": 1,
        "cancelled": 1,
        "warmup_excluded": 0,
    }
    assert summary["rates"]["success"] == 1 / 3
    assert summary["http_status_counts"] == {"200": 1, "500": 1}
    assert summary["error_type_counts"]["http_500"] == 1
    assert summary["throughput"]["output"]["status"] == "measured"


def test_no_successful_requests() -> None:
    records = [
        _record(0, status="error", error_type="http_503", http_status=503),
    ]
    summary = build_summary(records, small_profile())
    assert summary["counts"]["success"] == 0
    assert summary["throughput"]["output"]["status"] == "unavailable_no_success"
    assert summary["throughput"]["output"]["aggregate_per_second"] is None
    assert summary["latency"]["e2e_ms"]["count"] == 0
    assert any("No successful measured requests" in warning for warning in summary["warnings"])


def test_nonstream_warning_and_ttft_unavailable() -> None:
    records = [_record(0, stream=False, ttft_ms=None, start=0.0, end=0.5)]
    summary = build_summary(records, small_profile(stream=False))
    assert summary["stream"] is False
    assert summary["latency"]["ttft_ms"]["count"] == 0
    assert any("non-streaming" in warning for warning in summary["warnings"])


def test_itl_flattened_across_requests() -> None:
    records = [
        _record(0, itl=[1.0, 2.0], end=0.5),
        _record(1, itl=[3.0], end=1.0),
    ]
    summary = build_summary(records, small_profile())
    assert summary["latency"]["itl_ms"]["count"] == 3
    assert summary["latency"]["itl_ms"]["median"] == 2.0


def test_queue_time_is_unavailable() -> None:
    summary = build_summary([_record(0)], small_profile())
    assert summary["queue_time"]["status"] == "unavailable"
    assert "endpoint" in summary["queue_time"]["reason"].lower()


def test_provenance_does_not_claim_estimated_tokens() -> None:
    summary = build_summary([_record(0)], small_profile())
    assert "never estimated" in summary["provenance"]["token_counts"]
    assert "chunk" in summary["provenance"]["itl"]


def test_aggregate_not_confused_with_per_request() -> None:
    summary = build_summary([_record(0)], small_profile())
    assert "aggregate_per_second" in summary["throughput"]["output"]
    assert "aggregate_per_second" not in summary["per_request"]["output_tokens_per_second"]
