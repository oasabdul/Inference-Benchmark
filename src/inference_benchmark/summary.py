"""Aggregate summary construction with honest missing-data handling."""

from __future__ import annotations

from collections import Counter
from typing import Any

from inference_benchmark.config import BenchmarkProfile
from inference_benchmark.models import RequestRecord
from inference_benchmark.stats import safe_ratio, summarize
from inference_benchmark.util import parse_iso


def _window(records: list[RequestRecord]) -> dict[str, Any]:
    if not records:
        return {"start": None, "end": None, "seconds": None}
    starts = [parse_iso(record.started_at) for record in records]
    ends = [parse_iso(record.completed_at) for record in records]
    start = min(starts)
    end = max(ends)
    seconds = max(0.0, (end - start).total_seconds())
    return {
        "start": start.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        "end": end.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        "seconds": seconds,
    }


def _tokens_summary(
    records: list[RequestRecord],
    attribute: str,
    window_seconds: float | None,
    success_count: int,
) -> dict[str, Any]:
    values = [
        getattr(record, attribute) for record in records if getattr(record, attribute) is not None
    ]
    measured_requests = len(values)
    complete = success_count > 0 and measured_requests == success_count
    measured_total = sum(values) if values else None
    if success_count == 0:
        status = "unavailable_no_success"
        total = None
        rate = None
    elif not complete:
        status = "unavailable_incomplete_usage"
        total = None
        rate = None
    elif window_seconds is None or window_seconds <= 0:
        status = "unavailable_zero_window"
        total = measured_total
        rate = None
    else:
        status = "measured"
        total = measured_total
        rate = (measured_total or 0) / window_seconds
    return {
        "total": total,
        "measured_subset_total": measured_total,
        "measured_requests": measured_requests,
        "successful_requests": success_count,
        "complete": complete,
        "status": status,
        "aggregate_per_second": rate,
    }


def build_summary(records: list[RequestRecord], profile: BenchmarkProfile) -> dict[str, Any]:
    measured = [record for record in records if not record.warmup]
    warmup_count = len(records) - len(measured)
    statuses = Counter(record.status for record in measured)
    success_records = [record for record in measured if record.status == "success"]
    success_count = len(success_records)
    total = len(measured)
    window = _window(measured)
    seconds = window["seconds"]

    e2e_summary = summarize((record.e2e_latency_ms for record in success_records), unit="ms")
    ttft_summary = summarize(
        (record.ttft_ms for record in success_records if record.ttft_ms is not None),
        unit="ms",
    )
    itl_values = [interval for record in success_records for interval in record.itl_chunk_ms]
    itl_summary = summarize(itl_values, unit="ms")
    per_request_tps = summarize(
        (
            record.output_tokens_per_second
            for record in success_records
            if record.output_tokens_per_second is not None
        ),
        unit="tokens/s",
    )

    output = _tokens_summary(success_records, "output_tokens", seconds, success_count)
    input_tokens = _tokens_summary(success_records, "input_tokens", seconds, success_count)

    warnings: list[str] = []
    for label, metric in (
        ("End-to-end latency", e2e_summary),
        ("TTFT", ttft_summary),
        ("ITL chunk intervals", itl_summary),
        ("Per-request output tokens/s", per_request_tps),
    ):
        if metric.get("warning"):
            warnings.append(f"{label}: {metric['warning']}")
    if output["status"] == "unavailable_incomplete_usage":
        warnings.append(
            "Aggregate output throughput is unavailable because at least one successful "
            "request did not report usage.completion_tokens. No token count was estimated."
        )
    if input_tokens["status"] == "unavailable_incomplete_usage":
        warnings.append(
            "Aggregate input throughput is unavailable because at least one successful "
            "request did not report usage.prompt_tokens. No token count was estimated."
        )
    if not profile.spec.stream:
        warnings.append(
            "The profile uses non-streaming responses: TTFT and inter-token latency are "
            "unavailable by construction. End-to-end latency remains measured."
        )
    if success_count == 0:
        warnings.append("No successful measured requests were recorded.")

    http_statuses = Counter(
        record.http_status for record in measured if record.http_status is not None
    )
    error_types = Counter(record.error_type for record in measured if record.error_type is not None)
    statuses_payload = {
        "total": total,
        "success": statuses.get("success", 0),
        "failure": statuses.get("error", 0),
        "cancelled": statuses.get("cancelled", 0),
        "warmup_excluded": warmup_count,
    }
    return {
        "schema_version": "1.0",
        "profile": profile.metadata.name,
        "stream": profile.spec.stream,
        "arrival_mode": profile.spec.arrival.mode,
        "counts": statuses_payload,
        "rates": {
            "success": safe_ratio(statuses.get("success", 0), total),
            "failure": safe_ratio(statuses.get("error", 0), total),
            "cancelled": safe_ratio(statuses.get("cancelled", 0), total),
        },
        "measurement_window": window,
        "throughput": {
            "output": output,
            "input": input_tokens,
            "successful_requests_per_second": safe_ratio(success_count, seconds),
            "attempted_requests_per_second": safe_ratio(total, seconds),
            "window_seconds": seconds,
        },
        "latency": {
            "e2e_ms": e2e_summary,
            "ttft_ms": ttft_summary,
            "itl_ms": itl_summary,
        },
        "per_request": {"output_tokens_per_second": per_request_tps},
        "http_status_counts": {str(key): value for key, value in sorted(http_statuses.items())},
        "error_type_counts": dict(sorted(error_types.items())),
        "queue_time": {
            "status": "unavailable",
            "reason": (
                "The benchmark does not infer endpoint queue time from client scheduling "
                "delay. Queue time would require an endpoint-exposed metric."
            ),
        },
        "provenance": {
            "latency": "measured with a local monotonic clock",
            "token_counts": "server usage object only; never estimated",
            "aggregate_throughput": (
                "reported token totals divided by the measured wall-clock window"
            ),
            "itl": "intervals between SSE content chunks, not token boundaries",
        },
        "notes": [
            "ITL is measured between SSE content chunks; one chunk may contain multiple tokens.",
            "Client scheduling delay is recorded per request but is not endpoint queue time.",
            "Percentiles are descriptive. Fewer than 100 samples produce a warning; fewer "
            "than 20 are marked insufficient_samples.",
        ],
        "warnings": warnings,
    }
