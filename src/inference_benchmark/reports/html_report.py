"""Self-contained HTML run report."""

from __future__ import annotations

import html
from importlib import resources
from typing import Any

from jinja2 import Environment, pass_context, select_autoescape

from inference_benchmark import __version__
from inference_benchmark.models import RequestRecord, RunResult
from inference_benchmark.reports.svg import bar_series_svg, histogram_svg, line_series_svg


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "unavailable"
    return f"{float(value) * 100:.2f}%"


def _fmt_bytes(value: Any) -> str:
    if value is None:
        return "unavailable"
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024.0 or unit == "TiB":
            return f"{amount:.1f} {unit}"
        amount /= 1024.0
    return f"{amount:.1f} TiB"


def _short(value: str | None) -> str:
    if not value:
        return ""
    if len(value) <= 18:
        return value
    return value[:15] + "..."


def _status_class(value: str) -> str:
    return {"success": "ok", "error": "error", "cancelled": "warn"}.get(value, "")


@pass_context
def _static(_context: Any, path: str) -> str:
    return path


def _latency_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, label in (
        ("ttft_ms", "TTFT"),
        ("itl_ms", "ITL (chunk interval)"),
        ("e2e_ms", "End-to-end latency"),
    ):
        metric = summary.get("latency", {}).get(key, {})
        rows.append(
            {
                "name": label,
                "count": metric.get("count", 0),
                "median": metric.get("median"),
                "p90": metric.get("p90"),
                "p95": metric.get("p95"),
                "p99": metric.get("p99"),
                "min": metric.get("min"),
                "max": metric.get("max"),
                "sample_status": metric.get("sample_status", "no_samples"),
            }
        )
    return rows


def _throughput_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    throughput = summary.get("throughput", {})
    output = throughput.get("output", {})
    input_tokens = throughput.get("input", {})
    per_request = summary.get("per_request", {}).get("output_tokens_per_second", {})
    return [
        {
            "name": "Aggregate output tokens/s",
            "value": output.get("aggregate_per_second"),
            "unit": "tokens/s",
            "status": output.get("status"),
            "detail": (
                f"{_fmt(output.get('total'))} reported tokens across "
                f"{_fmt(output.get('successful_requests'))} successful requests"
            ),
        },
        {
            "name": "Aggregate input tokens/s",
            "value": input_tokens.get("aggregate_per_second"),
            "unit": "tokens/s",
            "status": input_tokens.get("status"),
            "detail": (
                f"{_fmt(input_tokens.get('total'))} reported tokens across "
                f"{_fmt(input_tokens.get('successful_requests'))} successful requests"
            ),
        },
        {
            "name": "Successful requests/s",
            "value": throughput.get("successful_requests_per_second"),
            "unit": "requests/s",
            "status": "measured",
            "detail": f"window {_fmt(throughput.get('window_seconds'))} s",
        },
        {
            "name": "Per-request output tokens/s",
            "value": per_request.get("median"),
            "unit": "tokens/s (median)",
            "status": "measured_subset",
            "detail": (
                "distribution over requests with reported completion_tokens; "
                f"n={_fmt(per_request.get('count', 0))}"
            ),
        },
    ]


def _record_rows(records: list[RequestRecord], limit: int = 200) -> list[dict[str, Any]]:
    measured = [record for record in records if not record.warmup]
    selected = measured[:limit]
    rows: list[dict[str, Any]] = []
    for record in selected:
        intervals = record.itl_chunk_ms
        median_itl = intervals[len(intervals) // 2] if intervals else None
        rows.append(
            {
                "request_id": _short(record.request_id),
                "index": record.index,
                "status": record.status,
                "status_class": _status_class(record.status),
                "http_status": record.http_status,
                "ttft_ms": record.ttft_ms,
                "itl_median_ms": median_itl,
                "e2e_ms": record.e2e_latency_ms,
                "output_tokens": record.output_tokens,
                "output_tokens_source": record.output_tokens_source,
                "tokens_per_second": record.output_tokens_per_second,
                "error_type": record.error_type,
                "warmup": record.warmup,
            }
        )
    return rows


def _throughput_buckets(summary: dict[str, Any], records: list[RequestRecord]) -> dict[str, Any]:
    output = summary.get("throughput", {}).get("output", {})
    window = summary.get("measurement_window", {})
    seconds = window.get("seconds")
    if output.get("status") != "measured" or not seconds or seconds <= 0:
        return {"available": False, "svg": "", "labels": []}
    success_records = [
        record
        for record in records
        if not record.warmup and record.status == "success" and record.output_tokens is not None
    ]
    if not success_records:
        return {"available": False, "svg": "", "labels": []}
    from inference_benchmark.util import parse_iso

    start = parse_iso(window["start"])
    bucket_count = min(12, max(4, int(seconds) + 1))
    bucket_width = seconds / bucket_count
    totals = [0] * bucket_count
    for record in success_records:
        elapsed = (parse_iso(record.completed_at) - start).total_seconds()
        index = min(bucket_count - 1, max(0, int(elapsed / bucket_width)))
        totals[index] += record.output_tokens or 0
    rates = [total / bucket_width for total in totals]
    labels = [f"{index * bucket_width:.1f}s" for index in range(bucket_count)]
    svg = bar_series_svg(
        labels,
        rates,
        title="Output throughput by completion bucket (derived)",
        unit="tokens/s",
    )
    return {"available": True, "svg": svg, "labels": labels, "bucket_seconds": bucket_width}


def _charts(run: RunResult) -> dict[str, Any]:
    summary = run.summary
    measured = [record for record in run.records if not record.warmup]
    success = [record for record in measured if record.status == "success"]
    e2e = [record.e2e_latency_ms for record in success]
    ttft = [record.ttft_ms for record in success if record.ttft_ms is not None]
    itl = [interval for record in success for interval in record.itl_chunk_ms]
    throughput = _throughput_buckets(summary, run.records)
    gpu_samples = run.telemetry.get("gpu", {}).get("samples", [])
    util = [
        sample["utilization_percent"]
        for sample in gpu_samples
        if sample.get("utilization_percent") is not None
    ]
    power = [
        sample["power_draw_w"] for sample in gpu_samples if sample.get("power_draw_w") is not None
    ]
    host_samples = run.telemetry.get("host", {}).get("samples", [])
    cpu = [
        sample["cpu_percent"] for sample in host_samples if sample.get("cpu_percent") is not None
    ]
    return {
        "throughput": throughput,
        "e2e": {
            "available": bool(e2e),
            "svg": histogram_svg(e2e, title="End-to-end latency distribution", unit="ms"),
        },
        "ttft": {
            "available": bool(ttft),
            "svg": histogram_svg(ttft, title="TTFT distribution", unit="ms"),
        },
        "itl": {
            "available": bool(itl),
            "svg": histogram_svg(itl, title="ITL chunk-interval distribution", unit="ms"),
        },
        "gpu_util": {
            "available": bool(util),
            "svg": line_series_svg(util, title="GPU utilization samples", unit="percent"),
        },
        "gpu_power": {
            "available": bool(power),
            "svg": line_series_svg(power, title="GPU power samples", unit="W"),
        },
        "cpu": {
            "available": bool(cpu),
            "svg": line_series_svg(cpu, title="Host CPU utilization samples", unit="percent"),
        },
    }


def render_html(run: RunResult, run_document: dict[str, Any]) -> str:
    template_text = (
        resources.files("inference_benchmark.reports")
        .joinpath("template.html")
        .read_text(encoding="utf-8")
    )
    environment = Environment(
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["fmt"] = _fmt
    environment.filters["pct"] = _pct
    environment.filters["short"] = _short
    environment.filters["bytes"] = _fmt_bytes
    environment.globals["static"] = _static

    context = {
        "document": run_document,
        "run": run,
        "summary": run.summary,
        "manifest": run.manifest,
        "telemetry": run.telemetry,
        "profile": run.profile,
        "spec": run.profile.spec,
        "charts": _charts(run),
        "latency_rows": _latency_rows(run.summary),
        "throughput_rows": _throughput_rows(run.summary),
        "request_rows": _record_rows(run.records),
        "request_total": len([r for r in run.records if not r.warmup]),
        "version": __version__,
        "host": run.manifest.get("host", {}),
        "hardware": run.manifest.get("hardware", {}),
        "runtime": run.manifest.get("runtime", {}),
        "benchmark_manifest": run.manifest.get("benchmark", {}),
        "counts": run.summary.get("counts", {}),
        "rates": run.summary.get("rates", {}),
        "warnings": run.warnings,
    }
    return environment.from_string(template_text).render(**context)


def render_comparison_html(document: dict[str, Any]) -> str:
    template_text = (
        resources.files("inference_benchmark.reports")
        .joinpath("comparison.html")
        .read_text(encoding="utf-8")
    )
    environment = Environment(
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["fmt"] = _fmt
    environment.filters["pct"] = _pct
    return environment.from_string(template_text).render(document=document, version=__version__)


def escape(value: str) -> str:
    return html.escape(value)
