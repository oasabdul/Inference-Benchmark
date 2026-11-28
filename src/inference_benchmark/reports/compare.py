"""Run compatibility checks, deltas, and threshold-based regression detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inference_benchmark.errors import ConfigError
from inference_benchmark.reports.artifacts import (
    load_run_document,
    write_html_comparison_document,
)
from inference_benchmark.stats import percent_change
from inference_benchmark.util import atomic_write_text, canonical_json, iso_now, sha256_text

COMPARISON_SCHEMA_VERSION = "1.0"


def _profile_spec(document: dict[str, Any]) -> dict[str, Any]:
    return document.get("config", {}).get("profile", {}).get("spec", {})


def _run_label(document: dict[str, Any]) -> dict[str, Any]:
    spec = _profile_spec(document)
    manifest = document.get("manifest", {})
    return {
        "run_id": document.get("run_id"),
        "created_at": document.get("created_at"),
        "status": document.get("status"),
        "profile": document.get("config", {}).get("profile", {}).get("metadata", {}).get("name"),
        "model": spec.get("model"),
        "endpoint": spec.get("endpoint"),
        "engine": manifest.get("runtime", {}).get("engine"),
        "engine_version": manifest.get("runtime", {}).get("engine_version"),
    }


def _gpu_signature(document: dict[str, Any]) -> dict[str, Any] | None:
    hardware = document.get("manifest", {}).get("hardware", {})
    gpus = hardware.get("gpus") or []
    if not gpus:
        return None
    names = sorted({gpu.get("name") for gpu in gpus if gpu.get("name")})
    return {
        "count": len(gpus),
        "models": names,
        "cuda_version": hardware.get("cuda_version"),
        "driver_version": hardware.get("driver_version"),
    }


def _gpu_display(signature: dict[str, Any] | None) -> str | None:
    if signature is None:
        return None
    names = ", ".join(signature.get("models") or ["unknown model"])
    return f"{signature['count']} × {names}"


def _workload_signature(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    payload = {
        "arrival": spec.get("arrival"),
        "input": spec.get("input"),
        "output": spec.get("output"),
        "stream": spec.get("stream"),
        "concurrency": spec.get("concurrency"),
        "temperature": spec.get("temperature"),
        "request_timeout_seconds": spec.get("request_timeout_seconds"),
        "include_usage": spec.get("include_usage"),
    }
    return sha256_text(canonical_json(payload)), payload


def _check(
    field: str,
    run1: Any,
    run2: Any,
    *,
    material: bool,
    display1: str | None = None,
    display2: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    if run1 is None and run2 is None:
        status = "not_recorded"
    elif run1 is None or run2 is None:
        status = "unknown"
    elif run1 == run2:
        status = "match"
    else:
        status = "different"
    return {
        "field": field,
        "run1": display1 if display1 is not None else run1,
        "run2": display2 if display2 is not None else run2,
        "status": status,
        "material": material,
        "note": note,
    }


def _metric_value(summary: dict[str, Any], name: str) -> tuple[float | None, int, str | None]:
    if name == "output_tokens_per_second":
        block = summary.get("throughput", {}).get("output", {})
        return (
            block.get("aggregate_per_second"),
            int(block.get("successful_requests", 0)),
            block.get("status"),
        )
    if name == "input_tokens_per_second":
        block = summary.get("throughput", {}).get("input", {})
        return (
            block.get("aggregate_per_second"),
            int(block.get("successful_requests", 0)),
            block.get("status"),
        )
    if name == "success_rate":
        block = summary.get("rates", {})
        return block.get("success"), int(summary.get("counts", {}).get("total", 0)), "measured"
    if name == "per_request_output_tokens_per_second_median":
        metric = summary.get("per_request", {}).get("output_tokens_per_second", {})
        return metric.get("median"), int(metric.get("count", 0)), metric.get("sample_status")
    metric_key, field = {
        "ttft_ms_p95": ("ttft_ms", "p95"),
        "itl_ms_p95": ("itl_ms", "p95"),
        "e2e_latency_ms_p95": ("e2e_ms", "p95"),
    }[name]
    metric = summary.get("latency", {}).get(metric_key, {})
    return metric.get(field), int(metric.get("count", 0)), metric.get("sample_status")


_METRICS: list[dict[str, Any]] = [
    {
        "key": "output_tokens_per_second",
        "label": "Aggregate output tokens/s",
        "unit": "tokens/s",
        "direction": "higher",
    },
    {
        "key": "input_tokens_per_second",
        "label": "Aggregate input tokens/s",
        "unit": "tokens/s",
        "direction": "higher",
    },
    {
        "key": "success_rate",
        "label": "Success rate",
        "unit": "fraction",
        "direction": "higher",
    },
    {
        "key": "ttft_ms_p95",
        "label": "TTFT p95",
        "unit": "ms",
        "direction": "lower",
    },
    {
        "key": "e2e_latency_ms_p95",
        "label": "End-to-end latency p95",
        "unit": "ms",
        "direction": "lower",
    },
    {
        "key": "itl_ms_p95",
        "label": "ITL chunk-interval p95",
        "unit": "ms",
        "direction": "lower",
    },
    {
        "key": "per_request_output_tokens_per_second_median",
        "label": "Per-request output tokens/s (median)",
        "unit": "tokens/s",
        "direction": "higher",
    },
]


def compare_documents(
    run1_document: dict[str, Any],
    run2_document: dict[str, Any],
    *,
    threshold: float = 0.10,
) -> dict[str, Any]:
    if not 0.0 <= threshold <= 1.0:
        raise ConfigError("regression threshold must be between 0.0 and 1.0 (for example 0.10)")
    for label, document in (("run1", run1_document), ("run2", run2_document)):
        if not isinstance(document.get("config"), dict) or not isinstance(
            document.get("summary"), dict
        ):
            raise ConfigError(f"{label} is missing config or summary data")
        spec = document["config"].get("profile", {}).get("spec")
        if not isinstance(spec, dict):
            raise ConfigError(f"{label} is missing config.profile.spec")
        if "throughput" not in document["summary"] or "latency" not in document["summary"]:
            raise ConfigError(f"{label} summary is missing throughput or latency data")

    spec1 = _profile_spec(run1_document)
    spec2 = _profile_spec(run2_document)
    runtime1 = run1_document.get("manifest", {}).get("runtime", {})
    runtime2 = run2_document.get("manifest", {}).get("runtime", {})
    signature1, workload1 = _workload_signature(spec1)
    signature2, workload2 = _workload_signature(spec2)
    gpu1 = _gpu_signature(run1_document)
    gpu2 = _gpu_signature(run2_document)

    checks = [
        _check("model", spec1.get("model"), spec2.get("model"), material=True),
        _check(
            "gpu",
            gpu1,
            gpu2,
            material=True,
            display1=_gpu_display(gpu1),
            display2=_gpu_display(gpu2),
            note="GPU model and count from the manifest.",
        ),
        _check(
            "cuda_version",
            run1_document.get("manifest", {}).get("hardware", {}).get("cuda_version"),
            run2_document.get("manifest", {}).get("hardware", {}).get("cuda_version"),
            material=True,
        ),
        _check(
            "driver_version",
            run1_document.get("manifest", {}).get("hardware", {}).get("driver_version"),
            run2_document.get("manifest", {}).get("hardware", {}).get("driver_version"),
            material=True,
        ),
        _check("runtime_engine", runtime1.get("engine"), runtime2.get("engine"), material=True),
        _check(
            "runtime_engine_version",
            runtime1.get("engine_version"),
            runtime2.get("engine_version"),
            material=True,
        ),
        _check(
            "quantization",
            runtime1.get("quantization"),
            runtime2.get("quantization"),
            material=True,
        ),
        _check(
            "context_length",
            runtime1.get("context_length"),
            runtime2.get("context_length"),
            material=True,
        ),
        _check(
            "workload",
            signature1,
            signature2,
            material=True,
            display1=f"hash {signature1[:12]}",
            display2=f"hash {signature2[:12]}",
            note="Arrival, input, output, streaming, concurrency, temperature, and timeout.",
        ),
        _check(
            "profile_name",
            run1_document.get("config", {}).get("profile", {}).get("metadata", {}).get("name"),
            run2_document.get("config", {}).get("profile", {}).get("metadata", {}).get("name"),
            material=False,
        ),
        _check("endpoint", spec1.get("endpoint"), spec2.get("endpoint"), material=False),
        _check("seed", spec1.get("seed"), spec2.get("seed"), material=False),
        _check(
            "num_requests",
            spec1.get("num_requests"),
            spec2.get("num_requests"),
            material=False,
            note="Different sample counts change variance and confidence; not a model change.",
        ),
        _check(
            "warmup_requests",
            spec1.get("warmup_requests"),
            spec2.get("warmup_requests"),
            material=False,
        ),
    ]

    differences = [check for check in checks if check["status"] == "different"]
    material_differences = [
        check
        for check in differences
        if check.get("material") and check["status"] != "not_recorded"
    ]
    comparable = not material_differences
    warnings: list[str] = [
        "Regression flags are threshold-based observations, not statistical significance tests. "
        "No hypothesis test is performed."
    ]
    for check in checks:
        if check["status"] == "unknown" and check.get("material"):
            warnings.append(
                f"Compatibility field {check['field']} is missing in one run; "
                "a material difference cannot be ruled out."
            )
        if check["status"] == "different" and not check.get("material"):
            warnings.append(
                f"Informational difference in {check['field']}; not a compatibility refusal."
            )
    if gpu1 is None and gpu2 is None:
        warnings.append("No GPU hardware was recorded in either run.")
    if any(
        str(runtime.get("engine") or "").lower().startswith("mock")
        for runtime in (runtime1, runtime2)
    ):
        warnings.append(
            "At least one run used a mock inference engine; its timing and token values "
            "are synthetic and are not model benchmark results."
        )
    if (
        isinstance(workload1.get("input"), dict)
        and isinstance(workload2.get("input"), dict)
        and workload1["input"].get("mode") != workload2["input"].get("mode")
    ):
        warnings.append("Input mode differs between runs.")

    sample_counts = [
        int(run1_document.get("summary", {}).get("counts", {}).get("total", 0)),
        int(run2_document.get("summary", {}).get("counts", {}).get("total", 0)),
    ]
    if sample_counts[0] != sample_counts[1]:
        warnings.append(
            f"Measured sample counts differ ({sample_counts[0]} vs {sample_counts[1]}); "
            "compare variance with caution."
        )

    metric_rows: list[dict[str, Any]] = []
    regressions: list[str] = []
    improvements: list[str] = []
    for definition in _METRICS:
        key = definition["key"]
        value1, count1, status1 = _metric_value(run1_document["summary"], key)
        value2, count2, status2 = _metric_value(run2_document["summary"], key)
        sample_count = min(count1, count2)
        delta = (value2 - value1) if value1 is not None and value2 is not None else None
        delta_fraction = percent_change(value1, value2)
        row: dict[str, Any] = {
            "key": key,
            "label": definition["label"],
            "unit": definition["unit"],
            "direction": definition["direction"],
            "run1": value1,
            "run2": value2,
            "delta": delta,
            "delta_fraction": delta_fraction,
            "delta_percent": (delta_fraction * 100.0) if delta_fraction is not None else None,
            "sample_count": sample_count,
            "sample_status": "insufficient_samples"
            if sample_count < 20
            else ("warning" if sample_count < 100 else "ok"),
            "status": "stable",
            "regression": False,
            "warning": None,
        }
        if not comparable:
            row["status"] = "not_directly_comparable"
            row["warning"] = "Runs differ materially; direct comparison refused."
        elif value1 is None or value2 is None:
            row["status"] = "unavailable"
            row["warning"] = (
                f"Value unavailable (run1 status {status1!r}, run2 status {status2!r})."
            )
        elif sample_count < 20:
            row["status"] = "insufficient_samples"
            row["warning"] = (
                f"Fewer than 20 samples in at least one run (min={sample_count}); "
                "no regression flag is raised."
            )
        else:
            threshold_delta = threshold
            if definition["direction"] == "higher":
                if delta_fraction is not None and delta_fraction <= -threshold_delta:
                    row["status"] = "regression"
                elif delta_fraction is not None and delta_fraction >= threshold_delta:
                    row["status"] = "improvement"
            else:
                if delta_fraction is not None and delta_fraction >= threshold_delta:
                    row["status"] = "regression"
                elif delta_fraction is not None and delta_fraction <= -threshold_delta:
                    row["status"] = "improvement"
            if sample_count < 100:
                row["warning"] = (
                    f"Only {sample_count} samples in the smaller run; the flag is a "
                    "low-sample observation, not statistical significance."
                )
        if row["status"] == "regression":
            row["regression"] = True
            regressions.append(key)
        if row["status"] == "improvement":
            improvements.append(key)
        metric_rows.append(row)

    if not comparable:
        verdict = "not_directly_comparable"
    elif regressions:
        verdict = "regression"
    elif improvements:
        verdict = "improvement"
    else:
        verdict = "stable"

    if not comparable:
        warnings.append(
            "Direct comparison is refused because model, hardware, runtime, quantization, "
            "context, or workload differ materially. Metric deltas are shown for information "
            "only and no regression flag is raised."
        )
    for row in metric_rows:
        if row["status"] == "insufficient_samples":
            warnings.append(f"{row['label']}: {row['warning']}")

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "generated_at": iso_now(),
        "threshold": threshold,
        "comparable": comparable,
        "verdict": verdict,
        "run1": _run_label(run1_document),
        "run2": _run_label(run2_document),
        "compatibility_checks": checks,
        "differences": differences,
        "material_differences": material_differences,
        "metrics": metric_rows,
        "regressions": regressions,
        "improvements": improvements,
        "warnings": warnings,
        "notes": [
            "A run is only directly comparable when model, GPU hardware, runtime, "
            "quantization, context length, and workload match.",
            "Unknown fields are warned about but are not treated as proven differences.",
            "No statistical significance is claimed; use repeated runs and a separate "
            "analysis when decisions require confidence intervals.",
        ],
    }


def compare_runs(
    run1: Path,
    run2: Path,
    *,
    threshold: float = 0.10,
) -> dict[str, Any]:
    document1, _ = load_run_document(run1)
    document2, _ = load_run_document(run2)
    return compare_documents(document1, document2, threshold=threshold)


def write_comparison(document: dict[str, Any], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison.json"
    html_path = output_dir / "comparison.html"
    atomic_write_text(json_path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    write_html_comparison_document(document, html_path)
    return [json_path, html_path]


def comparison_exit_code(document: dict[str, Any], fail_on_regression: bool) -> int:
    return 2 if fail_on_regression and bool(document.get("regressions")) else 0


__all__ = [
    "compare_documents",
    "compare_runs",
    "comparison_exit_code",
    "write_comparison",
]
