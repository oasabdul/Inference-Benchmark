"""Test support helpers (not part of the installed package)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from inference_benchmark.config import BenchmarkProfile, resolve_profile, validate_profile_document
from inference_benchmark.profiles import builtin_profile
from inference_benchmark.stats import sample_status, sample_warning


def profile_document(**spec_overrides: Any) -> dict[str, Any]:
    data = builtin_profile("single-user-chat").model_dump(mode="json")
    data["metadata"]["name"] = "test-profile"
    data["spec"].update(
        {
            "description": "Synthetic test workload.",
            "assumptions": ["Synthetic test workload; values describe the mock endpoint only."],
            "concurrency": 2,
            "num_requests": 6,
            "warmup_requests": 1,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 32, "text": None, "texts": None},
            "output": {"max_tokens": 8},
            "stream": True,
            "request_timeout_seconds": 10.0,
            "model": None,
            "endpoint": None,
            "seed": 7,
            "temperature": 0.0,
            "include_usage": True,
            "model_metadata": {"revision": None, "quantization": None, "context_length": None},
        }
    )
    data["spec"].update(spec_overrides)
    # Keep the nested shapes valid after a caller replaces one field.
    if "input" in spec_overrides:
        merged = {
            "mode": "tokens",
            "tokens": 32,
            "text": None,
            "texts": None,
        }
        merged.update(spec_overrides["input"])
        data["spec"]["input"] = merged
    if "arrival" in spec_overrides:
        merged_arrival = {"mode": "closed", "rate_per_second": None}
        merged_arrival.update(spec_overrides["arrival"])
        data["spec"]["arrival"] = merged_arrival
    if "output" in spec_overrides:
        merged_output = {"max_tokens": 8}
        merged_output.update(spec_overrides["output"])
        data["spec"]["output"] = merged_output
    return data


def small_profile(**spec_overrides: Any) -> BenchmarkProfile:
    return validate_profile_document(profile_document(**spec_overrides))


def resolved_profile(
    endpoint: str, model: str = "mock-llm", **spec_overrides: Any
) -> BenchmarkProfile:
    return resolve_profile(small_profile(**spec_overrides), endpoint=endpoint, model=model)


def write_profile(path: Path, **spec_overrides: Any) -> Path:
    path.write_text(
        yaml.safe_dump(profile_document(**spec_overrides), sort_keys=False),
        encoding="utf-8",
    )
    return path


def _metric(count: int, value: float) -> dict[str, Any]:
    status = sample_status(count)
    return {
        "count": count,
        "min": value,
        "max": value,
        "mean": value,
        "median": value,
        "p90": value,
        "p95": value,
        "p99": value,
        "sample_status": status,
        "warning": sample_warning(count),
    }


def comparison_run_document(
    *,
    run_id: str = "bench_00000000000000000000000000000001",
    output_tps: float = 100.0,
    input_tps: float = 200.0,
    ttft_p95: float = 50.0,
    e2e_p95: float = 100.0,
    itl_p95: float = 10.0,
    per_request_median: float = 80.0,
    count: int = 30,
    success_rate: float = 1.0,
    model: str = "mock-llm",
    engine: str = "mock-openai",
    engine_version: str = "0.1.0",
    quantization: str | None = "fp16",
    context_length: int | None = 8192,
    gpu: str | None = "NVIDIA H100 80GB HBM3",
    cuda: str | None = "12.4",
    driver: str | None = "550.54",
    workload: dict[str, Any] | None = None,
    num_requests: int | None = None,
    warmup_requests: int = 0,
    closed: bool = True,
) -> dict[str, Any]:
    success_count = max(0, min(count, int(count * success_rate)))
    failure_count = count - success_count
    spec = profile_document(
        model=model,
        endpoint="http://benchmark.test:8000",
        num_requests=num_requests if num_requests is not None else count,
        warmup_requests=warmup_requests,
        concurrency=4,
        stream=True,
        input={"mode": "tokens", "tokens": 128, "text": None, "texts": None},
        output={"max_tokens": 64},
        arrival=(
            {"mode": "closed", "rate_per_second": None}
            if closed
            else {"mode": "open", "rate_per_second": 2.0}
        ),
        seed=11,
    )["spec"]
    if workload:
        spec.update(workload)
    summary = {
        "schema_version": "1.0",
        "profile": "test-profile",
        "stream": True,
        "arrival_mode": spec["arrival"]["mode"],
        "counts": {
            "total": count,
            "success": success_count,
            "failure": failure_count,
            "cancelled": 0,
            "warmup_excluded": warmup_requests,
        },
        "rates": {
            "success": success_count / count if count else None,
            "failure": failure_count / count if count else None,
            "cancelled": 0.0 if count else None,
        },
        "measurement_window": {
            "start": "2026-01-01T00:00:00.000000Z",
            "end": "2026-01-01T00:00:01.000000Z",
            "seconds": 1.0,
        },
        "throughput": {
            "output": {
                "total": int(output_tps),
                "measured_subset_total": int(output_tps),
                "measured_requests": success_count,
                "successful_requests": success_count,
                "complete": True,
                "status": "measured" if success_count else "unavailable_no_success",
                "aggregate_per_second": output_tps if success_count else None,
            },
            "input": {
                "total": int(input_tps),
                "measured_subset_total": int(input_tps),
                "measured_requests": success_count,
                "successful_requests": success_count,
                "complete": True,
                "status": "measured" if success_count else "unavailable_no_success",
                "aggregate_per_second": input_tps if success_count else None,
            },
            "successful_requests_per_second": float(success_count),
            "attempted_requests_per_second": float(count),
            "window_seconds": 1.0,
        },
        "latency": {
            "e2e_ms": _metric(success_count, e2e_p95),
            "ttft_ms": _metric(success_count, ttft_p95),
            "itl_ms": _metric(success_count, itl_p95),
        },
        "per_request": {"output_tokens_per_second": _metric(success_count, per_request_median)},
        "http_status_counts": {"200": success_count},
        "error_type_counts": {"http_500": failure_count} if failure_count else {},
        "queue_time": {
            "status": "unavailable",
            "reason": "No endpoint queue metric was exposed.",
        },
        "provenance": {
            "latency": "measured with a local monotonic clock",
            "token_counts": "server usage object only; never estimated",
        },
        "notes": [],
        "warnings": [],
    }
    gpus = (
        [
            {
                "index": 0,
                "uuid": "GPU-00000000-0000-0000-0000-000000000000",
                "name": gpu,
                "driver_version": driver,
                "memory_total_mib": 81920,
                "memory_used_mib": 4096,
                "utilization_percent": 50.0,
                "power_draw_w": 300.0,
                "power_limit_w": 700.0,
                "temperature_c": 60.0,
                "sm_clock_mhz": 1500.0,
                "mem_clock_mhz": 1200.0,
            }
        ]
        if gpu
        else []
    )
    document = {
        "schema_version": "1.0",
        "package": {"name": "inference-benchmark", "version": "0.1.0"},
        "run_id": run_id,
        "created_at": "2026-01-01T00:00:00.000000Z",
        "status": "success" if success_count else "failed",
        "command": ["inference-benchmark", "run"],
        "config": {
            "source": "test",
            "sha256": "a" * 64,
            "profile": {
                "apiVersion": "pai/v1",
                "kind": "BenchmarkProfile",
                "metadata": {"name": "test-profile"},
                "spec": spec,
            },
        },
        "manifest": {
            "schema_version": "1.0",
            "created_at": "2026-01-01T00:00:00.000000Z",
            "benchmark": {
                "package": "inference-benchmark",
                "version": "0.1.0",
                "python_version": "3.11.0",
                "dependencies": {},
                "command": ["inference-benchmark", "run"],
                "config_sha256": "a" * 64,
                "seed": spec["seed"],
                "cwd": "/tmp",
                "git_commit": "deadbeef",
                "git_worktree_dirty": False,
            },
            "host": {
                "hostname": "test-host",
                "node_id": None,
                "os": "Linux",
                "release": "6.8.0",
                "machine": "x86_64",
                "cpu_model": "Test CPU",
                "cpu_logical_count": 32,
                "cpu_physical_count": 16,
                "memory_total_bytes": 128 * 1024**3,
                "python_version": "3.11.0",
                "psutil_available": True,
            },
            "hardware": {
                "available": bool(gpus),
                "count": len(gpus),
                "gpus": gpus,
                "cuda_version": cuda if gpus else None,
                "driver_version": driver if gpus else None,
                "interconnect": None,
                "interconnect_available": False,
            },
            "runtime": {
                "engine": engine,
                "engine_version": engine_version,
                "engine_source": "test",
                "model_id": model,
                "revision": None,
                "quantization": quantization,
                "context_length": context_length,
            },
        },
        "manifest_sha256": "b" * 64,
        "summary": summary,
        "telemetry": {
            "gpu": {
                "requested": False,
                "available": False,
                "interval_seconds": 1.0,
                "sample_count": 0,
                "samples": [],
            },
            "host": {
                "available": True,
                "interval_seconds": 1.0,
                "sample_count": 2,
                "samples": [],
            },
            "prometheus": {"enabled": False, "url": None, "snapshots": []},
            "warnings": [],
        },
        "warnings": [],
        "errors": [],
        "requests": {
            "file": "requests.jsonl",
            "count": count,
            "measured_count": count,
            "warmup_count": warmup_requests,
        },
        "outputs": {},
    }
    return document


def write_run_document(directory: Path, document: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path
