"""Benchmark orchestration: probe, sample telemetry, generate load, summarize, persist."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from inference_benchmark import __version__
from inference_benchmark.config import BenchmarkProfile
from inference_benchmark.errors import EndpointUnavailableError
from inference_benchmark.ids import new_run_id
from inference_benchmark.loadgen import (
    ExecutorOptions,
    RequestExecutor,
    RequestSpec,
    run_closed_loop,
    run_open_loop,
)
from inference_benchmark.log import get_logger
from inference_benchmark.manifest import build_manifest, manifest_hash
from inference_benchmark.models import RequestRecord, RunResult
from inference_benchmark.prometheus import collect_prometheus_snapshot
from inference_benchmark.prompts import build_prompt
from inference_benchmark.summary import build_summary
from inference_benchmark.telemetry import TelemetrySampler, parse_engine_metrics
from inference_benchmark.util import iso_now, redact_url, sanitize_command, truncate_message


@dataclass
class RunOptions:
    output_dir: Path
    config_source: str = "unknown"
    gpu_metrics: bool = False
    gpu_interval_seconds: float = 1.0
    prometheus_url: str | None = None
    api_key: str | None = None
    engine_name: str | None = None
    engine_version: str | None = None
    extra_warnings: list[str] = field(default_factory=list)
    command: list[str] = field(default_factory=list)


def chat_completions_url(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = f"{path}/chat/completions"
    else:
        final_path = f"{path}/v1/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, final_path, parts.query, ""))


def _origin(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


async def probe_endpoint(endpoint: str, api_key: str | None) -> None:
    """Any HTTP response proves the endpoint is reachable.

    A 401, 403, or 404 is a reachable server; only transport failures make the
    endpoint unavailable. This deliberately does not require ``/health``.
    """

    headers = {"User-Agent": f"inference-benchmark/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    origin = _origin(endpoint)
    candidates = [f"{origin}/health", f"{origin}/v1/models", f"{origin}/"]
    if endpoint.rstrip("/") not in candidates:
        candidates.append(endpoint.rstrip("/"))
    last_error: str | None = None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(3.0), follow_redirects=False, trust_env=False
    ) as client:
        for url in candidates:
            try:
                await client.get(url, headers=headers)
                return
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
    raise EndpointUnavailableError(
        f"endpoint {redact_url(endpoint)} is unavailable"
        + (f" ({last_error})" if last_error else "")
    )


async def _fetch_engine_metadata(
    endpoint: str, api_key: str | None
) -> dict[str, str | None] | None:
    headers = {"User-Agent": f"inference-benchmark/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    candidates = [f"{_origin(endpoint)}/metrics"]
    endpoint_metrics = f"{endpoint.rstrip('/')}/metrics"
    if endpoint_metrics not in candidates:
        candidates.append(endpoint_metrics)
    async with httpx.AsyncClient(timeout=httpx.Timeout(2.0), trust_env=False) as client:
        for url in candidates:
            try:
                async with client.stream("GET", url, headers=headers) as response:
                    if response.status_code != 200:
                        continue
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > 2 * 1024 * 1024:
                            break
                        chunks.append(chunk)
                    detected = parse_engine_metrics(b"".join(chunks).decode("utf-8", "replace"))
                    if detected:
                        return detected
            except Exception:  # noqa: BLE001 - engine metadata is optional
                continue
    return None


def _merge_engine_overrides(
    detected: dict[str, str | None] | None,
    engine_name: str | None,
    engine_version: str | None,
) -> dict[str, str | None] | None:
    if engine_name is None and engine_version is None:
        return detected
    merged = dict(detected or {})
    merged["engine"] = engine_name or merged.get("engine")
    merged["engine_version"] = engine_version or merged.get("engine_version")
    merged["engine_source"] = "user_supplied"
    return merged


async def _run_async(
    profile: BenchmarkProfile,
    options: RunOptions,
    run_id: str,
    created_at: str,
) -> RunResult:
    endpoint = profile.spec.endpoint
    if not endpoint:
        raise ValueError("profile must be resolved with an endpoint before running")
    model = profile.spec.model
    if not model:
        raise ValueError("profile must be resolved with a model before running")
    api_key = options.api_key
    await probe_endpoint(endpoint, api_key)

    detected_engine = await _fetch_engine_metadata(endpoint, api_key)
    engine = _merge_engine_overrides(detected_engine, options.engine_name, options.engine_version)

    command = sanitize_command(options.command or [])
    manifest = await asyncio.to_thread(
        build_manifest,
        profile,
        command=command,
        seed=profile.spec.seed,
        engine_metadata=engine,
        cwd=Path.cwd(),
    )
    computed_manifest_hash = manifest_hash(manifest)

    warnings: list[str] = list(options.extra_warnings)
    if engine is None:
        warnings.append(
            "Inference engine and version could not be identified from the endpoint /metrics "
            "or user-supplied metadata; runtime fields are marked unknown."
        )
    elif engine.get("engine") is not None and not engine.get("engine_version"):
        warnings.append(
            "Inference engine was detected but its version was not exposed; "
            "runtime.engine_version is marked unknown."
        )
    if engine and str(engine.get("engine") or "").lower().startswith("mock"):
        warnings.append(
            "The endpoint reports a mock inference engine; timing and token values "
            "characterize the mock server, not a real model or GPU."
        )

    prometheus_snapshots: list[dict[str, Any]] = []
    prometheus_client: httpx.AsyncClient | None = None
    if options.prometheus_url:
        prometheus_client = httpx.AsyncClient(timeout=httpx.Timeout(12.0), trust_env=False)
        snapshot = await collect_prometheus_snapshot(
            prometheus_client, options.prometheus_url, phase="start"
        )
        prometheus_snapshots.append(snapshot)
        if not snapshot["available"]:
            warnings.append(
                "Prometheus start snapshot was incomplete; see telemetry.prometheus for the "
                "individual query errors."
            )

    sampler = TelemetrySampler(
        gpu_requested=options.gpu_metrics,
        interval_seconds=options.gpu_interval_seconds,
    )
    sampler.start()

    timeout_seconds = profile.spec.request_timeout_seconds
    limits = httpx.Limits(
        max_connections=max(100, profile.spec.concurrency * 2 + 10),
        max_keepalive_connections=max(20, profile.spec.concurrency + 5),
    )
    records: list[RequestRecord] = []
    sink: list[RequestRecord] = []
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds)),
            limits=limits,
            trust_env=False,
        ) as client:
            executor = RequestExecutor(
                client,
                ExecutorOptions(
                    url=chat_completions_url(endpoint),
                    endpoint_label=redact_url(endpoint),
                    model=model,
                    stream=profile.spec.stream,
                    max_tokens=profile.spec.output.max_tokens,
                    timeout_seconds=timeout_seconds,
                    include_usage=profile.spec.include_usage,
                    temperature=profile.spec.temperature,
                    seed=profile.spec.seed,
                    api_key=api_key,
                ),
                sink,
            )
            warmup_specs = [
                RequestSpec(
                    index=index,
                    warmup=True,
                    prompt=build_prompt(profile.spec.input, seed=profile.spec.seed, index=index),
                )
                for index in range(profile.spec.warmup_requests)
            ]
            measured_specs = [
                RequestSpec(
                    index=profile.spec.warmup_requests + index,
                    warmup=False,
                    prompt=build_prompt(profile.spec.input, seed=profile.spec.seed, index=index),
                )
                for index in range(profile.spec.num_requests)
            ]
            if warmup_specs:
                await run_closed_loop(executor, warmup_specs, profile.spec.concurrency)
            if profile.spec.arrival.mode == "open":
                rate = profile.spec.arrival.rate_per_second
                assert rate is not None
                await run_open_loop(
                    executor,
                    measured_specs,
                    rate_per_second=rate,
                    concurrency=profile.spec.concurrency,
                )
            else:
                await run_closed_loop(executor, measured_specs, profile.spec.concurrency)
            records = list(sink)
        if prometheus_client is not None:
            snapshot = await collect_prometheus_snapshot(
                prometheus_client, options.prometheus_url or "", phase="end"
            )
            prometheus_snapshots.append(snapshot)
            if not snapshot["available"]:
                warnings.append(
                    "Prometheus end snapshot was incomplete; see telemetry.prometheus for the "
                    "individual query errors."
                )
    finally:
        await sampler.stop()
        if prometheus_client is not None:
            await prometheus_client.aclose()

    telemetry = sampler.payload()
    telemetry["prometheus"] = {
        "enabled": bool(options.prometheus_url),
        "url": redact_url(options.prometheus_url) if options.prometheus_url else None,
        "snapshots": prometheus_snapshots,
    }
    warnings.extend(telemetry.get("warnings", []))

    summary = build_summary(records, profile)
    warnings.extend(summary.get("warnings", []))
    warmup_records = [record for record in records if record.warmup]
    warmup_failures = [record for record in warmup_records if record.status != "success"]
    if warmup_records and warmup_failures:
        warnings.append(
            f"{len(warmup_failures)} of {len(warmup_records)} warmup requests failed; "
            "measured results may include cold-start effects."
        )

    status = "success" if summary["counts"]["success"] > 0 else "failed"
    errors: list[dict[str, Any]] = [
        {"scope": "request", "error_type": error_type, "count": count}
        for error_type, count in summary["error_type_counts"].items()
    ]
    distinct_warnings: list[str] = []
    for warning in warnings:
        cleaned = truncate_message(warning, 1000) or warning
        if cleaned not in distinct_warnings:
            distinct_warnings.append(cleaned)

    return RunResult(
        run_id=run_id,
        created_at=created_at,
        status=status,  # type: ignore[arg-type]
        command=command,
        profile=profile,
        config_source=options.config_source,
        config_hash=manifest["benchmark"]["config_sha256"],
        manifest=manifest,
        manifest_hash=computed_manifest_hash,
        records=records,
        summary=summary,
        telemetry=telemetry,
        warnings=distinct_warnings,
        errors=errors,
    )


def run_benchmark(profile: BenchmarkProfile, options: RunOptions) -> RunResult:
    """Run one benchmark and write its artifacts.

    The synchronous entry point is used by the CLI and the offline demo. The
    event loop is created per run, so library callers do not need to own one.
    """

    from inference_benchmark.reports.artifacts import write_run_artifacts

    run_id = new_run_id()
    created_at = iso_now()
    logger = get_logger("runner")
    logger.info(
        "benchmark started",
        extra={"run_id": run_id, "model": profile.spec.model},
    )
    result = asyncio.run(_run_async(profile, options, run_id, created_at))
    write_run_artifacts(result, options.output_dir)
    logger.info(
        "benchmark finished",
        extra={
            "run_id": run_id,
            "model": profile.spec.model,
            "node_id": (result.manifest.get("host") or {}).get("node_id"),
        },
    )
    return result
