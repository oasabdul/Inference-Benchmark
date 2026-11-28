"""Optional Prometheus snapshots taken at the start and end of a run.

The queries are read-only and documented in ``docs/gpu-telemetry.md``. A
Prometheus error never fails a benchmark; it is recorded as unavailable.
"""

from __future__ import annotations

import math
from typing import Any

import httpx

from inference_benchmark.util import iso_now, redact_url

DEFAULT_QUERIES: dict[str, str] = {
    "avg(DCGM_FI_DEV_GPU_UTIL)": "Mean GPU utilization reported by DCGM",
    "sum(DCGM_FI_DEV_FB_USED)": "Total GPU frame-buffer memory used (MiB)",
    "sum(DCGM_FI_DEV_FB_FREE)": "Total GPU frame-buffer memory free (MiB)",
    "avg(DCGM_FI_DEV_POWER_USAGE)": "Mean GPU power draw (W)",
    "sum(vllm:num_requests_running)": "vLLM requests currently running",
    "sum(vllm:num_requests_waiting)": "vLLM requests currently waiting",
    (
        "histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket[5m])) by (le))"
    ): "vLLM 5-minute p95 time-to-first-token (seconds)",
}


def _prometheus_value(payload: Any) -> tuple[float | None, dict[str, str]]:
    if not isinstance(payload, dict):
        return None, {}
    data = payload.get("data")
    if not isinstance(data, dict):
        return None, {}
    result = data.get("result")
    if not isinstance(result, list) or not result:
        return None, {}
    first = result[0]
    if not isinstance(first, dict):
        return None, {}
    metric = first.get("metric")
    labels = {str(k): str(v) for k, v in metric.items()} if isinstance(metric, dict) else {}
    value = first.get("value")
    if isinstance(value, list) and len(value) == 2:
        try:
            parsed = float(value[1])
        except (TypeError, ValueError):
            return None, labels
        if not math.isfinite(parsed):
            return None, labels
        return parsed, labels
    return None, labels


async def collect_prometheus_snapshot(
    client: httpx.AsyncClient,
    prometheus_url: str,
    *,
    phase: str,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    base = prometheus_url.rstrip("/")
    endpoint = f"{base}/api/v1/query"
    results: list[dict[str, Any]] = []
    available = True
    for query, description in DEFAULT_QUERIES.items():
        entry: dict[str, Any] = {
            "query": query,
            "description": description,
            "status": "error",
            "value": None,
            "labels": {},
            "error": None,
        }
        try:
            response = await client.get(
                endpoint,
                params={"query": query},
                timeout=timeout_seconds,
            )
            if response.status_code != 200:
                entry["error"] = f"HTTP {response.status_code}"
                available = False
            else:
                payload = response.json()
                if not isinstance(payload, dict) or payload.get("status") != "success":
                    error = payload.get("error") if isinstance(payload, dict) else None
                    entry["error"] = str(error or "Prometheus status is not success")
                    available = False
                else:
                    value, labels = _prometheus_value(payload)
                    entry["status"] = "ok"
                    entry["value"] = value
                    entry["labels"] = labels
        except (httpx.HTTPError, ValueError) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            available = False
        results.append(entry)
    return {
        "phase": phase,
        "timestamp": iso_now(),
        "url": redact_url(prometheus_url),
        "available": available,
        "queries": results,
    }
