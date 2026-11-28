"""Hardware, host, and GPU telemetry collection.

All hardware values are measurements or explicit ``unavailable`` markers. When
``nvidia-smi`` or ``psutil`` is absent, nothing is guessed.
"""

from __future__ import annotations

import asyncio
import csv
import io
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

from inference_benchmark.util import iso_now

_FULL_GPU_FIELDS = [
    "index",
    "uuid",
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
    "driver_version",
]

_BASIC_GPU_FIELDS = [
    "index",
    "uuid",
    "name",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "temperature.gpu",
    "driver_version",
]

_MISSING_VALUES = {"", "[n/a]", "n/a", "not supported", "[not supported]", "unknown"}


def _command_available(name: str) -> bool:
    return shutil.which(name) is not None


def _run_command(args: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _number(value: str, *, integer: bool = False) -> int | float | None:
    cleaned = value.strip()
    if cleaned.lower() in _MISSING_VALUES:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return int(parsed) if integer else parsed


def _query(fields: list[str]) -> str:
    return ",".join(fields)


def query_gpu_rows(fields: list[str] | None = None) -> tuple[list[dict[str, Any]], str | None]:
    """Run nvidia-smi and return parsed rows plus an error message if any."""

    if not _command_available("nvidia-smi"):
        return [], "nvidia-smi is not installed or not on PATH"
    fields = fields or _FULL_GPU_FIELDS
    result = _run_command(
        ["nvidia-smi", f"--query-gpu={_query(fields)}", "--format=csv,noheader,nounits"]
    )
    if result is None:
        return [], "nvidia-smi query timed out or could not be executed"
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "").strip().splitlines()
        return [], message[0][:300] if message else f"nvidia-smi exit code {result.returncode}"
    return parse_nvidia_smi_csv(result.stdout, fields), None


def parse_nvidia_smi_csv(output: str, fields: list[str] | None = None) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits``."""

    fields = fields or _FULL_GPU_FIELDS
    rows: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(output))
    for raw in reader:
        if not raw or all(not cell.strip() for cell in raw):
            continue
        cells = [cell.strip() for cell in raw]
        if len(cells) < len(fields):
            cells.extend([""] * (len(fields) - len(cells)))
        mapping = dict(zip(fields, cells, strict=False))
        index = _number(mapping.get("index", ""), integer=True)
        gpu: dict[str, Any] = {
            "index": int(index) if index is not None else len(rows),
            "uuid": mapping.get("uuid") or None,
            "name": mapping.get("name") or None,
            "driver_version": mapping.get("driver_version") or None,
            "memory_used_mib": _number(mapping.get("memory.used", "")),
            "memory_total_mib": _number(mapping.get("memory.total", "")),
            "utilization_percent": _number(mapping.get("utilization.gpu", "")),
            "power_draw_w": _number(mapping.get("power.draw", "")),
            "power_limit_w": _number(mapping.get("power.limit", "")),
            "temperature_c": _number(mapping.get("temperature.gpu", "")),
            "sm_clock_mhz": _number(mapping.get("clocks.sm", "")),
            "mem_clock_mhz": _number(mapping.get("clocks.mem", "")),
        }
        rows.append(gpu)
    return rows


def _parse_cuda_version(hardware_output: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9][^\s|]*)", hardware_output)
    return match.group(1) if match else None


def collect_gpu_manifest() -> dict[str, Any]:
    if not _command_available("nvidia-smi"):
        return {
            "available": False,
            "reason": "nvidia-smi is not installed or not on PATH",
            "count": 0,
            "gpus": [],
            "cuda_version": None,
            "driver_version": None,
            "interconnect": None,
            "interconnect_available": False,
        }

    rows, error = query_gpu_rows(_FULL_GPU_FIELDS)
    used_fields = _FULL_GPU_FIELDS
    if error:
        rows, fallback_error = query_gpu_rows(_BASIC_GPU_FIELDS)
        used_fields = _BASIC_GPU_FIELDS
        error = fallback_error or None

    plain = _run_command(["nvidia-smi"], timeout=5.0)
    hardware_text = plain.stdout if plain and plain.returncode == 0 else ""
    cuda_version = _parse_cuda_version(hardware_text)

    topo = _run_command(["nvidia-smi", "topo", "-m"], timeout=8.0)
    interconnect: str | None = None
    if topo and topo.returncode == 0 and topo.stdout.strip():
        interconnect = topo.stdout.strip()[:8192]

    driver = next((row.get("driver_version") for row in rows if row.get("driver_version")), None)
    result: dict[str, Any] = {
        "available": bool(rows),
        "count": len(rows),
        "gpus": rows,
        "cuda_version": cuda_version,
        "driver_version": driver,
        "query_fields": used_fields,
        "interconnect": interconnect,
        "interconnect_available": interconnect is not None,
    }
    if error:
        result["reason"] = error
    return result


def _cpu_model() -> str | None:
    system = platform.system()
    if system == "Darwin":
        result = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=2.0)
        if result and result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    processor = platform.processor().strip()
    return processor or platform.machine() or None


def _total_memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
            return pages * page_size
    except (ValueError, OSError, AttributeError):
        pass
    return None


def collect_host_manifest() -> dict[str, Any]:
    psutil_available = False
    logical_count: int | None = None
    physical_count: int | None = None
    try:
        import psutil

        psutil_available = True
        logical_count = psutil.cpu_count(logical=True)
        physical_count = psutil.cpu_count(logical=False)
    except Exception:
        logical_count = os.cpu_count()
    return {
        "hostname": platform.node() or None,
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_model": _cpu_model(),
        "cpu_logical_count": logical_count,
        "cpu_physical_count": physical_count,
        "memory_total_bytes": _total_memory_bytes(),
        "psutil_available": psutil_available,
    }


def _sample_gpu() -> tuple[list[dict[str, Any]], str | None]:
    rows, error = query_gpu_rows(_FULL_GPU_FIELDS)
    if error:
        rows, fallback_error = query_gpu_rows(_BASIC_GPU_FIELDS)
        if fallback_error:
            return [], fallback_error
    timestamp = iso_now()
    for row in rows:
        row["timestamp"] = timestamp
    return rows, None


def _sample_host() -> dict[str, Any] | None:
    try:
        import psutil
    except Exception:
        return None
    memory = psutil.virtual_memory()
    return {
        "timestamp": iso_now(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_used_bytes": int(memory.used),
        "memory_total_bytes": int(memory.total),
        "memory_percent": float(memory.percent),
    }


@dataclass
class TelemetrySampler:
    gpu_requested: bool = False
    interval_seconds: float = 1.0
    gpu_samples: list[dict[str, Any]] = field(default_factory=list)
    host_samples: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gpu_sampling_available: bool = False
    host_sampling_available: bool = False
    _task: asyncio.Task[None] | None = None
    _stop_event: asyncio.Event | None = None

    def start(self) -> None:
        if self.interval_seconds <= 0:
            raise ValueError("telemetry interval must be positive")
        if self._task is None:
            self._stop_event = asyncio.Event()
            self._task = asyncio.create_task(self._loop(), name="telemetry-sampler")

    async def _loop(self) -> None:
        nvidia_present = _command_available("nvidia-smi")
        try:
            import psutil  # noqa: F401

            psutil_present = True
        except Exception:
            psutil_present = False

        self.gpu_sampling_available = self.gpu_requested and nvidia_present
        self.host_sampling_available = psutil_present
        if self.gpu_requested and not nvidia_present:
            self.warnings.append(
                "GPU telemetry was requested but nvidia-smi is not available; no GPU samples "
                "were recorded."
            )
        if not psutil_present:
            self.warnings.append(
                "psutil is not installed; CPU and system-memory samples are unavailable. "
                "Install the telemetry extra to enable them."
            )
        if not self.gpu_sampling_available and not self.host_sampling_available:
            return

        gpu_failed = False
        while self._stop_event is not None and not self._stop_event.is_set():
            try:
                if self.gpu_sampling_available and not gpu_failed:
                    rows, error = await asyncio.to_thread(_sample_gpu)
                    if error:
                        gpu_failed = True
                        self.gpu_sampling_available = False
                        self.warnings.append(f"GPU telemetry stopped: {error}")
                    else:
                        self.gpu_samples.extend(rows)
                if self.host_sampling_available:
                    host = await asyncio.to_thread(_sample_host)
                    if host is not None:
                        self.host_samples.append(host)
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail a run
                self.warnings.append(
                    f"Telemetry sampling stopped after {type(exc).__name__}: {exc}"
                )
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=max(2.0, self.interval_seconds + 1.0))
            except TimeoutError:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail a run
                self.warnings.append(f"Telemetry sampler error: {type(exc).__name__}: {exc}")
            self._task = None

    def payload(self) -> dict[str, Any]:
        return {
            "gpu": {
                "requested": self.gpu_requested,
                "available": self.gpu_sampling_available,
                "interval_seconds": self.interval_seconds,
                "sample_count": len(self.gpu_samples),
                "samples": self.gpu_samples,
            },
            "host": {
                "available": self.host_sampling_available,
                "interval_seconds": self.interval_seconds,
                "sample_count": len(self.host_samples),
                "samples": self.host_samples,
            },
            "warnings": self.warnings,
        }


def parse_engine_metrics(text: str) -> dict[str, str | None] | None:
    """Detect an inference engine and optional version from Prometheus text.

    Only explicit metric prefixes or an ``inference_engine_info`` style metric
    are used. Version strings are never guessed.
    """

    engine: str | None = None
    version: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        metric_name = stripped.split("{", 1)[0].split(" ", 1)[0]
        labels = {
            key: value for key, value in re.findall(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"', stripped)
        }
        if metric_name.endswith("_engine_info") or metric_name == "inference_engine_info":
            candidate_engine = labels.get("engine") or labels.get("name")
            if candidate_engine:
                engine = candidate_engine
                version = labels.get("version") or labels.get("engine_version") or version
        if engine is None:
            if metric_name.startswith("vllm:"):
                engine = "vllm"
            elif metric_name.startswith("sglang:"):
                engine = "sglang"
            elif metric_name.startswith("nv_inference") or metric_name.startswith("triton:"):
                engine = "triton"
        if (
            version is None
            and ("version" in labels)
            and ("info" in metric_name or "build" in metric_name)
        ):
            version = labels["version"]
        if engine is not None and version is not None:
            break
    if engine is None:
        return None
    return {"engine": engine, "engine_version": version, "engine_source": "endpoint_metrics"}
