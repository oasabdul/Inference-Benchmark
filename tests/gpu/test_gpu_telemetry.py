"""Real GPU telemetry tests, skipped by default.

Run on a machine with NVIDIA drivers and nvidia-smi:

    pytest -m gpu

These tests never download models and do not require an inference server.
"""

from __future__ import annotations

import asyncio
import shutil

import pytest

from inference_benchmark.telemetry import TelemetrySampler, collect_gpu_manifest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi is not available"),
]


def test_real_gpu_manifest() -> None:
    manifest = collect_gpu_manifest()
    assert manifest["available"] is True
    assert manifest["count"] >= 1
    assert manifest["gpus"]
    first = manifest["gpus"][0]
    assert first["name"]
    assert first["uuid"]
    assert first["memory_total_mib"] is not None
    assert manifest["driver_version"]


async def test_real_gpu_sampler() -> None:
    sampler = TelemetrySampler(gpu_requested=True, interval_seconds=0.2)
    sampler.start()
    await asyncio.sleep(0.7)
    await sampler.stop()
    payload = sampler.payload()
    assert payload["gpu"]["available"] is True
    assert payload["gpu"]["sample_count"] >= 1
    sample = payload["gpu"]["samples"][0]
    assert sample["timestamp"]
    assert sample["uuid"]
    assert sample["name"]
