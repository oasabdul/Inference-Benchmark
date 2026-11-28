from __future__ import annotations

import asyncio
from typing import Any

import pytest

from inference_benchmark.telemetry import (
    TelemetrySampler,
    collect_gpu_manifest,
    collect_host_manifest,
    parse_engine_metrics,
    parse_nvidia_smi_csv,
    query_gpu_rows,
)

CSV_ROW = (
    '0,GPU-1234-5678,"NVIDIA H100 80GB HBM3, PCIe",55,1024,81920,250.5,700.0,65,1500,1200,550.54'
)


def test_parse_nvidia_smi_csv() -> None:
    rows = parse_nvidia_smi_csv(CSV_ROW)
    assert len(rows) == 1
    gpu = rows[0]
    assert gpu["index"] == 0
    assert gpu["uuid"] == "GPU-1234-5678"
    assert gpu["name"] == "NVIDIA H100 80GB HBM3, PCIe"
    assert gpu["utilization_percent"] == 55
    assert gpu["memory_used_mib"] == 1024
    assert gpu["memory_total_mib"] == 81920
    assert gpu["power_draw_w"] == 250.5
    assert gpu["power_limit_w"] == 700.0
    assert gpu["temperature_c"] == 65
    assert gpu["sm_clock_mhz"] == 1500
    assert gpu["mem_clock_mhz"] == 1200
    assert gpu["driver_version"] == "550.54"


def test_parse_nvidia_smi_missing_values() -> None:
    row = "0,GPU-x,GPU,0,[N/A],[N/A],N/A,N/A,Not Supported,[N/A],,"
    gpus = parse_nvidia_smi_csv(row)
    assert gpus[0]["utilization_percent"] == 0
    assert gpus[0]["memory_used_mib"] is None
    assert gpus[0]["power_draw_w"] is None
    assert gpus[0]["temperature_c"] is None
    assert gpus[0]["sm_clock_mhz"] is None
    assert gpus[0]["driver_version"] is None or gpus[0]["driver_version"] == ""


def test_parse_nvidia_smi_multiple_rows_blank_lines() -> None:
    rows = parse_nvidia_smi_csv("\n" + CSV_ROW + "\n\n" + CSV_ROW.replace("0,", "1,") + "\n")
    assert len(rows) == 2
    assert rows[1]["index"] == 1


def test_collect_gpu_manifest_without_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.telemetry._command_available", lambda _name: False)
    manifest = collect_gpu_manifest()
    assert manifest["available"] is False
    assert manifest["count"] == 0
    assert manifest["gpus"] == []
    assert "nvidia-smi" in manifest["reason"]


def test_query_gpu_rows_without_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.telemetry._command_available", lambda _name: False)
    rows, error = query_gpu_rows()
    assert rows == []
    assert "nvidia-smi" in (error or "")


def test_collect_host_manifest() -> None:
    host = collect_host_manifest()
    assert host["os"]
    assert host["system"]
    assert host["python_version"]
    assert host["cpu_logical_count"] is None or host["cpu_logical_count"] >= 1
    assert host["memory_total_bytes"] is None or host["memory_total_bytes"] > 0


def test_parse_engine_metrics_inference_engine_info() -> None:
    text = (
        "# HELP inference_engine_info Mock\n"
        'inference_engine_info{engine="mock-openai",version="0.1.0"} 1\n'
    )
    assert parse_engine_metrics(text) == {
        "engine": "mock-openai",
        "engine_version": "0.1.0",
        "engine_source": "endpoint_metrics",
    }


def test_parse_engine_metrics_vllm_version() -> None:
    text = 'vllm:num_requests_running 1\nvllm:build_info{version="0.8.5"} 1\n'
    detected = parse_engine_metrics(text)
    assert detected is not None
    assert detected["engine"] == "vllm"
    assert detected["engine_version"] == "0.8.5"


def test_parse_engine_metrics_does_not_guess_version() -> None:
    text = "vllm:num_requests_running 1\n"
    detected = parse_engine_metrics(text)
    assert detected is not None
    assert detected["engine"] == "vllm"
    assert detected["engine_version"] is None


def test_parse_engine_metrics_unknown() -> None:
    assert parse_engine_metrics("# HELP python_info Python\npython_info 1\n") is None


async def test_host_sampler_optional() -> None:
    sampler = TelemetrySampler(gpu_requested=False, interval_seconds=0.01)
    sampler.start()
    await asyncio.sleep(0.04)
    await sampler.stop()
    payload = sampler.payload()
    assert payload["gpu"]["requested"] is False
    assert payload["gpu"]["sample_count"] == 0
    assert isinstance(payload["host"]["available"], bool)
    if payload["host"]["available"]:
        assert payload["host"]["sample_count"] >= 1
    else:
        assert payload["warnings"]


def test_sampler_rejects_bad_interval() -> None:
    sampler = TelemetrySampler(interval_seconds=0)
    with pytest.raises(ValueError):
        sampler.start()


def test_sampler_payload_shape() -> None:
    sampler = TelemetrySampler(gpu_requested=True, interval_seconds=1.0)
    payload: dict[str, Any] = sampler.payload()
    assert payload["gpu"]["requested"] is True
    assert payload["gpu"]["samples"] == []
    assert payload["host"]["samples"] == []
    assert payload["warnings"] == []
