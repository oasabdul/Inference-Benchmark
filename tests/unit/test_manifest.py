from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.support import profile_document

from inference_benchmark.config import config_hash, validate_profile_document
from inference_benchmark.manifest import (
    build_manifest,
    config_fingerprint,
    dependency_versions,
    git_commit,
    git_dirty,
    manifest_hash,
)
from inference_benchmark.util import sha256_json

FIXED_GPU = {
    "available": True,
    "count": 1,
    "gpus": [
        {
            "index": 0,
            "uuid": "GPU-1",
            "name": "NVIDIA H100 80GB HBM3",
            "driver_version": "550.54",
            "memory_total_mib": 81920,
            "memory_used_mib": 1000,
            "utilization_percent": 20,
            "power_draw_w": 100,
            "power_limit_w": 700,
            "temperature_c": 40,
            "sm_clock_mhz": 1200,
            "mem_clock_mhz": 1000,
        }
    ],
    "cuda_version": "12.4",
    "driver_version": "550.54",
    "interconnect": "GPU0 GPU1",
    "interconnect_available": True,
}
FIXED_HOST = {
    "hostname": "test-host",
    "os": "Linux-test",
    "system": "Linux",
    "release": "6.8",
    "machine": "x86_64",
    "python_version": "3.11.0",
    "cpu_model": "Test CPU",
    "cpu_logical_count": 16,
    "cpu_physical_count": 8,
    "memory_total_bytes": 64 * 1024**3,
    "psutil_available": True,
}


def test_manifest_build_and_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.manifest.collect_gpu_manifest", lambda: FIXED_GPU)
    monkeypatch.setattr("inference_benchmark.manifest.collect_host_manifest", lambda: FIXED_HOST)
    monkeypatch.setattr("inference_benchmark.manifest.git_commit", lambda _cwd: "abc123")
    monkeypatch.setattr("inference_benchmark.manifest.git_dirty", lambda _cwd: False)
    profile = validate_profile_document(
        profile_document(
            endpoint="http://example.test/v1",
            model="model-a",
            model_metadata={
                "revision": "rev1",
                "quantization": "fp8",
                "context_length": 8192,
            },
        )
    )
    manifest = build_manifest(
        profile,
        command=[
            "inference-benchmark",
            "run",
            "--endpoint",
            "http://example.test/v1?api_key=secret",
        ],
        seed=7,
        engine_metadata={
            "engine": "vllm",
            "engine_version": "0.8.5",
            "engine_source": "endpoint_metrics",
        },
    )
    assert manifest["benchmark"]["package"] == "inference-benchmark"
    assert manifest["benchmark"]["version"] == "0.1.0"
    assert manifest["benchmark"]["seed"] == 7
    assert manifest["benchmark"]["config_sha256"] == config_hash(profile)
    assert manifest["benchmark"]["git_commit"] == "abc123"
    assert "secret" not in " ".join(manifest["benchmark"]["command"])
    assert manifest["runtime"]["engine"] == "vllm"
    assert manifest["runtime"]["engine_version"] == "0.8.5"
    assert manifest["runtime"]["model_id"] == "model-a"
    assert manifest["runtime"]["revision"] == "rev1"
    assert manifest["runtime"]["quantization"] == "fp8"
    assert manifest["runtime"]["context_length"] == 8192
    assert manifest["hardware"]["available"] is True
    assert manifest["host"]["hostname"] == "test-host"


def test_manifest_hash_is_canonical() -> None:
    first = {"b": 2, "a": 1}
    second = {"a": 1, "b": 2}
    assert manifest_hash(first) == manifest_hash(second) == sha256_json(first)


def test_manifest_hash_changes_with_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.manifest.collect_gpu_manifest", lambda: FIXED_GPU)
    monkeypatch.setattr("inference_benchmark.manifest.collect_host_manifest", lambda: FIXED_HOST)
    monkeypatch.setattr("inference_benchmark.manifest.git_commit", lambda _cwd: None)
    monkeypatch.setattr("inference_benchmark.manifest.git_dirty", lambda _cwd: None)
    profile = validate_profile_document(profile_document(model="m", endpoint="http://x.test"))
    first = build_manifest(profile, command=["x"], seed=1)
    second = build_manifest(profile, command=["x"], seed=2)
    assert manifest_hash(first) != manifest_hash(second)


def test_dependency_versions() -> None:
    versions = dependency_versions()
    assert versions["pydantic"]
    assert versions["httpx"]
    assert "jinja2" in versions


def test_config_fingerprint() -> None:
    profile = validate_profile_document(profile_document())
    assert config_fingerprint(profile) == config_hash(profile)


def test_git_helpers_outside_repository(tmp_path: Path) -> None:
    assert git_commit(tmp_path) is None
    assert git_dirty(tmp_path) is None


def test_git_helpers_current_checkout() -> None:
    cwd = Path(__file__).resolve().parents[2]
    commit = git_commit(cwd)
    dirty = git_dirty(cwd)
    assert commit is None or len(commit) == 40
    assert dirty in (None, True, False)


def test_manifest_runtime_null_when_engine_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.manifest.collect_gpu_manifest", lambda: FIXED_GPU)
    monkeypatch.setattr("inference_benchmark.manifest.collect_host_manifest", lambda: FIXED_HOST)
    monkeypatch.setattr("inference_benchmark.manifest.git_commit", lambda _cwd: None)
    monkeypatch.setattr("inference_benchmark.manifest.git_dirty", lambda _cwd: None)
    profile = validate_profile_document(profile_document(model="m", endpoint="http://x.test"))
    manifest = build_manifest(profile, command=["x"], seed=1, engine_metadata=None)
    assert manifest["runtime"]["engine"] is None
    assert manifest["runtime"]["engine_version"] is None
    assert manifest["runtime"]["engine_source"] is None


def test_manifest_contains_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("inference_benchmark.manifest.collect_gpu_manifest", lambda: FIXED_GPU)
    monkeypatch.setattr("inference_benchmark.manifest.collect_host_manifest", lambda: FIXED_HOST)
    profile = validate_profile_document(profile_document(model="m", endpoint="http://x.test"))
    manifest: dict[str, Any] = build_manifest(
        profile, command=["inference-benchmark", "run"], seed=1
    )
    text = str(manifest)
    assert "Bearer" not in text
    assert "api_key" not in text.lower()
