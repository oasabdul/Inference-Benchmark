"""Benchmark manifest and reproducible hashes."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from inference_benchmark import PROGRAM_NAME, __version__
from inference_benchmark.config import BenchmarkProfile, config_hash
from inference_benchmark.telemetry import collect_gpu_manifest, collect_host_manifest
from inference_benchmark.util import (
    iso_now,
    sanitize_command,
    sha256_json,
)

_DEPENDENCIES = ["typer", "pydantic", "PyYAML", "httpx", "jinja2", "rich", "psutil"]


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit(cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def git_dirty(cwd: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def build_manifest(
    profile: BenchmarkProfile,
    *,
    command: list[str],
    seed: int,
    engine_metadata: dict[str, str | None] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    cwd = cwd or Path.cwd()
    host = collect_host_manifest()
    host["node_id"] = os.environ.get("BENCHMARK_NODE_ID") or None
    hardware = collect_gpu_manifest()
    metadata = profile.spec.model_metadata
    engine = engine_metadata or {}
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": iso_now(),
        "benchmark": {
            "package": PROGRAM_NAME,
            "version": __version__,
            "python_version": sys.version.split()[0],
            "dependencies": dependency_versions(),
            "command": sanitize_command(command),
            "config_sha256": config_hash(profile),
            "seed": seed,
            "cwd": str(cwd),
            "git_commit": git_commit(cwd),
            "git_worktree_dirty": git_dirty(cwd),
        },
        "host": host,
        "hardware": hardware,
        "runtime": {
            "engine": engine.get("engine"),
            "engine_version": engine.get("engine_version"),
            "engine_source": engine.get("engine_source"),
            "model_id": profile.spec.model,
            "revision": metadata.revision,
            "quantization": metadata.quantization,
            "context_length": metadata.context_length,
        },
        "software": {
            "python_implementation": platform.python_implementation(),
            "python_compiler": platform.python_compiler(),
        },
    }
    return manifest


def manifest_hash(manifest: dict[str, Any]) -> str:
    return sha256_json(manifest)


def config_fingerprint(profile: BenchmarkProfile) -> str:
    return config_hash(profile)
