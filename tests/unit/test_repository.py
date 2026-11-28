from __future__ import annotations

import tomllib
from pathlib import Path

from inference_benchmark import __version__


def test_versions_are_consistent() -> None:
    root = Path(__file__).resolve().parents[2]
    version_file = (root / "VERSION").read_text(encoding="utf-8").strip()
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert version_file == "0.1.0"
    assert project["project"]["version"] == version_file
    assert __version__ == version_file


def test_required_repository_files_exist() -> None:
    root = Path(__file__).resolve().parents[2]
    required = [
        "README.md",
        "LICENSE",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "VERSION",
        "Makefile",
        ".env.example",
        ".gitignore",
        ".github/workflows/ci.yml",
        "docs/installation.md",
        "docs/configuration.md",
        "docs/architecture.md",
        "docs/usage.md",
        "docs/troubleshooting.md",
        "docs/development.md",
        "docs/testing.md",
        "docs/security.md",
        "docs/profiles.md",
        "docs/metrics-definitions.md",
        "docs/reporting.md",
        "docs/reproducibility.md",
        "docs/comparison.md",
        "docs/gpu-telemetry.md",
        "docs/integration.md",
        "examples/demo.sh",
        "examples/mock_server.py",
        "profiles/single-user-chat.yaml",
        "profiles/concurrent-chat.yaml",
        "profiles/coding-assistant.yaml",
        "profiles/long-context.yaml",
        "profiles/batch-throughput.yaml",
        "profiles/mixed.yaml",
    ]
    missing = [path for path in required if not (root / path).exists()]
    assert not missing, f"missing required files: {missing}"
