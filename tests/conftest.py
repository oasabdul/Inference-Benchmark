"""Pytest fixtures shared by the suite."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from inference_benchmark.mock_server import MockOpenAIServer, MockServerConfig
from inference_benchmark.runner import RunOptions, run_benchmark
from tests.support import resolved_profile

_ENV_VARS = [
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "PAI_MODEL_ID",
    "PAI_CONFIG_FILE",
    "PAI_LOG_LEVEL",
    "PAI_LOG_FORMAT",
    "PROMETHEUS_URL",
    "BENCHMARK_API_KEY_ENV",
    "BENCHMARK_GPU_METRICS",
    "BENCHMARK_GPU_INTERVAL",
    "BENCHMARK_OUTPUT_DIR",
    "BENCHMARK_DEMO_OUTPUT",
    "BENCHMARK_ENGINE_NAME",
    "BENCHMARK_ENGINE_VERSION",
    "BENCHMARK_MODEL_REVISION",
    "BENCHMARK_QUANTIZATION",
    "BENCHMARK_CONTEXT_LENGTH",
    "BENCHMARK_NODE_ID",
]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def mock_server_factory() -> Iterator[Callable[..., MockOpenAIServer]]:
    servers: list[MockOpenAIServer] = []

    def start(**kwargs: Any) -> MockOpenAIServer:
        config = MockServerConfig(**kwargs)
        server = MockOpenAIServer(config=config).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def mock_server(
    mock_server_factory: Callable[..., MockOpenAIServer],
) -> MockOpenAIServer:
    return mock_server_factory(ttft_ms=2.0, itl_ms=0.5)


@pytest.fixture
def sample_run(tmp_path: Path, mock_server: MockOpenAIServer):
    profile = resolved_profile(
        mock_server.base_url,
        concurrency=2,
        num_requests=6,
        warmup_requests=1,
        input={"mode": "tokens", "tokens": 32, "text": None, "texts": None},
        output={"max_tokens": 8},
    )
    return run_benchmark(
        profile,
        RunOptions(
            output_dir=tmp_path / "runs",
            config_source="pytest-fixture",
            command=["inference-benchmark", "run", "--profile", "test-profile"],
        ),
    )
