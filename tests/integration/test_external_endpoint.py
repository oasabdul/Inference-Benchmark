"""External-endpoint tests, skipped by default.

Run only when an OpenAI-compatible endpoint is available:

    BENCHMARK_INTEGRATION_ENDPOINT=http://127.0.0.1:8000 \
    PAI_MODEL_ID=my-model \
    pytest -m integration

The endpoint may require OPENAI_API_KEY. These tests are intentionally not part
of normal development or CI.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tests.support import resolved_profile

from inference_benchmark.runner import RunOptions, run_benchmark

pytestmark = pytest.mark.integration

ENDPOINT = os.environ.get("BENCHMARK_INTEGRATION_ENDPOINT")
MODEL = os.environ.get("PAI_MODEL_ID")


@pytest.mark.skipif(
    not ENDPOINT or not MODEL,
    reason="BENCHMARK_INTEGRATION_ENDPOINT and PAI_MODEL_ID are required",
)
def test_external_endpoint_smoke(tmp_path: Path) -> None:
    assert ENDPOINT and MODEL
    profile = resolved_profile(
        ENDPOINT,
        model=MODEL,
        num_requests=1,
        warmup_requests=0,
        concurrency=1,
        input={"mode": "text", "text": "Reply with one short sentence.", "tokens": None},
        output={"max_tokens": 16},
        stream=True,
        request_timeout_seconds=60.0,
    )
    result = run_benchmark(
        profile,
        RunOptions(
            output_dir=tmp_path / "runs",
            config_source="external-integration",
            api_key=os.environ.get("OPENAI_API_KEY"),
            command=["pytest", "-m", "integration"],
        ),
    )
    assert result.status == "success"
    assert result.summary["counts"]["success"] == 1
