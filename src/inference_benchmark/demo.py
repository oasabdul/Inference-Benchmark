"""Offline demo: two mock runs and a regression comparison on any laptop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inference_benchmark.config import BenchmarkProfile, resolve_profile
from inference_benchmark.mock_server import MockOpenAIServer, MockServerConfig
from inference_benchmark.profiles import builtin_profile
from inference_benchmark.reports.compare import compare_runs, write_comparison
from inference_benchmark.runner import RunOptions, run_benchmark

DEMO_WARNING = (
    "Offline mock endpoint: these values characterize the synthetic mock server, not a real "
    "model, GPU, or production endpoint. They are measured but are not model benchmark results."
)


@dataclass
class DemoResult:
    fast_run: Any
    slow_run: Any
    comparison: dict[str, Any]
    comparison_json: Path
    comparison_html: Path
    output_dir: Path


def _demo_profile() -> BenchmarkProfile:
    profile = builtin_profile("concurrent-chat")
    data = profile.model_dump(mode="python")
    data["spec"].update(
        {
            "description": "Offline demo variant of concurrent-chat with 20 measured requests.",
            "assumptions": list(data["spec"]["assumptions"])
            + [
                "The demo runs against the bundled mock endpoint, whose latency and token counts "
                "are synthetic. Results are not model benchmark results.",
            ],
            "concurrency": 4,
            "num_requests": 20,
            "warmup_requests": 2,
            "input": {"mode": "tokens", "tokens": 128, "text": None, "texts": None},
            "output": {"max_tokens": 48},
            "stream": True,
            "request_timeout_seconds": 30,
        }
    )
    return BenchmarkProfile.model_validate(data)


def run_demo(output_dir: Path) -> DemoResult:
    output_dir = output_dir.resolve()
    runs_root = output_dir / "runs"
    profile = _demo_profile()

    fast_config = MockServerConfig(ttft_ms=6.0, itl_ms=1.0)
    fast_server = MockOpenAIServer(config=fast_config).start()
    try:
        fast_profile = resolve_profile(profile, endpoint=fast_server.base_url, model="mock-llm")
        fast_run = run_benchmark(
            fast_profile,
            RunOptions(
                output_dir=runs_root / "fast",
                config_source="demo:mock-fast",
                command=["inference-benchmark", "demo", "--output", str(output_dir)],
                extra_warnings=[DEMO_WARNING],
            ),
        )
    finally:
        fast_server.stop()

    slow_config = MockServerConfig(ttft_ms=30.0, itl_ms=4.0)
    slow_server = MockOpenAIServer(config=slow_config).start()
    try:
        slow_profile = resolve_profile(profile, endpoint=slow_server.base_url, model="mock-llm")
        slow_run = run_benchmark(
            slow_profile,
            RunOptions(
                output_dir=runs_root / "slow",
                config_source="demo:mock-slow",
                command=["inference-benchmark", "demo", "--output", str(output_dir)],
                extra_warnings=[DEMO_WARNING],
            ),
        )
    finally:
        slow_server.stop()

    assert fast_run.run_dir is not None
    assert slow_run.run_dir is not None
    comparison = compare_runs(fast_run.run_dir, slow_run.run_dir, threshold=0.10)
    comparison_paths = write_comparison(comparison, output_dir / "comparison")
    return DemoResult(
        fast_run=fast_run,
        slow_run=slow_run,
        comparison=comparison,
        comparison_json=comparison_paths[0],
        comparison_html=comparison_paths[1],
        output_dir=output_dir,
    )
