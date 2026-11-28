from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support import comparison_run_document, write_run_document

from inference_benchmark.errors import ConfigError
from inference_benchmark.reports.compare import (
    compare_documents,
    compare_runs,
    comparison_exit_code,
    write_comparison,
)


def test_compatible_runs_are_stable() -> None:
    first = comparison_run_document(run_id="bench_1" * 8)
    second = comparison_run_document(run_id="bench_2" * 8)
    document = compare_documents(first, second)
    assert document["comparable"] is True
    assert document["verdict"] == "stable"
    assert document["regressions"] == []
    assert all(
        check["status"] in {"match", "not_recorded"} for check in document["compatibility_checks"]
    )


def test_throughput_drop_is_regression() -> None:
    first = comparison_run_document(output_tps=100.0, input_tps=200.0)
    second = comparison_run_document(output_tps=80.0, input_tps=160.0)
    document = compare_documents(first, second, threshold=0.10)
    assert document["comparable"] is True
    assert "output_tokens_per_second" in document["regressions"]
    assert "input_tokens_per_second" in document["regressions"]
    output_metric = next(
        metric for metric in document["metrics"] if metric["key"] == "output_tokens_per_second"
    )
    assert output_metric["delta_percent"] == pytest.approx(-20.0)
    assert output_metric["status"] == "regression"


def test_latency_increase_is_regression() -> None:
    first = comparison_run_document(e2e_p95=100.0, ttft_p95=50.0, itl_p95=10.0)
    second = comparison_run_document(e2e_p95=130.0, ttft_p95=70.0, itl_p95=15.0)
    document = compare_documents(first, second, threshold=0.10)
    assert {"e2e_latency_ms_p95", "ttft_ms_p95", "itl_ms_p95"}.issubset(
        set(document["regressions"])
    )


def test_threshold_is_configurable() -> None:
    first = comparison_run_document(output_tps=100.0)
    second = comparison_run_document(output_tps=92.0)
    assert compare_documents(first, second, threshold=0.05)["verdict"] == "regression"
    assert compare_documents(first, second, threshold=0.10)["verdict"] == "stable"


def test_invalid_threshold() -> None:
    first = comparison_run_document()
    with pytest.raises(ConfigError):
        compare_documents(first, first, threshold=1.5)


def test_incomplete_documents_are_config_errors() -> None:
    document = comparison_run_document()
    with pytest.raises(ConfigError, match="missing config or summary"):
        compare_documents({}, document)
    broken = comparison_run_document()
    broken["summary"] = {}
    with pytest.raises(ConfigError, match="summary is missing"):
        compare_documents(document, broken)


def test_small_sample_is_never_flagged() -> None:
    first = comparison_run_document(output_tps=100.0, count=10)
    second = comparison_run_document(output_tps=30.0, count=10)
    document = compare_documents(first, second, threshold=0.10)
    output_metric = next(
        metric for metric in document["metrics"] if metric["key"] == "output_tokens_per_second"
    )
    assert output_metric["status"] == "insufficient_samples"
    assert output_metric["regression"] is False
    assert document["regressions"] == []
    assert any("Fewer than 20 samples" in warning for warning in document["warnings"])


def test_info_difference_does_not_refuse_comparison() -> None:
    first = comparison_run_document()
    second = comparison_run_document(
        workload={"endpoint": "http://other.test:8000"},
    )
    document = compare_documents(first, second)
    assert document["comparable"] is True
    assert any("endpoint" in warning for warning in document["warnings"])


def test_model_difference_refuses_comparison() -> None:
    first = comparison_run_document(model="model-a")
    second = comparison_run_document(model="model-b")
    document = compare_documents(first, second)
    assert document["comparable"] is False
    assert document["verdict"] == "not_directly_comparable"
    assert document["regressions"] == []
    assert all(metric["status"] == "not_directly_comparable" for metric in document["metrics"])
    assert any(check["field"] == "model" for check in document["material_differences"])


def test_gpu_difference_refuses_comparison() -> None:
    first = comparison_run_document(gpu="NVIDIA H100 80GB HBM3")
    second = comparison_run_document(gpu="NVIDIA L40S")
    document = compare_documents(first, second)
    assert document["comparable"] is False
    assert any(check["field"] == "gpu" for check in document["material_differences"])


def test_runtime_difference_refuses_comparison() -> None:
    first = comparison_run_document(engine="vllm", engine_version="0.8.5")
    second = comparison_run_document(engine="sglang", engine_version="0.4.0")
    document = compare_documents(first, second)
    assert document["comparable"] is False


def test_quantization_difference_refuses_comparison() -> None:
    first = comparison_run_document(quantization="fp16")
    second = comparison_run_document(quantization="fp8")
    assert compare_documents(first, second)["comparable"] is False


def test_context_difference_refuses_comparison() -> None:
    first = comparison_run_document(context_length=8192)
    second = comparison_run_document(context_length=32768)
    assert compare_documents(first, second)["comparable"] is False


def test_workload_difference_refuses_comparison() -> None:
    first = comparison_run_document(closed=True)
    second = comparison_run_document(closed=False)
    assert compare_documents(first, second)["comparable"] is False


def test_no_gpu_recorded_is_warning_not_refusal() -> None:
    first = comparison_run_document(gpu=None, cuda=None, driver=None)
    second = comparison_run_document(gpu=None, cuda=None, driver=None)
    document = compare_documents(first, second)
    assert document["comparable"] is True
    assert any("No GPU hardware" in warning for warning in document["warnings"])


def test_unavailable_metric() -> None:
    first = comparison_run_document()
    second = comparison_run_document()
    second["summary"]["throughput"]["output"]["aggregate_per_second"] = None
    second["summary"]["throughput"]["output"]["status"] = "unavailable_incomplete_usage"
    document = compare_documents(first, second)
    metric = next(
        metric for metric in document["metrics"] if metric["key"] == "output_tokens_per_second"
    )
    assert metric["status"] == "unavailable"
    assert metric["regression"] is False


def test_success_rate_drop_is_regression() -> None:
    first = comparison_run_document(success_rate=1.0, count=40)
    second = comparison_run_document(success_rate=0.5, count=40)
    document = compare_documents(first, second)
    metric = next(metric for metric in document["metrics"] if metric["key"] == "success_rate")
    assert metric["status"] == "regression"
    assert "success_rate" in document["regressions"]


def test_comparison_writes_html_and_json(tmp_path: Path) -> None:
    first = comparison_run_document()
    second = comparison_run_document(output_tps=70.0)
    document = compare_documents(first, second)
    paths = write_comparison(document, tmp_path / "comparison")
    assert [path.name for path in paths] == ["comparison.json", "comparison.html"]
    loaded = json.loads((tmp_path / "comparison" / "comparison.json").read_text())
    assert loaded["verdict"] == "regression"
    html = (tmp_path / "comparison" / "comparison.html").read_text()
    assert "<!doctype html>" in html
    assert "not statistical significance" in html
    assert "cdn." not in html.lower()


def test_compare_runs_from_directories(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    write_run_document(first_dir, comparison_run_document())
    write_run_document(second_dir, comparison_run_document(output_tps=50.0))
    document = compare_runs(first_dir, second_dir, threshold=0.10)
    assert "output_tokens_per_second" in document["regressions"]


def test_comparison_exit_code() -> None:
    document = {"regressions": ["throughput"]}
    assert comparison_exit_code(document, fail_on_regression=True) == 2
    assert comparison_exit_code(document, fail_on_regression=False) == 0
    assert comparison_exit_code({"regressions": []}, fail_on_regression=True) == 0


def test_comparison_schema_and_notes() -> None:
    document = compare_documents(comparison_run_document(), comparison_run_document())
    assert document["schema_version"] == "1.0"
    assert document["threshold"] == 0.10
    assert document["notes"]
    assert document["run1"]["run_id"].startswith("bench_")
    assert document["run2"]["profile"] == "test-profile"
    assert any("mock inference engine" in warning for warning in document["warnings"])
