from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml
from tests.support import comparison_run_document, write_profile, write_run_document
from typer.testing import CliRunner

from inference_benchmark.cli import app, main

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "inference-benchmark 0.1.0"


def test_main_maps_usage_errors_to_config_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["inference-benchmark", "run"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 3


def test_profiles_json() -> None:
    result = runner.invoke(app, ["profiles", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert {item["name"] for item in payload} == {
        "single-user-chat",
        "concurrent-chat",
        "coding-assistant",
        "long-context",
        "batch-throughput",
        "mixed",
    }
    assert all(item["assumptions"] for item in payload)


def test_profiles_export(tmp_path: Path) -> None:
    result = runner.invoke(app, ["profiles", "--export", str(tmp_path)])
    assert result.exit_code == 0
    assert len(list(tmp_path.glob("*.yaml"))) == 6


def test_validate_valid(tmp_path: Path) -> None:
    profile = write_profile(tmp_path / "profile.yaml")
    result = runner.invoke(app, ["validate", "--config", str(profile), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["valid"] is True
    assert payload["profile"]["metadata"]["name"] == "test-profile"


def test_validate_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"apiVersion": "pai/v1", "kind": "Wrong"}), encoding="utf-8")
    result = runner.invoke(app, ["validate", "--config", str(path), "--json"])
    assert result.exit_code == 3
    payload = json.loads(result.output)
    assert "error" in payload


def test_validate_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", "--config", str(tmp_path / "missing.yaml")])
    assert result.exit_code == 3


def test_run_json_success(tmp_path: Path, mock_server) -> None:
    profile = write_profile(
        tmp_path / "profile.yaml",
        num_requests=3,
        warmup_requests=0,
        concurrency=1,
        input={"mode": "tokens", "tokens": 16, "text": None, "texts": None},
        output={"max_tokens": 4},
    )
    output = tmp_path / "runs"
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(profile),
            "--endpoint",
            mock_server.base_url,
            "--model",
            "mock-llm",
            "--output",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "success"
    assert payload["summary"]["counts"]["total"] == 3
    run_dir = Path(payload["run_dir"])
    assert run_dir.exists()
    assert (run_dir / "report.html").exists()
    assert (run_dir / "run.json").exists()


def test_run_builtin_profile(tmp_path: Path, mock_server) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--profile",
            "single-user-chat",
            "--endpoint",
            mock_server.base_url,
            "--model",
            "mock-llm",
            "--output",
            str(tmp_path / "runs"),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["profile"] == "single-user-chat"
    assert payload["summary"]["counts"]["total"] == 20


def test_run_config_and_profile_conflict(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["run", "--config", str(tmp_path / "x.yaml"), "--profile", "concurrent-chat"],
    )
    assert result.exit_code == 3


def test_run_missing_model(tmp_path: Path, mock_server) -> None:
    profile = write_profile(tmp_path / "profile.yaml", num_requests=1, warmup_requests=0)
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(profile),
            "--endpoint",
            mock_server.base_url,
        ],
    )
    assert result.exit_code == 3


def test_run_endpoint_unavailable(tmp_path: Path) -> None:
    profile = write_profile(tmp_path / "profile.yaml", num_requests=1, warmup_requests=0)
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(profile),
            "--endpoint",
            "http://127.0.0.1:1",
            "--model",
            "mock-llm",
            "--output",
            str(tmp_path / "runs"),
            "--json",
        ],
    )
    assert result.exit_code == 4
    payload = json.loads(result.output)
    assert "unavailable" in payload["error"]["message"]


def test_run_failed_benchmark(tmp_path: Path, mock_server) -> None:
    profile = write_profile(
        tmp_path / "profile.yaml",
        num_requests=2,
        warmup_requests=0,
        concurrency=1,
        input={"mode": "text", "text": "__HTTP_500__", "tokens": None, "texts": None},
        output={"max_tokens": 4},
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(profile),
            "--endpoint",
            mock_server.base_url,
            "--model",
            "mock-llm",
            "--output",
            str(tmp_path / "runs"),
            "--json",
        ],
    )
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["status"] == "failed"
    assert payload["summary"]["counts"]["success"] == 0


def _mixed_outcome_profile(
    path: Path,
    *,
    num_requests: int = 4,
    warmup_requests: int = 0,
    texts: list[str] | None = None,
) -> Path:
    return write_profile(
        path,
        num_requests=num_requests,
        warmup_requests=warmup_requests,
        concurrency=1,
        input={
            "mode": "pool",
            "tokens": None,
            "text": None,
            "texts": texts or ["ok", "__HTTP_500__"],
        },
        output={"max_tokens": 4},
    )


def _run_profile(
    profile: Path,
    mock_server,
    output: Path,
    *extra: str,
):
    return runner.invoke(
        app,
        [
            "run",
            "--config",
            str(profile),
            "--endpoint",
            mock_server.base_url,
            "--model",
            "mock-llm",
            "--output",
            str(output),
            *extra,
        ],
    )


def test_run_quality_gate_passes_at_boundary(tmp_path: Path, mock_server) -> None:
    profile = _mixed_outcome_profile(tmp_path / "profile.yaml")
    output = tmp_path / "runs"
    result = _run_profile(
        profile,
        mock_server,
        output,
        "--fail-on-success-rate",
        "0.5",
        "--fail-on-error-rate",
        "0.5",
        "--json",
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "success"
    assert payload["summary"]["counts"]["success"] == 2
    assert payload["summary"]["counts"]["failure"] == 2
    gate = payload["quality_gate"]
    assert gate["passed"] is True
    assert [check["status"] for check in gate["checks"]] == ["passed", "passed"]
    assert gate["checks"][0]["measured"] == 0.5
    assert gate["checks"][1]["measured"] == 0.5
    assert Path(payload["run_dir"], "run.json").exists()


def test_run_quality_gate_success_rate_breach(tmp_path: Path, mock_server) -> None:
    profile = _mixed_outcome_profile(tmp_path / "profile.yaml")
    output = tmp_path / "runs"
    result = _run_profile(
        profile,
        mock_server,
        output,
        "--fail-on-success-rate",
        "0.75",
        "--json",
    )
    assert result.exit_code == 2, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "success"
    assert payload["quality_gate"]["passed"] is False
    check = payload["quality_gate"]["checks"][0]
    assert check["metric"] == "success_rate"
    assert check["status"] == "breached"
    assert check["measured"] == 0.5
    assert Path(payload["run_dir"], "report.html").exists()


def test_run_quality_gate_error_rate_breach(tmp_path: Path, mock_server) -> None:
    profile = _mixed_outcome_profile(tmp_path / "profile.yaml")
    result = _run_profile(
        profile,
        mock_server,
        tmp_path / "runs",
        "--fail-on-error-rate",
        "0.49",
    )
    assert result.exit_code == 2, result.output
    assert "Quality gate:" in result.output
    assert "breached" in result.output
    assert "exceeds the maximum" in result.output


def test_run_quality_gate_warmup_is_excluded(tmp_path: Path, mock_server) -> None:
    profile = _mixed_outcome_profile(
        tmp_path / "profile.yaml",
        num_requests=4,
        warmup_requests=2,
        texts=["__HTTP_500__", "ok"],
    )
    result = _run_profile(
        profile,
        mock_server,
        tmp_path / "runs",
        "--fail-on-success-rate",
        "0.5",
        "--json",
    )
    assert result.exit_code == 0, result.output
    counts = json.loads(result.output)["summary"]["counts"]
    assert counts["total"] == 4
    assert counts["warmup_excluded"] == 2
    assert counts["success"] == 2
    assert counts["failure"] == 2
    assert json.loads(result.output)["quality_gate"]["passed"] is True


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--fail-on-success-rate", "-0.1"),
        ("--fail-on-success-rate", "1.5"),
        ("--fail-on-error-rate", "-0.01"),
        ("--fail-on-error-rate", "1.01"),
    ],
)
def test_run_quality_gate_invalid_threshold(
    tmp_path: Path, mock_server, option: str, value: str
) -> None:
    profile = _mixed_outcome_profile(tmp_path / "profile.yaml")
    output = tmp_path / "runs"
    result = _run_profile(profile, mock_server, output, option, value, "--json")
    assert result.exit_code == 3, result.output
    payload = json.loads(result.output)
    assert "between 0.0 and 1.0" in payload["error"]["message"]
    assert not output.exists()


def test_run_quality_gate_does_not_mask_failed_run(tmp_path: Path, mock_server) -> None:
    profile = _mixed_outcome_profile(
        tmp_path / "profile.yaml",
        num_requests=2,
        texts=["__HTTP_500__"],
    )
    result = _run_profile(
        profile,
        mock_server,
        tmp_path / "runs",
        "--fail-on-success-rate",
        "0.5",
        "--json",
    )
    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "failed"
    assert payload["summary"]["rates"]["success"] == 0.0


def test_report_json(sample_run) -> None:
    result = runner.invoke(app, ["report", str(sample_run.run_dir), "--format", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["run_id"] == sample_run.run_id
    assert payload["summary"]["counts"]["total"] == 6


def test_report_html_output(sample_run, tmp_path: Path) -> None:
    destination = tmp_path / "report.html"
    result = runner.invoke(
        app,
        ["report", str(sample_run.run_dir), "--format", "html", "--output", str(destination)],
    )
    assert result.exit_code == 0
    assert destination.exists()
    assert "<svg" in destination.read_text()


def test_report_csv_output(sample_run, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["report", str(sample_run.run_dir), "--format", "csv", "--output", str(tmp_path / "csv")],
    )
    assert result.exit_code == 0
    assert (tmp_path / "csv" / "requests.csv").exists()
    assert (tmp_path / "csv" / "summary.csv").exists()


def test_report_regenerate_all(sample_run) -> None:
    result = runner.invoke(app, ["report", str(sample_run.run_dir)])
    assert result.exit_code == 0
    assert "Regenerated HTML" in result.output


def test_report_invalid_format(sample_run) -> None:
    result = runner.invoke(app, ["report", str(sample_run.run_dir), "--format", "pdf"])
    assert result.exit_code == 3


def test_compare_json_and_fail_flag(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_run_document(first, comparison_run_document())
    write_run_document(second, comparison_run_document(output_tps=50.0))
    result = runner.invoke(
        app,
        ["compare", str(first), str(second), "--json", "--regression-threshold", "0.10"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["verdict"] == "regression"

    failed = runner.invoke(
        app,
        [
            "compare",
            str(first),
            str(second),
            "--json",
            "--fail-on-regression",
        ],
    )
    assert failed.exit_code == 2
    assert json.loads(failed.output)["regressions"]


def test_compare_writes_output(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_run_document(first, comparison_run_document())
    write_run_document(second, comparison_run_document(output_tps=90.0))
    output = tmp_path / "comparison"
    result = runner.invoke(
        app,
        ["compare", str(first), str(second), "--output", str(output)],
    )
    assert result.exit_code == 0
    assert (output / "comparison.json").exists()
    assert (output / "comparison.html").exists()


def test_compare_missing_run(tmp_path: Path) -> None:
    result = runner.invoke(app, ["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--json"])
    assert result.exit_code == 3


def test_compare_incomplete_run_document(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "run.json").write_text(
        json.dumps({"schema_version": "1.0", "config": {}, "summary": {}}),
        encoding="utf-8",
    )
    (second / "run.json").write_text(json.dumps(comparison_run_document()), encoding="utf-8")
    result = runner.invoke(app, ["compare", str(first), str(second), "--json"])
    assert result.exit_code == 3


def test_demo(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    result = runner.invoke(app, ["demo", "--output", str(output)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (output / "comparison" / "comparison.json").exists()
    assert (output / "comparison" / "comparison.html").exists()
    assert len(list((output / "runs").glob("*/bench_*"))) == 2
    payload = json.loads((output / "comparison" / "comparison.json").read_text())
    assert payload["verdict"] == "regression"
    assert "mock" in (payload["run1"]["engine"] or "")


def test_profiles_human_output() -> None:
    result = runner.invoke(app, ["profiles"])
    assert result.exit_code == 0
    assert "concurrent-chat" in result.output
    assert "Predefined profiles" in result.output


@pytest.mark.parametrize("args", [["--help"], ["run", "--help"]])
def test_help(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0
