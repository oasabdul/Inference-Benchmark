from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from inference_benchmark.errors import ReportError
from inference_benchmark.reports.artifacts import (
    build_run_document,
    load_requests,
    load_run_document,
    load_run_result,
    resolve_run_json,
    write_csv_reports,
    write_html_report,
    write_json_report,
)


def test_sample_run_artifacts(sample_run) -> None:
    run_dir = sample_run.run_dir
    assert run_dir is not None
    for name in ("run.json", "requests.jsonl", "requests.csv", "summary.csv", "report.html"):
        assert (run_dir / name).exists()
    document = json.loads((run_dir / "run.json").read_text())
    assert document["schema_version"] == "1.0"
    assert document["run_id"] == sample_run.run_id
    assert document["requests"]["measured_count"] == 6
    assert document["requests"]["warmup_count"] == 1
    assert document["manifest"]["runtime"]["engine"] == "mock-openai"
    assert document["outputs"]["report_html"] == "report.html"


def test_requests_jsonl_has_no_prompt_text(sample_run) -> None:
    run_dir = sample_run.run_dir
    assert run_dir is not None
    text = (run_dir / "requests.jsonl").read_text()
    assert "private inference benchmark uses deterministic synthetic text" not in text
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(records) == 7
    assert "prompt_sha256" in records[0]
    assert "prompt_chars" in records[0]
    assert "content" not in records[0]


def test_requests_csv_shape(sample_run) -> None:
    run_dir = sample_run.run_dir
    assert run_dir is not None
    with (run_dir / "requests.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    assert rows[0]["request_id"].startswith("req_")
    assert rows[0]["status"] == "success"
    assert "itl_chunk_ms" in rows[0]
    assert "chunk_times_ms" in rows[0]


def test_summary_csv_contains_measured_values(sample_run) -> None:
    run_dir = sample_run.run_dir
    assert run_dir is not None
    with (run_dir / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = {(row["section"], row["metric"]): row for row in rows}
    assert values[("counts", "total")]["value"] == "6"
    assert values[("counts", "warmup_excluded")]["value"] == "1"
    assert values[("throughput_output", "aggregate_per_second")]["status"] == "measured"
    assert values[("latency", "e2e_latency_ms_p95")]["samples"] == "6"


def test_html_report_is_self_contained(sample_run) -> None:
    run_dir = sample_run.run_dir
    assert run_dir is not None
    html = (run_dir / "report.html").read_text()
    assert "<!doctype html>" in html
    assert '<svg viewBox="' in html
    assert "mock-openai" in html
    assert "inference-benchmark" in html
    assert "Aggregate output throughput" in html
    assert "Warnings and limitations" in html
    assert "private inference benchmark uses deterministic synthetic text" not in html
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "cdn." not in html.lower()


def test_load_run_result_round_trip(sample_run) -> None:
    loaded = load_run_result(sample_run.run_dir)
    assert loaded.run_id == sample_run.run_id
    assert loaded.profile.metadata.name == "test-profile"
    assert len(loaded.records) == len(sample_run.records)
    assert loaded.summary["counts"]["total"] == 6
    assert loaded.config_hash == sample_run.config_hash


def test_load_requests_helper(sample_run) -> None:
    document, run_dir = load_run_document(sample_run.run_dir)
    records = load_requests(run_dir, document)
    assert len(records) == 7
    assert records[0].request_id.startswith("req_")


def test_render_json_report_to_file(sample_run, tmp_path: Path) -> None:
    destination = tmp_path / "reports" / "report.json"
    document = write_json_report(sample_run, destination)
    assert destination.exists()
    assert json.loads(destination.read_text())["run_id"] == sample_run.run_id
    assert document["summary"] == sample_run.summary


def test_render_html_report_to_file(sample_run, tmp_path: Path) -> None:
    destination = tmp_path / "reports" / "custom.html"
    path = write_html_report(sample_run, destination)
    assert path == destination
    assert "<html" in destination.read_text()


def test_write_csv_reports_to_directory(sample_run, tmp_path: Path) -> None:
    paths = write_csv_reports(sample_run, tmp_path / "csv")
    assert [path.name for path in paths] == ["requests.csv", "summary.csv"]
    assert all(path.exists() for path in paths)


def test_build_run_document_includes_config_and_hashes(sample_run) -> None:
    document = build_run_document(sample_run)
    assert document["config"]["sha256"] == sample_run.config_hash
    assert document["manifest_sha256"] == sample_run.manifest_hash
    assert document["config"]["profile"]["apiVersion"] == "pai/v1"


def test_resolve_run_json_accepts_directory_and_file(sample_run) -> None:
    assert resolve_run_json(sample_run.run_dir).name == "run.json"
    assert resolve_run_json(sample_run.run_dir / "run.json") == sample_run.run_dir / "run.json"


def test_invalid_run_schema(tmp_path: Path) -> None:
    path = tmp_path / "run"
    path.mkdir()
    (path / "run.json").write_text(json.dumps({"schema_version": "999"}), encoding="utf-8")
    with pytest.raises(ReportError, match="unsupported run schema"):
        load_run_document(path)


def test_missing_run_document(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="not found"):
        load_run_document(tmp_path / "missing")


def test_malformed_run_document(tmp_path: Path) -> None:
    path = tmp_path / "run"
    path.mkdir()
    (path / "run.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ReportError, match="cannot read"):
        load_run_document(path)


def test_missing_requests_file(sample_run, tmp_path: Path) -> None:
    document = build_run_document(sample_run)
    with pytest.raises(ReportError, match="cannot read request records"):
        load_requests(tmp_path, document)
