"""Run directory layout and JSON/CSV/HTML persistence."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from inference_benchmark import __version__
from inference_benchmark.config import BenchmarkProfile
from inference_benchmark.errors import ReportError
from inference_benchmark.models import RequestRecord, RunResult
from inference_benchmark.reports.html_report import render_comparison_html, render_html
from inference_benchmark.util import atomic_write_text

RUN_SCHEMA_VERSION = "1.0"

REQUEST_COLUMNS = [
    "request_id",
    "index",
    "warmup",
    "scheduled_at",
    "started_at",
    "completed_at",
    "status",
    "http_status",
    "error_type",
    "error_code",
    "error_message",
    "model",
    "endpoint",
    "stream",
    "input_mode",
    "prompt_sha256",
    "prompt_chars",
    "requested_input_tokens",
    "requested_output_tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "input_tokens_source",
    "output_tokens_source",
    "usage_reported",
    "ttft_ms",
    "ttft_status",
    "chunk_times_ms",
    "itl_chunk_ms",
    "itl_unit",
    "chunk_count",
    "e2e_latency_ms",
    "output_tokens_per_second",
    "client_queue_ms",
    "finish_reason",
    "response_id",
    "sse_event_count",
]


def build_run_document(run: RunResult) -> dict[str, Any]:
    measured = [record for record in run.records if not record.warmup]
    warmup = [record for record in run.records if record.warmup]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "package": {"name": "inference-benchmark", "version": __version__},
        "run_id": run.run_id,
        "created_at": run.created_at,
        "status": run.status,
        "command": run.command,
        "config": {
            "source": run.config_source,
            "sha256": run.config_hash,
            "profile": run.profile.model_dump(mode="json"),
        },
        "manifest": run.manifest,
        "manifest_sha256": run.manifest_hash,
        "summary": run.summary,
        "telemetry": run.telemetry,
        "warnings": run.warnings,
        "errors": run.errors,
        "requests": {
            "file": "requests.jsonl",
            "count": len(run.records),
            "measured_count": len(measured),
            "warmup_count": len(warmup),
        },
        "outputs": {},
    }


def _requests_jsonl(records: list[RequestRecord]) -> str:
    lines = [
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
        for record in records
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _requests_csv(records: list[RequestRecord]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=REQUEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        payload = record.model_dump(mode="json")
        payload["chunk_times_ms"] = json.dumps(payload["chunk_times_ms"], separators=(",", ":"))
        payload["itl_chunk_ms"] = json.dumps(payload["itl_chunk_ms"], separators=(",", ":"))
        writer.writerow({column: payload.get(column) for column in REQUEST_COLUMNS})
    return buffer.getvalue()


def _summary_csv(summary: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["section", "metric", "value", "unit", "status", "samples"])

    counts = summary.get("counts", {})
    rates = summary.get("rates", {})
    for key in ("total", "success", "failure", "cancelled", "warmup_excluded"):
        writer.writerow(["counts", key, counts.get(key, 0), "requests", "", counts.get(key, 0)])
    for key in ("success", "failure", "cancelled"):
        writer.writerow(["rates", key, rates.get(key, ""), "fraction", "", counts.get("total", 0)])

    window = summary.get("measurement_window", {})
    writer.writerow(
        [
            "measurement_window",
            "seconds",
            window.get("seconds", ""),
            "s",
            "",
            counts.get("total", 0),
        ]
    )

    throughput = summary.get("throughput", {})
    for name in ("output", "input"):
        block = throughput.get(name, {})
        writer.writerow(
            [
                f"throughput_{name}",
                "aggregate_per_second",
                block.get("aggregate_per_second", ""),
                "tokens/s",
                block.get("status", ""),
                block.get("successful_requests", 0),
            ]
        )
        writer.writerow(
            [
                f"throughput_{name}",
                "total",
                block.get("total", ""),
                "tokens",
                block.get("status", ""),
                block.get("successful_requests", 0),
            ]
        )
        writer.writerow(
            [
                f"throughput_{name}",
                "measured_requests",
                block.get("measured_requests", 0),
                "requests",
                block.get("status", ""),
                block.get("successful_requests", 0),
            ]
        )
    for key in (
        "successful_requests_per_second",
        "attempted_requests_per_second",
        "window_seconds",
    ):
        writer.writerow(
            [
                "throughput",
                key,
                throughput.get(key, ""),
                "requests/s" if key.endswith("per_second") else "s",
                "measured",
                counts.get("total", 0),
            ]
        )

    for key, label in (("ttft_ms", "ttft_ms"), ("itl_ms", "itl_ms"), ("e2e_ms", "e2e_latency_ms")):
        metric = summary.get("latency", {}).get(key, {})
        count = metric.get("count", 0)
        for field in ("min", "median", "p90", "p95", "p99", "max", "mean"):
            writer.writerow(
                [
                    "latency",
                    f"{label}_{field}",
                    metric.get(field, ""),
                    "ms",
                    metric.get("sample_status", ""),
                    count,
                ]
            )
    per_request = summary.get("per_request", {}).get("output_tokens_per_second", {})
    for field in ("min", "median", "p90", "p95", "p99", "max", "mean"):
        writer.writerow(
            [
                "per_request",
                f"output_tokens_per_second_{field}",
                per_request.get(field, ""),
                "tokens/s",
                per_request.get("sample_status", ""),
                per_request.get("count", 0),
            ]
        )

    for error_type, count in summary.get("error_type_counts", {}).items():
        writer.writerow(["errors", error_type, count, "requests", "", count])
    queue = summary.get("queue_time", {})
    writer.writerow(["queue_time", "status", "", "", queue.get("status", ""), 0])
    return buffer.getvalue()


def write_run_artifacts(run: RunResult, output_parent: Path) -> RunResult:
    run_dir = output_parent / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    run.run_dir = run_dir

    document = build_run_document(run)
    atomic_write_text(run_dir / "requests.jsonl", _requests_jsonl(run.records))
    atomic_write_text(run_dir / "requests.csv", _requests_csv(run.records))
    atomic_write_text(run_dir / "summary.csv", _summary_csv(run.summary))
    document["outputs"] = {
        "run_json": "run.json",
        "requests_jsonl": "requests.jsonl",
        "requests_csv": "requests.csv",
        "summary_csv": "summary.csv",
        "report_html": "report.html",
    }
    atomic_write_text(run_dir / "report.html", render_html(run, document))
    atomic_write_text(
        run_dir / "run.json", json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    )
    run.outputs = dict(document["outputs"])
    return run


def resolve_run_json(path: Path) -> Path:
    candidate = path / "run.json" if path.is_dir() else path
    if not candidate.exists() or not candidate.is_file():
        raise ReportError(f"run document not found: {candidate}")
    return candidate


def load_run_document(path: Path) -> tuple[dict[str, Any], Path]:
    run_json = resolve_run_json(path)
    try:
        document = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"cannot read run document {run_json}: {exc}") from exc
    if not isinstance(document, dict):
        raise ReportError(f"run document {run_json} must be a JSON object")
    if document.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ReportError(
            f"unsupported run schema {document.get('schema_version')!r}; "
            f"expected {RUN_SCHEMA_VERSION}"
        )
    return document, run_json.parent


def load_requests(run_dir: Path, document: dict[str, Any]) -> list[RequestRecord]:
    file_name = document.get("requests", {}).get("file", "requests.jsonl")
    path = run_dir / file_name
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReportError(f"cannot read request records {path}: {exc}") from exc
    records: list[RequestRecord] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(RequestRecord.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ReportError(f"invalid request record at {path}:{line_number}: {exc}") from exc
    return records


def load_run_result(path: Path) -> RunResult:
    document, run_dir = load_run_document(path)
    try:
        profile = BenchmarkProfile.model_validate(document["config"]["profile"])
        records = load_requests(run_dir, document)
        result = RunResult(
            run_id=document["run_id"],
            created_at=document["created_at"],
            status=document["status"],
            command=document.get("command", []),
            profile=profile,
            config_source=document["config"].get("source", "unknown"),
            config_hash=document["config"]["sha256"],
            manifest=document["manifest"],
            manifest_hash=document["manifest_sha256"],
            records=records,
            summary=document["summary"],
            telemetry=document.get("telemetry", {}),
            warnings=document.get("warnings", []),
            errors=document.get("errors", []),
            run_dir=run_dir,
            outputs=document.get("outputs", {}),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReportError(f"run document {run_dir / 'run.json'} is incomplete: {exc}") from exc
    return result


def write_csv_reports(run: RunResult, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    requests_path = destination / "requests.csv"
    summary_path = destination / "summary.csv"
    atomic_write_text(requests_path, _requests_csv(run.records))
    atomic_write_text(summary_path, _summary_csv(run.summary))
    return [requests_path, summary_path]


def write_html_report(run: RunResult, destination: Path) -> Path:
    document, _ = load_run_document(run.run_dir) if run.run_dir else ({}, None)
    if not document:
        document = build_run_document(run)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(destination, render_html(run, document))
    return destination


def write_json_report(run: RunResult, destination: Path | None) -> dict[str, Any]:
    document, _ = load_run_document(run.run_dir) if run.run_dir else ({}, None)
    if not document:
        document = build_run_document(run)
    if destination is not None:
        atomic_write_text(destination, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    return document


def write_html_comparison_document(document: dict[str, Any], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(destination, render_comparison_html(document))
    return destination
