"""Result and request-record models shared by the runner and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from inference_benchmark.config import BenchmarkProfile

Status = Literal["success", "error", "cancelled"]


class RequestRecord(BaseModel):
    """One measured attempt.

    Prompt text and model output are deliberately not stored. Only a prompt
    hash, character count, and aggregate response metadata are retained.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str
    index: int
    warmup: bool = False
    scheduled_at: str
    started_at: str
    completed_at: str
    status: Status
    http_status: int | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None

    model: str
    endpoint: str
    stream: bool
    input_mode: str
    prompt_sha256: str
    prompt_chars: int
    requested_input_tokens: int | None = None
    requested_output_tokens: int

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    input_tokens_source: Literal["usage", "unavailable"] = "unavailable"
    output_tokens_source: Literal["usage", "unavailable"] = "unavailable"
    usage_reported: bool = False

    ttft_ms: float | None = None
    ttft_status: Literal["measured", "unavailable_non_streaming", "unavailable_no_content"] = (
        "unavailable_no_content"
    )
    chunk_times_ms: list[float] = field(default_factory=list)
    itl_chunk_ms: list[float] = field(default_factory=list)
    itl_unit: Literal["sse_content_chunk"] = "sse_content_chunk"
    chunk_count: int = 0
    e2e_latency_ms: float = 0.0
    output_tokens_per_second: float | None = None

    client_queue_ms: float = 0.0
    finish_reason: str | None = None
    response_id: str | None = None
    sse_event_count: int = 0


@dataclass
class RunResult:
    run_id: str
    created_at: str
    status: Literal["success", "failed", "cancelled"]
    command: list[str]
    profile: BenchmarkProfile
    config_source: str
    config_hash: str
    manifest: dict[str, Any]
    manifest_hash: str
    records: list[RequestRecord]
    summary: dict[str, Any]
    telemetry: dict[str, Any]
    warnings: list[str]
    errors: list[dict[str, Any]]
    run_dir: Path | None = None
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def measured_records(self) -> list[RequestRecord]:
        return [record for record in self.records if not record.warmup]

    def summary_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "status": self.status,
            "run_dir": str(self.run_dir) if self.run_dir else None,
            "profile": self.profile.metadata.name,
            "model": self.profile.spec.model,
            "endpoint": self.profile.spec.endpoint,
            "config_hash": self.config_hash,
            "summary": self.summary,
            "warnings": self.warnings,
        }
