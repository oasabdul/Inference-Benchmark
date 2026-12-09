"""Async closed-loop and open-loop load generation.

The client measures with a monotonic clock. A request records:
- client scheduling delay (not endpoint queue time);
- TTFT from the first non-empty SSE content chunk;
- chunk intervals (not token intervals);
- end-to-end latency and success/failure state;
- usage only when the endpoint reports it.

Retries are intentionally absent. A retry would hide tail latency and failure
rate, which are first-class measurements here.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from inference_benchmark import __version__
from inference_benchmark.errors import RemoteStreamError, SSEError
from inference_benchmark.ids import request_id
from inference_benchmark.models import RequestRecord
from inference_benchmark.prompts import PromptSpec
from inference_benchmark.sse import (
    SSEParser,
    is_done_event,
    parse_nonstream_payload,
    parse_stream_data,
)
from inference_benchmark.usage import Usage
from inference_benchmark.util import iso_now, isoformat, truncate_message, utc_now

ERROR_BODY_LIMIT = 64 * 1024
SUCCESS_BODY_LIMIT = 8 * 1024 * 1024


@dataclass(frozen=True)
class RequestSpec:
    index: int
    warmup: bool
    prompt: PromptSpec


@dataclass(frozen=True)
class ExecutorOptions:
    url: str
    endpoint_label: str
    model: str
    stream: bool
    max_tokens: int
    timeout_seconds: float
    include_usage: bool
    temperature: float
    seed: int
    api_key: str | None = None


def _http_error(body: bytes, status: int) -> tuple[str | None, str]:
    """Extract a bounded error message without retaining response content."""

    code: str | None = None
    default_message = f"HTTP {status} response ({len(body)} bytes)"
    message = default_message
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, default_message
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            candidate_code = error.get("code")
            if isinstance(candidate_code, str):
                code = candidate_code
            candidate_message = error.get("message")
            if isinstance(candidate_message, str):
                message = candidate_message
        elif isinstance(error, str):
            message = error
    return code, truncate_message(message) or default_message


async def _read_bounded(response: httpx.Response, limit: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        if total + len(chunk) > limit:
            remaining = max(0, limit - total)
            chunks.append(chunk[:remaining])
            total += remaining
            return b"".join(chunks), True
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), False


class RequestExecutor:
    def __init__(
        self,
        client: httpx.AsyncClient,
        options: ExecutorOptions,
        sink: list[RequestRecord],
    ) -> None:
        self.client = client
        self.options = options
        self.sink = sink
        self.headers = {
            "Accept": "text/event-stream" if options.stream else "application/json",
            "User-Agent": f"inference-benchmark/{__version__}",
        }
        if options.api_key:
            self.headers["Authorization"] = f"Bearer {options.api_key}"

    async def execute(self, spec: RequestSpec, scheduled_monotonic: float) -> RequestRecord:
        started_monotonic = time.perf_counter()
        started_at = iso_now()
        client_queue_ms = max(0.0, (started_monotonic - scheduled_monotonic) * 1000.0)
        scheduled_at = isoformat(utc_now() - dt.timedelta(seconds=client_queue_ms / 1000.0))
        req_id = request_id(self.options.seed, spec.index)
        payload: dict[str, Any] = {
            "model": self.options.model,
            "messages": [{"role": "user", "content": spec.prompt.text}],
            "max_tokens": self.options.max_tokens,
            "temperature": self.options.temperature,
            "stream": self.options.stream,
        }
        if self.options.stream and self.options.include_usage:
            payload["stream_options"] = {"include_usage": True}

        if self.options.stream:
            return await self._stream(
                spec,
                req_id,
                payload,
                scheduled_at,
                started_at,
                started_monotonic,
                client_queue_ms,
            )
        return await self._nonstream(
            spec,
            req_id,
            payload,
            scheduled_at,
            started_at,
            started_monotonic,
            client_queue_ms,
        )

    def _base_record(
        self,
        spec: RequestSpec,
        req_id: str,
        scheduled_at: str,
        started_at: str,
        client_queue_ms: float,
    ) -> dict[str, Any]:
        return {
            "request_id": req_id,
            "index": spec.index,
            "warmup": spec.warmup,
            "scheduled_at": scheduled_at,
            "started_at": started_at,
            "completed_at": started_at,
            "status": "error",
            "http_status": None,
            "error_type": None,
            "error_code": None,
            "error_message": None,
            "model": self.options.model,
            "endpoint": self.options.endpoint_label,
            "stream": self.options.stream,
            "input_mode": spec.prompt.mode,
            "prompt_sha256": spec.prompt.prompt_sha256,
            "prompt_chars": spec.prompt.prompt_chars,
            "requested_input_tokens": spec.prompt.requested_input_tokens,
            "requested_output_tokens": self.options.max_tokens,
            "input_tokens_source": "unavailable",
            "output_tokens_source": "unavailable",
            "ttft_status": (
                "unavailable_no_content" if self.options.stream else "unavailable_non_streaming"
            ),
            "client_queue_ms": client_queue_ms,
        }

    def _finalize(self, record: RequestRecord) -> RequestRecord:
        self.sink.append(record)
        return record

    def _build_record(
        self,
        *,
        base: dict[str, Any],
        status: str,
        completed_monotonic: float,
        started_monotonic: float,
        usage: Usage,
        ttft_ms: float | None,
        content_chunks: int,
        itl_chunk_ms: list[float],
        finish_reason: str | None,
        response_id: str | None,
        sse_event_count: int,
        http_status: int | None,
        error_type: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> RequestRecord:
        e2e_ms = max(0.0, (completed_monotonic - started_monotonic) * 1000.0)
        output_tokens = usage.completion_tokens
        input_tokens = usage.prompt_tokens
        total_tokens = usage.total_tokens
        output_tps = None
        if output_tokens is not None and e2e_ms > 0:
            output_tps = output_tokens / (e2e_ms / 1000.0)
        if content_chunks > 0:
            ttft_status = "measured" if ttft_ms is not None else "unavailable_no_content"
        elif self.options.stream:
            ttft_status = "unavailable_no_content"
        else:
            ttft_status = "unavailable_non_streaming"
        chunk_times_ms: list[float] = []
        if ttft_ms is not None:
            elapsed = ttft_ms
            chunk_times_ms.append(elapsed)
            for interval in itl_chunk_ms:
                elapsed += interval
                chunk_times_ms.append(elapsed)
        return RequestRecord.model_validate(
            {
                **base,
                "completed_at": iso_now(),
                "status": status,
                "http_status": http_status,
                "error_type": error_type,
                "error_code": error_code,
                "error_message": truncate_message(error_message),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_tokens_source": "usage" if input_tokens is not None else "unavailable",
                "output_tokens_source": "usage" if output_tokens is not None else "unavailable",
                "usage_reported": usage.reported,
                "ttft_ms": ttft_ms,
                "ttft_status": ttft_status,
                "chunk_times_ms": chunk_times_ms,
                "itl_chunk_ms": itl_chunk_ms,
                "chunk_count": content_chunks,
                "e2e_latency_ms": e2e_ms,
                "output_tokens_per_second": output_tps,
                "finish_reason": finish_reason,
                "response_id": response_id,
                "sse_event_count": sse_event_count,
            }
        )

    async def _stream(
        self,
        spec: RequestSpec,
        req_id: str,
        payload: dict[str, Any],
        scheduled_at: str,
        started_at: str,
        started_monotonic: float,
        client_queue_ms: float,
    ) -> RequestRecord:
        base = self._base_record(spec, req_id, scheduled_at, started_at, client_queue_ms)
        usage = Usage()
        content_times: list[float] = []
        finish_reason: str | None = None
        response_id: str | None = None
        sse_event_count = 0
        http_status: int | None = None
        completed_monotonic = started_monotonic

        def consume_event(event_data: str) -> bool:
            nonlocal finish_reason, response_id, sse_event_count, usage
            if is_done_event(event_data):
                return True
            sse_event_count += 1
            chunk = parse_stream_data(event_data)
            if chunk is None:
                return False
            if chunk.usage is not None:
                usage = usage.merged_with(chunk.usage)
            if chunk.response_id:
                response_id = chunk.response_id
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.content:
                content_times.append(time.perf_counter())
            return False

        try:
            async with asyncio.timeout(self.options.timeout_seconds):
                async with self.client.stream(
                    "POST", self.options.url, json=payload, headers=self.headers
                ) as response:
                    http_status = response.status_code
                    if not 200 <= response.status_code < 300:
                        body, _ = await _read_bounded(response, ERROR_BODY_LIMIT)
                        completed_monotonic = time.perf_counter()
                        code, message = _http_error(body, response.status_code)
                        return self._finalize(
                            self._build_record(
                                base=base,
                                status="error",
                                completed_monotonic=completed_monotonic,
                                started_monotonic=started_monotonic,
                                usage=Usage(),
                                ttft_ms=None,
                                content_chunks=0,
                                itl_chunk_ms=[],
                                finish_reason=None,
                                response_id=None,
                                sse_event_count=0,
                                http_status=response.status_code,
                                error_type=f"http_{response.status_code}",
                                error_code=code,
                                error_message=message,
                            )
                        )
                    parser = SSEParser()
                    done = False
                    async for line in response.aiter_lines():
                        for event in parser.feed_line(line):
                            if consume_event(event.data):
                                done = True
                                break
                        if done:
                            break
                    if not done:
                        for event in parser.flush():
                            consume_event(event.data)
                    completed_monotonic = time.perf_counter()
        except asyncio.CancelledError:
            completed_monotonic = time.perf_counter()
            record = self._build_record(
                base=base,
                status="cancelled",
                completed_monotonic=completed_monotonic,
                started_monotonic=started_monotonic,
                usage=usage,
                ttft_ms=(
                    (content_times[0] - started_monotonic) * 1000.0 if content_times else None
                ),
                content_chunks=len(content_times),
                itl_chunk_ms=self._intervals(content_times),
                finish_reason=finish_reason,
                response_id=response_id,
                sse_event_count=sse_event_count,
                http_status=http_status,
                error_type="cancelled",
                error_message="request was cancelled locally",
            )
            self._finalize(record)
            raise
        except (TimeoutError, httpx.TimeoutException):
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "timeout",
                    f"request exceeded the {self.options.timeout_seconds:g}s timeout",
                )
            )
        except SSEError as exc:
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "malformed_sse",
                    str(exc),
                )
            )
        except RemoteStreamError as exc:
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "remote_stream_error",
                    str(exc),
                )
            )
        except httpx.RequestError as exc:
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "connection_error",
                    f"{type(exc).__name__}: {exc}",
                )
            )
        except Exception as exc:  # noqa: BLE001 - turn unexpected failures into a record
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "client_error",
                    f"{type(exc).__name__}: {exc}",
                )
            )

        if not content_times and finish_reason is None and usage.completion_tokens is None:
            return self._finalize(
                self._error_from_exception(
                    base,
                    started_monotonic,
                    completed_monotonic,
                    usage,
                    content_times,
                    finish_reason,
                    response_id,
                    sse_event_count,
                    http_status,
                    "empty_response",
                    "stream ended without content, a finish reason, or usage",
                )
            )
        ttft_ms = (content_times[0] - started_monotonic) * 1000.0 if content_times else None
        return self._finalize(
            self._build_record(
                base=base,
                status="success",
                completed_monotonic=completed_monotonic,
                started_monotonic=started_monotonic,
                usage=usage,
                ttft_ms=ttft_ms,
                content_chunks=len(content_times),
                itl_chunk_ms=self._intervals(content_times),
                finish_reason=finish_reason,
                response_id=response_id,
                sse_event_count=sse_event_count,
                http_status=http_status,
            )
        )

    @staticmethod
    def _intervals(times: list[float]) -> list[float]:
        return [(times[index + 1] - times[index]) * 1000.0 for index in range(len(times) - 1)]

    def _error_from_exception(
        self,
        base: dict[str, Any],
        started_monotonic: float,
        completed_monotonic: float,
        usage: Usage,
        content_times: list[float],
        finish_reason: str | None,
        response_id: str | None,
        sse_event_count: int,
        http_status: int | None,
        error_type: str,
        message: str,
    ) -> RequestRecord:
        return self._build_record(
            base=base,
            status="error",
            completed_monotonic=completed_monotonic,
            started_monotonic=started_monotonic,
            usage=usage,
            ttft_ms=(content_times[0] - started_monotonic) * 1000.0 if content_times else None,
            content_chunks=len(content_times),
            itl_chunk_ms=self._intervals(content_times),
            finish_reason=finish_reason,
            response_id=response_id,
            sse_event_count=sse_event_count,
            http_status=http_status,
            error_type=error_type,
            error_message=message,
        )

    async def _nonstream(
        self,
        spec: RequestSpec,
        req_id: str,
        payload: dict[str, Any],
        scheduled_at: str,
        started_at: str,
        started_monotonic: float,
        client_queue_ms: float,
    ) -> RequestRecord:
        base = self._base_record(spec, req_id, scheduled_at, started_at, client_queue_ms)
        http_status: int | None = None
        completed_monotonic = started_monotonic
        try:
            async with asyncio.timeout(self.options.timeout_seconds):
                async with self.client.stream(
                    "POST", self.options.url, json=payload, headers=self.headers
                ) as response:
                    http_status = response.status_code
                    if not 200 <= response.status_code < 300:
                        body, _ = await _read_bounded(response, ERROR_BODY_LIMIT)
                        completed_monotonic = time.perf_counter()
                        code, message = _http_error(body, response.status_code)
                        return self._finalize(
                            self._build_record(
                                base=base,
                                status="error",
                                completed_monotonic=completed_monotonic,
                                started_monotonic=started_monotonic,
                                usage=Usage(),
                                ttft_ms=None,
                                content_chunks=0,
                                itl_chunk_ms=[],
                                finish_reason=None,
                                response_id=None,
                                sse_event_count=0,
                                http_status=response.status_code,
                                error_type=f"http_{response.status_code}",
                                error_code=code,
                                error_message=message,
                            )
                        )
                    body, truncated = await _read_bounded(response, SUCCESS_BODY_LIMIT)
                    completed_monotonic = time.perf_counter()
                    if truncated:
                        return self._finalize(
                            self._build_record(
                                base=base,
                                status="error",
                                completed_monotonic=completed_monotonic,
                                started_monotonic=started_monotonic,
                                usage=Usage(),
                                ttft_ms=None,
                                content_chunks=0,
                                itl_chunk_ms=[],
                                finish_reason=None,
                                response_id=None,
                                sse_event_count=0,
                                http_status=response.status_code,
                                error_type="response_too_large",
                                error_message=(
                                    f"response exceeded the {SUCCESS_BODY_LIMIT}-byte safety limit"
                                ),
                            )
                        )
            try:
                parsed = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                return self._finalize(
                    self._build_record(
                        base=base,
                        status="error",
                        completed_monotonic=completed_monotonic,
                        started_monotonic=started_monotonic,
                        usage=Usage(),
                        ttft_ms=None,
                        content_chunks=0,
                        itl_chunk_ms=[],
                        finish_reason=None,
                        response_id=None,
                        sse_event_count=0,
                        http_status=http_status,
                        error_type="invalid_response",
                        error_message=f"invalid JSON in response: {type(exc).__name__}",
                    )
                )
            completion = parse_nonstream_payload(parsed)
        except asyncio.CancelledError:
            completed_monotonic = time.perf_counter()
            record = self._build_record(
                base=base,
                status="cancelled",
                completed_monotonic=completed_monotonic,
                started_monotonic=started_monotonic,
                usage=Usage(),
                ttft_ms=None,
                content_chunks=0,
                itl_chunk_ms=[],
                finish_reason=None,
                response_id=None,
                sse_event_count=0,
                http_status=http_status,
                error_type="cancelled",
                error_message="request was cancelled locally",
            )
            self._finalize(record)
            raise
        except (TimeoutError, httpx.TimeoutException):
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._build_record(
                    base=base,
                    status="error",
                    completed_monotonic=completed_monotonic,
                    started_monotonic=started_monotonic,
                    usage=Usage(),
                    ttft_ms=None,
                    content_chunks=0,
                    itl_chunk_ms=[],
                    finish_reason=None,
                    response_id=None,
                    sse_event_count=0,
                    http_status=http_status,
                    error_type="timeout",
                    error_message=f"request exceeded the {self.options.timeout_seconds:g}s timeout",
                )
            )
        except (SSEError, RemoteStreamError) as exc:
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._build_record(
                    base=base,
                    status="error",
                    completed_monotonic=completed_monotonic,
                    started_monotonic=started_monotonic,
                    usage=Usage(),
                    ttft_ms=None,
                    content_chunks=0,
                    itl_chunk_ms=[],
                    finish_reason=None,
                    response_id=None,
                    sse_event_count=0,
                    http_status=http_status,
                    error_type="invalid_response",
                    error_message=str(exc),
                )
            )
        except httpx.RequestError as exc:
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._build_record(
                    base=base,
                    status="error",
                    completed_monotonic=completed_monotonic,
                    started_monotonic=started_monotonic,
                    usage=Usage(),
                    ttft_ms=None,
                    content_chunks=0,
                    itl_chunk_ms=[],
                    finish_reason=None,
                    response_id=None,
                    sse_event_count=0,
                    http_status=http_status,
                    error_type="connection_error",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )
        except Exception as exc:  # noqa: BLE001
            completed_monotonic = time.perf_counter()
            return self._finalize(
                self._build_record(
                    base=base,
                    status="error",
                    completed_monotonic=completed_monotonic,
                    started_monotonic=started_monotonic,
                    usage=Usage(),
                    ttft_ms=None,
                    content_chunks=0,
                    itl_chunk_ms=[],
                    finish_reason=None,
                    response_id=None,
                    sse_event_count=0,
                    http_status=http_status,
                    error_type="client_error",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )

        return self._finalize(
            self._build_record(
                base=base,
                status="success",
                completed_monotonic=completed_monotonic,
                started_monotonic=started_monotonic,
                usage=completion.usage,
                ttft_ms=None,
                content_chunks=0,
                itl_chunk_ms=[],
                finish_reason=completion.finish_reason,
                response_id=completion.response_id,
                sse_event_count=0,
                http_status=http_status,
            )
        )


async def run_closed_loop(
    executor: RequestExecutor,
    specs: Iterable[RequestSpec],
    concurrency: int,
) -> None:
    pending = deque(specs)
    if not pending:
        return
    worker_count = min(max(1, concurrency), len(pending))

    async def worker() -> None:
        while pending:
            spec = pending.popleft()
            scheduled = time.perf_counter()
            await executor.execute(spec, scheduled)

    await asyncio.gather(*(worker() for _ in range(worker_count)))


async def run_open_loop(
    executor: RequestExecutor,
    specs: Iterable[RequestSpec],
    *,
    rate_per_second: float,
    concurrency: int,
) -> None:
    if rate_per_second <= 0:
        raise ValueError("rate_per_second must be positive")
    semaphore = asyncio.Semaphore(max(1, concurrency))
    tasks: list[asyncio.Task[None]] = []
    start = time.perf_counter()

    async def guarded(spec: RequestSpec, scheduled: float) -> None:
        async with semaphore:
            await executor.execute(spec, scheduled)

    for position, spec in enumerate(specs):
        scheduled = start + position / rate_per_second
        delay = scheduled - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(guarded(spec, scheduled)))
    if tasks:
        await asyncio.gather(*tasks)
