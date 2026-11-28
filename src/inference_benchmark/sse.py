"""Server-Sent Events parsing and OpenAI-compatible payload extraction."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from inference_benchmark.errors import RemoteStreamError, SSEError
from inference_benchmark.usage import Usage, extract_usage
from inference_benchmark.util import truncate_message


@dataclass(frozen=True)
class SSEEvent:
    data: str
    event: str | None = None
    event_id: str | None = None


class SSEParser:
    """Incremental SSE parser fed one line at a time.

    Comment lines, blank keep-alives, and unknown fields are ignored. A data
    field without a blank-line terminator is flushed at end of stream.
    """

    def __init__(self) -> None:
        self._data: list[str] = []
        self._event: str | None = None
        self._event_id: str | None = None

    def feed_line(self, line: str) -> list[SSEEvent]:
        line = line.rstrip("\r\n")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return []
        name, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if name == "data":
            self._data.append(value)
        elif name == "event":
            self._event = value
        elif name == "id":
            self._event_id = value
        # "retry" and unknown fields are intentionally ignored.
        return []

    def flush(self) -> list[SSEEvent]:
        if not self._data:
            return []
        return self._dispatch()

    def _dispatch(self) -> list[SSEEvent]:
        if not self._data:
            self._event = None
            self._event_id = None
            return []
        data = "\n".join(self._data)
        event = SSEEvent(data=data, event=self._event, event_id=self._event_id)
        self._data = []
        self._event = None
        self._event_id = None
        return [event]


def is_done_event(data: str) -> bool:
    return data.strip() == "[DONE]"


@dataclass(frozen=True)
class StreamChunk:
    content: str | None = None
    role: str | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    model: str | None = None
    usage: Usage | None = None


@dataclass(frozen=True)
class CompletionPayload:
    content: str | None
    finish_reason: str | None
    response_id: str | None
    model: str | None
    usage: Usage


def _error_message(payload: Mapping[str, Any]) -> str | None:
    error = payload.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str):
            return truncate_message(message)
    if isinstance(error, str):
        return truncate_message(error)
    return None


def parse_stream_data(data: str) -> StreamChunk | None:
    """Parse one OpenAI-compatible SSE JSON payload.

    ``None`` is returned for a valid keep-alive payload with no choices and no
    usage. Malformed JSON raises ``SSEError``; an error envelope raises
    ``RemoteStreamError``. Neither is silently converted into a successful
    completion.
    """

    try:
        payload = json.loads(data)
    except json.JSONDecodeError as exc:
        raise SSEError(f"malformed SSE JSON at line/column {exc.lineno}:{exc.colno}") from exc
    if not isinstance(payload, dict):
        raise SSEError("SSE data must be a JSON object")
    if "error" in payload and payload.get("error") is not None:
        raise RemoteStreamError(
            _error_message(payload) or "endpoint reported an error in the stream"
        )

    choices = payload.get("choices")
    content: str | None = None
    role: str | None = None
    finish_reason: str | None = None
    if choices is not None:
        if not isinstance(choices, list):
            raise SSEError("choices must be a list")
        if choices:
            choice = choices[0]
            if not isinstance(choice, Mapping):
                raise SSEError("choice must be an object")
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                raw_content = delta.get("content")
                if isinstance(raw_content, str) and raw_content:
                    content = raw_content
                raw_role = delta.get("role")
                if isinstance(raw_role, str):
                    role = raw_role
            elif isinstance(choice.get("text"), str) and choice.get("text"):
                # Legacy completions-style payload.
                content = choice.get("text")
            raw_finish = choice.get("finish_reason")
            if isinstance(raw_finish, str):
                finish_reason = raw_finish

    usage_value = payload.get("usage")
    usage = extract_usage(usage_value) if usage_value is not None else None
    if content is None and role is None and finish_reason is None and usage is None:
        return None

    response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
    model = payload.get("model") if isinstance(payload.get("model"), str) else None
    return StreamChunk(
        content=content,
        role=role,
        finish_reason=finish_reason,
        response_id=response_id,
        model=model,
        usage=usage,
    )


def parse_nonstream_payload(payload: Any) -> CompletionPayload:
    if not isinstance(payload, Mapping):
        raise SSEError("response body must be a JSON object")
    if "error" in payload and payload.get("error") is not None:
        raise RemoteStreamError(_error_message(payload) or "endpoint returned an error object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise SSEError("response has no choices")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise SSEError("response choice must be an object")
    message = choice.get("message")
    content: str | None = None
    if isinstance(message, Mapping) and isinstance(message.get("content"), str):
        content = message.get("content")
    elif isinstance(choice.get("text"), str):
        content = choice.get("text")
    raw_finish = choice.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) else None
    response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
    model = payload.get("model") if isinstance(payload.get("model"), str) else None
    return CompletionPayload(
        content=content,
        finish_reason=finish_reason,
        response_id=response_id,
        model=model,
        usage=extract_usage(payload.get("usage")),
    )
