"""Deterministic offline mock of an OpenAI-compatible chat endpoint.

This is a test double, not an inference server. It exists so the benchmark,
tests, and demo can run without a GPU or external service. Latency and token
counts are synthetic and controlled by the caller; reports record the mock
engine name so they cannot be mistaken for a real model measurement.

The server supports both streaming and non-streaming chat completions and
responds to ``/health``, ``/ready``, ``/v1/models``, and ``/metrics``. It is
implemented with the Python standard library and can run in-process in tests.
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import signal
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import BaseServer
from typing import Any, cast

DEFAULT_MODEL = "mock-llm"
_WORDS = [
    "benchmark",
    "token",
    "stream",
    "latency",
    "throughput",
    "synthetic",
    "deterministic",
    "mock",
    "response",
    "measurement",
    "interval",
    "throughput",
    "latency",
]


@dataclass
class MockServerConfig:
    ttft_ms: float = 10.0
    itl_ms: float = 2.0
    default_output_tokens: int = 32
    max_output_tokens: int = 512
    slow_factor: float = 10.0
    model_name: str = DEFAULT_MODEL
    verbose: bool = False


def _request_id() -> str:
    return f"req_{secrets.token_hex(16)}"


def _error_body(error_type: str, code: str, message: str) -> dict[str, Any]:
    return {
        "error": {
            "type": error_type,
            "code": code,
            "message": message,
            "request_id": _request_id(),
        }
    }


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MockOpenAI/0.1.0"
    sys_version = ""

    @property
    def config(self) -> MockServerConfig:
        return cast("_MockHTTPServer", self.server).config

    def log_message(self, format: str, *args: Any) -> None:
        if self.config.verbose:
            super().log_message(format, *args)

    def _json_response(
        self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _error(self, status: int, code: str, message: str) -> None:
        error_type = "invalid_request_error" if status < 500 else "server_error"
        self._json_response(status, _error_body(error_type, code, message))

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            self._json_response(
                200,
                {"status": "ok", "service": "mock-openai-server", "version": "0.1.0"},
            )
        elif path == "/ready":
            self._json_response(200, {"status": "ok", "service": "mock-openai-server"})
        elif path == "/v1/models":
            self._json_response(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.config.model_name,
                            "object": "model",
                            "created": 0,
                            "owned_by": "inference-benchmark",
                        }
                    ],
                },
            )
        elif path == "/metrics":
            body = (
                b"# HELP inference_engine_info Mock inference engine metadata\n"
                b"# TYPE inference_engine_info gauge\n"
                b'inference_engine_info{engine="mock-openai",version="0.1.0"} 1\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        elif path == "/":
            self._json_response(
                200,
                {
                    "service": "mock-openai-server",
                    "note": "Synthetic test endpoint; not an inference server.",
                },
            )
        else:
            self._error(404, "not_found", "endpoint not found")

    def _read_json(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "invalid_content_length", "Content-Length must be an integer")
            return None
        if length <= 0:
            self._error(400, "empty_body", "request body is required")
            return None
        if length > 1024 * 1024:
            self._error(413, "request_too_large", "request body exceeds 1 MiB")
            return None
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._error(400, "invalid_json", "request body must be valid JSON")
            return None
        if not isinstance(payload, dict):
            self._error(400, "invalid_json", "request body must be a JSON object")
            return None
        return payload

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0].rstrip("/")
        if not (path.endswith("/v1/chat/completions") or path.endswith("/chat/completions")):
            self._error(404, "not_found", "only /v1/chat/completions is supported")
            return
        payload = self._read_json()
        if payload is None:
            return
        model = payload.get("model")
        if not isinstance(model, str) or not model:
            self._error(400, "model_required", "model is required")
            return
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "messages_required", "messages must be a non-empty list")
            return
        prompt_text = "\n".join(
            _message_text(message.get("content"))
            for message in messages
            if isinstance(message, dict)
        )
        directives = prompt_text
        if "__HTTP_500__" in directives:
            self._error(500, "mock_internal_error", "deliberate mock upstream failure")
            return

        max_tokens_value = payload.get("max_tokens", payload.get("max_completion_tokens"))
        if max_tokens_value is None:
            output_tokens = self.config.default_output_tokens
        elif isinstance(max_tokens_value, bool) or not isinstance(max_tokens_value, int):
            self._error(400, "invalid_max_tokens", "max_tokens must be a positive integer")
            return
        elif max_tokens_value <= 0:
            self._error(400, "invalid_max_tokens", "max_tokens must be greater than zero")
            return
        else:
            output_tokens = min(max_tokens_value, self.config.max_output_tokens)

        stream = bool(payload.get("stream", False))
        # OpenAI-compatible streaming omits usage unless explicitly requested;
        # non-streaming responses include it by default.
        include_usage = not stream
        stream_options = payload.get("stream_options")
        if (
            stream
            and isinstance(stream_options, dict)
            and stream_options.get("include_usage") is True
        ):
            include_usage = True
        if "__NO_USAGE__" in directives:
            include_usage = False
        slow = "__SLOW__" in directives
        factor = self.config.slow_factor if slow else 1.0
        prompt_tokens = max(0, math.ceil(len(prompt_text) / 4))
        usage = _usage(prompt_tokens, output_tokens)
        created = int(time.time())
        response_id = f"chatcmpl-mock-{secrets.token_hex(8)}"
        completion = " ".join(_WORDS[index % len(_WORDS)] for index in range(output_tokens))
        if stream:
            self._stream_response(
                response_id=response_id,
                created=created,
                model=model,
                output_tokens=output_tokens,
                usage=usage,
                include_usage=include_usage,
                ttft_seconds=self.config.ttft_ms * factor / 1000.0,
                itl_seconds=self.config.itl_ms * factor / 1000.0,
                malformed="__MALFORMED_SSE__" in directives,
                drop_stream="__STREAM_DROP__" in directives,
            )
        else:
            time.sleep(
                self.config.ttft_ms * factor / 1000.0
                + self.config.itl_ms * factor / 1000.0 * max(0, output_tokens - 1)
            )
            body: dict[str, Any] = {
                "id": response_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": completion},
                        "finish_reason": "length",
                    }
                ],
            }
            if include_usage:
                body["usage"] = usage
            self._json_response(200, body)

    def _write_chunk(self, text: str) -> None:
        data = text.encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _stream_response(
        self,
        *,
        response_id: str,
        created: int,
        model: str,
        output_tokens: int,
        usage: dict[str, int],
        include_usage: bool,
        ttft_seconds: float,
        itl_seconds: float,
        malformed: bool,
        drop_stream: bool,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def event(payload: dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
            return {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                    }
                ],
            }

        try:
            time.sleep(ttft_seconds)
            if output_tokens > 0:
                first_word = _WORDS[0]
                self._write_chunk(event(chunk({"role": "assistant", "content": first_word + " "})))
            for index in range(1, output_tokens):
                time.sleep(itl_seconds)
                word = _WORDS[index % len(_WORDS)]
                self._write_chunk(event(chunk({"content": word + " "})))
                if drop_stream and index >= max(1, output_tokens // 2):
                    self.close_connection = True
                    return
                if malformed and index == 1:
                    self._write_chunk("data: {this is not valid json}\n\n")
                    self.close_connection = True
                    return
            time.sleep(itl_seconds)
            self._write_chunk(event(chunk({}, finish_reason="length")))
            if include_usage:
                self._write_chunk(
                    "data: "
                    + json.dumps(
                        {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": usage,
                        },
                        separators=(",", ":"),
                    )
                    + "\n\n"
                )
            self._write_chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class _MockHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config: MockServerConfig,
    ) -> None:
        self.config = config
        super().__init__(server_address, _MockHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class MockOpenAIServer:
    """Start and stop the mock server from any thread."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        config: MockServerConfig | None = None,
    ) -> None:
        self.config = config or MockServerConfig()
        self.host = host
        self._server = _MockHTTPServer((host, port), self.config)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        display_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        return f"http://{display_host}:{self.port}"

    def start(self) -> MockOpenAIServer:
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="mock-openai-server",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> MockOpenAIServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    @property
    def server(self) -> BaseServer:
        return self._server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline mock OpenAI-compatible endpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--ttft-ms", type=float, default=10.0)
    parser.add_argument("--itl-ms", type=float, default=2.0)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--slow-factor", type=float, default=10.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    config = MockServerConfig(
        ttft_ms=args.ttft_ms,
        itl_ms=args.itl_ms,
        default_output_tokens=args.output_tokens,
        max_output_tokens=args.max_output_tokens,
        slow_factor=args.slow_factor,
        model_name=args.model,
        verbose=args.verbose,
    )
    server = MockOpenAIServer(host=args.host, port=args.port, config=config)
    stopping = threading.Event()

    def handle_signal(_signum: int, _frame: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        threading.Thread(target=server.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    print(
        f"mock-openai-server listening on {server.base_url} "
        f"(engine=mock-openai, model={config.model_name}); "
        "synthetic values, not a real model",
        flush=True,
    )
    server.start()
    try:
        while not stopping.is_set():
            time.sleep(0.2)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
