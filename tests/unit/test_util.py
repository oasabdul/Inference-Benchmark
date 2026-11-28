from __future__ import annotations

from pathlib import Path

from inference_benchmark.ids import new_run_id, request_id, session_nonce
from inference_benchmark.util import (
    approximate_tokens,
    atomic_write_text,
    format_float,
    parse_iso,
    parse_truthy,
    redact_url,
    sanitize_command,
    sha256_json,
    truncate_message,
)


def test_request_id_deterministic_pattern() -> None:
    first = request_id(7, 3)
    assert first == request_id(7, 3)
    assert first.startswith("req_")
    assert len(first) == 36
    assert int(first[4:], 16) >= 0
    assert request_id(7, 4) != first


def test_run_id_pattern() -> None:
    value = new_run_id()
    assert value.startswith("bench_")
    assert len(value) == 38
    int(value[6:], 16)
    assert session_nonce() != session_nonce()


def test_redact_url_removes_userinfo_and_secret_query() -> None:
    redacted = redact_url(
        "https://user:pass@example.test:8443/v1?api_key=supersecret&api-version=2026&token=x"
    )
    assert "user" not in redacted
    assert "pass" not in redacted
    assert "supersecret" not in redacted
    assert "api-version=2026" in redacted
    assert redacted.startswith("https://example.test:8443/")


def test_redact_invalid_url() -> None:
    assert redact_url("http://[") == "<invalid-url>"
    assert redact_url("http://example.test:not-a-port") == "<invalid-url>"


def test_sanitize_command() -> None:
    command = [
        "inference-benchmark",
        "run",
        "--endpoint",
        "http://example.test/v1?api_key=secret",
        "--token",
        "abc",
        "src_key=value",
    ]
    cleaned = sanitize_command(command)
    assert "secret" not in " ".join(cleaned)
    assert "abc" not in cleaned
    assert "src_key=REDACTED" in cleaned


def test_truncate_message() -> None:
    assert truncate_message(None) is None
    assert truncate_message("short") == "short"
    assert len(truncate_message("x" * 1000) or "") == 400
    assert "\n" not in (truncate_message("a\nb") or "")


def test_atomic_write(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "file.txt"
    atomic_write_text(path, "hello\n")
    assert path.read_text() == "hello\n"


def test_format_float() -> None:
    assert format_float(1.234) == "1.23"
    assert format_float(None) == "unavailable"


def test_parse_truthy() -> None:
    for value in ("1", "true", "YES", "on"):
        assert parse_truthy(value)
    for value in (None, "", "0", "false", "no"):
        assert not parse_truthy(value)


def test_hash_and_iso() -> None:
    assert sha256_json({"a": 1}) == sha256_json({"a": 1})
    assert sha256_json({"a": 1}) != sha256_json({"a": 2})
    parsed = parse_iso("2026-01-01T00:00:00.000000Z")
    assert parsed.year == 2026
    assert parsed.utcoffset() is not None
    assert parse_iso("2026-01-01T00:00:00+00:00") == parsed


def test_approximate_tokens_is_explicit_approximation() -> None:
    assert approximate_tokens("") == 0
    assert approximate_tokens("abcd") == 1
    assert approximate_tokens("a" * 401) == 101


def test_truncate_control_characters() -> None:
    assert truncate_message("a\x00b") == "a b"
