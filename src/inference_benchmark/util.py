"""Small cross-cutting helpers."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SECRET_QUERY_KEYS = re.compile(
    r"(?:api[_-]?key|[_-]key|token|secret|password|auth|signature|sig|credential)",
    re.IGNORECASE,
)


def _secret_key(name: str) -> bool:
    lowered = name.strip().lower()
    return bool(
        _SECRET_QUERY_KEYS.search(lowered)
        or lowered in {"key", "apikey"}
        or lowered.endswith("key")
    )


def utc_now() -> dt.datetime:
    """Return the current time as a timezone-aware UTC datetime."""

    return dt.datetime.now(dt.UTC)


def iso_now() -> str:
    """RFC 3339 UTC timestamp with a trailing ``Z``."""

    return isoformat(utc_now())


def isoformat(value: dt.datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.UTC)
    return value.astimezone(dt.UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_iso(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


def canonical_json(value: Any) -> str:
    """Deterministic JSON used for hashes and config fingerprints."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def redact_url(url: str) -> str:
    """Remove URL userinfo and redact credential-looking query parameters.

    The benchmark never requires credentials in a URL; this function exists so a
    misconfigured endpoint is not persisted with a secret in reports or logs.
    """

    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    try:
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<invalid-url>"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if port is not None:
        netloc = f"{netloc}:{port}"
    query = [
        (key, "REDACTED" if _secret_key(key) else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, netloc, parts.path, urlencode(query), ""))


def sanitize_command(argv: list[str]) -> list[str]:
    """Keep the recorded command useful without persisting obvious secrets."""

    cleaned: list[str] = []
    redact_next = False
    for arg in argv:
        if redact_next:
            cleaned.append("REDACTED")
            redact_next = False
            continue
        if arg.lower() in {"--api-key", "--token", "--password", "--secret"}:
            cleaned.append(arg)
            redact_next = True
            continue
        if "://" in arg:
            cleaned.append(redact_url(arg))
        elif "=" in arg and _secret_key(arg.partition("=")[0]):
            key, _, _ = arg.partition("=")
            cleaned.append(f"{key}=REDACTED")
        else:
            cleaned.append(arg)
    return cleaned


def truncate_message(value: str | None, limit: int = 400) -> str | None:
    if value is None:
        return None
    single_line = " ".join(value.replace("\x00", " ").split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 3] + "..."


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with open(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def format_float(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.{digits}f}"


def parse_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def approximate_tokens(text: str) -> int:
    """Char-based approximation, used only for synthetic prompt construction.

    This is deliberately *not* used as a measured token count. Token counts in
    results come from the server's ``usage`` object or are marked unavailable.
    """

    return max(0, (len(text) + 3) // 4)
