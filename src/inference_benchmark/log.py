"""Structured logging for the CLI.

The CLI reserves stdout for machine-readable results and writes diagnostics to
stderr. Default format is JSON Lines, matching the collection convention; set
``PAI_LOG_FORMAT=text`` for a human-readable development mode. Prompts,
completions, API keys, and authorization headers are never logged.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sys
from typing import Any

from inference_benchmark import PROGRAM_NAME, __version__

LOGGER_NAME = "inference_benchmark"
_CONTEXT_KEYS = (
    "request_id",
    "tenant_id",
    "model",
    "event_id",
    "node_id",
    "error_type",
    "run_id",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": dt.datetime.now(dt.UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname.lower(),
            "service": PROGRAM_NAME,
            "version": __version__,
            "message": record.getMessage(),
        }
        for key in _CONTEXT_KEYS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "error"
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging() -> None:
    level_name = os.environ.get("PAI_LOG_LEVEL", "warning").upper()
    level = getattr(logging, level_name, logging.WARNING)
    log_format = os.environ.get("PAI_LOG_FORMAT", "json").lower()

    handler = logging.StreamHandler(sys.stderr)
    if log_format == "text":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    else:
        handler.setFormatter(JsonFormatter())

    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False


def get_logger(name: str | None = None) -> logging.Logger:
    suffix = f".{name}" if name else ""
    return logging.getLogger(f"{LOGGER_NAME}{suffix}")
