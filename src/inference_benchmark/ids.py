"""Identifier helpers that follow the shared PAI contracts."""

from __future__ import annotations

import hashlib
import secrets


def new_run_id() -> str:
    """Return ``bench_<32 lowercase hex>``."""

    return f"bench_{secrets.token_hex(16)}"


def request_id(seed: int, index: int) -> str:
    """Deterministic ``req_<32 lowercase hex>`` for reproducible request naming."""

    digest = hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()
    return f"req_{digest[:32]}"


def session_nonce() -> str:
    return secrets.token_hex(8)
