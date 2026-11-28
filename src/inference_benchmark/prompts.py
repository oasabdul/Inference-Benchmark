"""Deterministic prompt construction.

Token-mode prompts approximate a target length using synthetic filler text.
That approximation is only used to build input; it is never reported as a
measured token count. Exact text and pool modes reproduce prompts byte for
byte.
"""

from __future__ import annotations

import hashlib
import random

from inference_benchmark.config import InputConfig
from inference_benchmark.util import approximate_tokens

_FILLER = (
    "The private inference benchmark uses deterministic synthetic text to exercise "
    "prefill and decode without exposing user data. "
)


def _text_for_tokens(tokens: int) -> str:
    target_chars = max(4, tokens * 4)
    repeated = (_FILLER * (target_chars // len(_FILLER) + 2))[:target_chars]
    return repeated


class PromptSpec:
    __slots__ = ("text", "mode", "requested_input_tokens", "prompt_chars", "prompt_sha256")

    def __init__(self, text: str, mode: str, requested_input_tokens: int | None) -> None:
        self.text = text
        self.mode = mode
        self.requested_input_tokens = requested_input_tokens
        self.prompt_chars = len(text)
        self.prompt_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    def __repr__(self) -> str:  # never show prompt text by accident
        return (
            f"PromptSpec(mode={self.mode!r}, chars={self.prompt_chars}, "
            f"sha256={self.prompt_sha256[:12]}...)"
        )


def build_prompt(input_config: InputConfig, *, seed: int, index: int) -> PromptSpec:
    """Build one prompt deterministically from the profile and request index."""

    if input_config.mode == "tokens":
        assert input_config.tokens is not None
        text = _text_for_tokens(input_config.tokens)
        return PromptSpec(
            text=text,
            mode="tokens",
            requested_input_tokens=input_config.tokens,
        )
    if input_config.mode == "text":
        assert input_config.text is not None
        return PromptSpec(text=input_config.text, mode="text", requested_input_tokens=None)
    assert input_config.texts
    text = input_config.texts[index % len(input_config.texts)]
    return PromptSpec(text=text, mode="pool", requested_input_tokens=None)


def approximate_prompt_tokens(text: str) -> int:
    return approximate_tokens(text)


def deterministic_rng(seed: int) -> random.Random:
    """Reserved for profiles that need seeded variation; currently round-robin."""

    return random.Random(seed)
