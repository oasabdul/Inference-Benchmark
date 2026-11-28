"""Usage extraction.

Token counts are only reported when the endpoint supplies them under the
OpenAI-compatible ``usage`` object. The benchmark never estimates token usage
to fill a gap. If usage is absent, callers mark it unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reported: bool = False

    @property
    def has_completion(self) -> bool:
        return self.completion_tokens is not None

    @property
    def has_prompt(self) -> bool:
        return self.prompt_tokens is not None

    def merged_with(self, newer: Usage) -> Usage:
        """Merge a later usage object, keeping earlier values for missing fields."""

        return replace(
            self,
            prompt_tokens=(
                newer.prompt_tokens if newer.prompt_tokens is not None else self.prompt_tokens
            ),
            completion_tokens=(
                newer.completion_tokens
                if newer.completion_tokens is not None
                else self.completion_tokens
            ),
            total_tokens=newer.total_tokens
            if newer.total_tokens is not None
            else self.total_tokens,
            reported=self.reported or newer.reported,
        )


def _token_value(value: Any) -> int | None:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def extract_usage(value: Any) -> Usage:
    """Extract OpenAI-style usage without inventing missing fields."""

    if not isinstance(value, Mapping):
        return Usage()
    return Usage(
        prompt_tokens=_token_value(value.get("prompt_tokens")),
        completion_tokens=_token_value(value.get("completion_tokens")),
        total_tokens=_token_value(value.get("total_tokens")),
        reported=True,
    )


def usage_from_payload(payload: Mapping[str, Any]) -> Usage:
    return extract_usage(payload.get("usage"))
