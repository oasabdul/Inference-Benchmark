from __future__ import annotations

import pytest

from inference_benchmark.usage import Usage, extract_usage, usage_from_payload


def test_extract_complete_usage() -> None:
    usage = extract_usage({"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46})
    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 34
    assert usage.total_tokens == 46
    assert usage.reported is True
    assert usage.has_completion
    assert usage.has_prompt


def test_extract_missing_usage_does_not_fabricate() -> None:
    usage = extract_usage(None)
    assert usage == Usage()
    assert not usage.reported
    assert usage.completion_tokens is None


def test_extract_partial_usage_does_not_compute_total() -> None:
    usage = extract_usage({"prompt_tokens": 12, "completion_tokens": 34})
    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 34
    assert usage.total_tokens is None


@pytest.mark.parametrize(
    "value",
    [True, -1, 1.5, "12", None],
)
def test_invalid_token_values_become_unavailable(value: object) -> None:
    usage = extract_usage({"completion_tokens": value, "prompt_tokens": value})
    assert usage.completion_tokens is None
    assert usage.prompt_tokens is None


def test_zero_tokens_are_valid() -> None:
    usage = extract_usage({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


def test_merge_prefers_later_non_none() -> None:
    first = Usage(prompt_tokens=10, completion_tokens=None, total_tokens=None, reported=True)
    second = Usage(prompt_tokens=None, completion_tokens=20, total_tokens=30, reported=True)
    merged = first.merged_with(second)
    assert merged.prompt_tokens == 10
    assert merged.completion_tokens == 20
    assert merged.total_tokens == 30
    assert merged.reported is True


def test_usage_from_payload() -> None:
    assert usage_from_payload({"usage": {"completion_tokens": 5}}).completion_tokens == 5
    assert usage_from_payload({}).completion_tokens is None
