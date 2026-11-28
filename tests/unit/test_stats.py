from __future__ import annotations

import pytest

from inference_benchmark.stats import (
    percent_change,
    percentile,
    safe_ratio,
    sample_status,
    sample_warning,
    summarize,
)


def test_percentile_type7() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert percentile(values, 0.5) == 5.5
    assert percentile(values, 0.9) == pytest.approx(9.1)
    assert percentile(values, 0.95) == pytest.approx(9.55)
    assert percentile(values, 0.99) == pytest.approx(9.91)
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 10.0


def test_percentile_single_and_empty() -> None:
    assert percentile([42.0], 0.95) == 42.0
    assert percentile([], 0.95) is None


def test_percentile_rejects_bad_fraction() -> None:
    with pytest.raises(ValueError):
        percentile([1.0], 1.1)


@pytest.mark.parametrize(
    "count,expected",
    [
        (0, "no_samples"),
        (1, "insufficient_samples"),
        (19, "insufficient_samples"),
        (20, "warning"),
        (99, "warning"),
        (100, "ok"),
        (1000, "ok"),
    ],
)
def test_sample_status(count: int, expected: str) -> None:
    assert sample_status(count) == expected


def test_sample_warning_text() -> None:
    assert "No samples" in (sample_warning(0) or "")
    assert "insufficient_samples" in (sample_warning(10) or "")
    assert "low-sample" in (sample_warning(50) or "")
    assert sample_warning(100) is None


def test_summarize_known_values() -> None:
    summary = summarize([1.0, 2.0, 3.0, 4.0], unit="ms")
    assert summary["count"] == 4
    assert summary["min"] == 1.0
    assert summary["max"] == 4.0
    assert summary["mean"] == 2.5
    assert summary["median"] == 2.5
    assert summary["p95"] == pytest.approx(3.85)
    assert summary["sample_status"] == "insufficient_samples"
    assert summary["unit"] == "ms"


def test_summarize_empty() -> None:
    summary = summarize([])
    assert summary["count"] == 0
    assert summary["median"] is None
    assert summary["sample_status"] == "no_samples"


def test_summarize_rejects_nonfinite() -> None:
    with pytest.raises(ValueError, match="finite"):
        summarize([1.0, float("nan")])


def test_safe_ratio_and_percent_change() -> None:
    assert safe_ratio(1, 4) == 0.25
    assert safe_ratio(1, 0) is None
    assert safe_ratio(None, 4) is None
    assert percent_change(100.0, 80.0) == pytest.approx(-0.2)
    assert percent_change(100.0, 120.0) == pytest.approx(0.2)
    assert percent_change(0.0, 1.0) is None
    assert percent_change(None, 1.0) is None
