"""Descriptive statistics with explicit sample-size handling."""

from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear-interpolated percentile (the common type-7 definition).

    The method is documented in ``docs/metrics-definitions.md``. Percentiles
    are descriptive and are not presented as statistically significant.
    """

    if not values:
        return None
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower]) * (1.0 - weight) + float(ordered[upper]) * weight


def sample_status(count: int) -> str:
    if count == 0:
        return "no_samples"
    if count < 20:
        return "insufficient_samples"
    if count < 100:
        return "warning"
    return "ok"


def sample_warning(count: int) -> str | None:
    if count == 0:
        return "No samples are available."
    if count < 20:
        return (
            f"Only {count} samples: percentiles are marked insufficient_samples and must not "
            "be read as stable distribution estimates."
        )
    if count < 100:
        return (
            f"Only {count} samples: percentiles are shown with a low-sample warning. "
            "Do not claim statistical significance."
        )
    return None


def summarize(values: Iterable[float], *, unit: str | None = None) -> dict[str, object]:
    data = [float(value) for value in values]
    for value in data:
        if not math.isfinite(value):
            raise ValueError("statistics input must contain only finite values")
    count = len(data)
    if not data:
        result: dict[str, object] = {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "sample_status": "no_samples",
            "warning": sample_warning(0),
        }
        if unit is not None:
            result["unit"] = unit
        return result
    result = {
        "count": count,
        "min": min(data),
        "max": max(data),
        "mean": sum(data) / count,
        "median": percentile(data, 0.5),
        "p90": percentile(data, 0.9),
        "p95": percentile(data, 0.95),
        "p99": percentile(data, 0.99),
        "sample_status": sample_status(count),
        "warning": sample_warning(count),
    }
    if unit is not None:
        result["unit"] = unit
    return result


def safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def percent_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return (candidate - baseline) / baseline
