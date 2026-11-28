from __future__ import annotations

import json
from typing import Any

import pytest

from inference_benchmark.errors import ConfigError
from inference_benchmark.quality import QualityGate, evaluate_quality_gate
from inference_benchmark.stats import safe_ratio


def summary(
    success: int,
    failure: int = 0,
    cancelled: int = 0,
    warmup_excluded: int = 0,
) -> dict[str, Any]:
    total = success + failure + cancelled
    return {
        "counts": {
            "total": total,
            "success": success,
            "failure": failure,
            "cancelled": cancelled,
            "warmup_excluded": warmup_excluded,
        },
        "rates": {
            "success": safe_ratio(success, total),
            "failure": safe_ratio(failure, total),
            "cancelled": safe_ratio(cancelled, total),
        },
    }


def test_disabled_gate_has_no_checks() -> None:
    gate = QualityGate()
    assert gate.enabled is False
    outcome = evaluate_quality_gate(summary(1), gate)
    assert outcome.checks == []
    assert outcome.passed is True
    assert outcome.breached is False


def test_success_rate_pass_at_and_above_threshold() -> None:
    gate = QualityGate(min_success_rate=0.5)
    outcome = evaluate_quality_gate(summary(success=4, failure=4), gate)
    assert outcome.passed is True
    assert outcome.breached is False
    assert outcome.checks[0].status == "passed"
    assert outcome.checks[0].measured == 0.5


def test_success_rate_breach_below_threshold() -> None:
    gate = QualityGate(min_success_rate=0.75)
    outcome = evaluate_quality_gate(summary(success=1, failure=3), gate)
    assert outcome.passed is False
    assert outcome.breached is True
    assert outcome.checks[0].status == "breached"
    assert "below the minimum" in outcome.breaches[0]


def test_error_rate_pass_at_and_below_threshold() -> None:
    gate = QualityGate(max_error_rate=0.5)
    outcome = evaluate_quality_gate(summary(success=4, failure=4), gate)
    assert outcome.passed is True
    assert outcome.checks[0].status == "passed"
    assert outcome.checks[0].measured == 0.5


def test_error_rate_breach_above_threshold() -> None:
    gate = QualityGate(max_error_rate=0.25)
    outcome = evaluate_quality_gate(summary(success=1, failure=3), gate)
    assert outcome.passed is False
    assert outcome.breached is True
    assert outcome.checks[0].status == "breached"
    assert "exceeds the maximum" in outcome.breaches[0]


def test_boundary_values_are_strict_comparisons() -> None:
    success_boundary = QualityGate(min_success_rate=0.5)
    just_above = QualityGate(min_success_rate=0.5000001)
    assert evaluate_quality_gate(summary(success=1, failure=1), success_boundary).passed
    assert not evaluate_quality_gate(summary(success=1, failure=1), just_above).passed

    error_boundary = QualityGate(max_error_rate=0.25)
    just_below = QualityGate(max_error_rate=0.2499999)
    assert evaluate_quality_gate(summary(success=3, failure=1), error_boundary).passed
    assert not evaluate_quality_gate(summary(success=3, failure=1), just_below).passed


def test_cancelled_requests_are_not_errors() -> None:
    gate = QualityGate(max_error_rate=0.0)
    outcome = evaluate_quality_gate(summary(success=2, failure=0, cancelled=2), gate)
    assert outcome.passed is True
    assert outcome.checks[0].measured == 0.0


def test_unavailable_rate_cannot_pass_gate() -> None:
    gate = QualityGate(min_success_rate=0.0, max_error_rate=1.0)
    outcome = evaluate_quality_gate(summary(success=0), gate)
    assert outcome.passed is False
    assert outcome.breached is False
    assert [check.status for check in outcome.checks] == ["unavailable", "unavailable"]
    assert len(outcome.breaches) == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_success_rate", -0.01),
        ("min_success_rate", 1.01),
        ("max_error_rate", -1.0),
        ("max_error_rate", 1.5),
    ],
)
def test_invalid_thresholds_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ConfigError, match="between 0.0 and 1.0"):
        QualityGate(**{field: value})


def test_threshold_endpoints_are_valid() -> None:
    gate = QualityGate(min_success_rate=0.0, max_error_rate=1.0)
    assert gate.enabled is True


def test_gate_result_is_json_serializable() -> None:
    gate = QualityGate(min_success_rate=0.5, max_error_rate=0.25)
    payload = evaluate_quality_gate(summary(success=1, failure=1), gate).to_dict()
    json.dumps(payload)
    assert payload["passed"] is False
    assert [check["metric"] for check in payload["checks"]] == ["success_rate", "error_rate"]
    assert [check["status"] for check in payload["checks"]] == ["passed", "breached"]
