"""Post-run quality gates for measured success and error rates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from inference_benchmark.errors import ConfigError

RATE_OPTIONS = {
    "min_success_rate": "minimum success rate",
    "max_error_rate": "maximum error rate",
}


def _validate_rate(name: str, value: float | None) -> None:
    if value is None:
        return
    if not 0.0 <= value <= 1.0:
        raise ConfigError(f"{name} must be between 0.0 and 1.0 (got {value!r})")


@dataclass(frozen=True)
class QualityGate:
    """Thresholds applied to the summary rates of one completed run.

    ``min_success_rate`` is the lowest acceptable ``rates.success`` value;
    ``max_error_rate`` is the highest acceptable ``rates.failure`` value. Both
    use the run summary semantics: measured attempts only, with warm-up
    excluded and cancellations counted separately from errors.
    """

    min_success_rate: float | None = None
    max_error_rate: float | None = None

    def __post_init__(self) -> None:
        _validate_rate(RATE_OPTIONS["min_success_rate"], self.min_success_rate)
        _validate_rate(RATE_OPTIONS["max_error_rate"], self.max_error_rate)

    @property
    def enabled(self) -> bool:
        return self.min_success_rate is not None or self.max_error_rate is not None


@dataclass(frozen=True)
class GateCheck:
    """One threshold comparison against a measured summary rate."""

    metric: str
    measured: float | None
    threshold: float
    comparison: str
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "measured": self.measured,
            "threshold": self.threshold,
            "comparison": self.comparison,
            "status": self.status,
            "message": self.message,
        }


@dataclass
class QualityGateResult:
    """The outcome of every configured gate check."""

    checks: list[GateCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.status == "passed" for check in self.checks)

    @property
    def breached(self) -> bool:
        return any(check.status == "breached" for check in self.checks)

    @property
    def breaches(self) -> list[str]:
        return [check.message for check in self.checks if check.status != "passed"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }


def _minimum_check(measured: float | None, threshold: float) -> GateCheck:
    if measured is None:
        return GateCheck(
            metric="success_rate",
            measured=None,
            threshold=threshold,
            comparison="minimum",
            status="unavailable",
            message=(
                "success rate is unavailable because no measured requests were recorded; "
                f"the minimum is {threshold * 100:.2f}%"
            ),
        )
    if measured >= threshold:
        status = "passed"
        message = (
            f"success rate {measured * 100:.2f}% meets the minimum {threshold * 100:.2f}%"
        )
    else:
        status = "breached"
        message = (
            f"success rate {measured * 100:.2f}% is below the minimum {threshold * 100:.2f}%"
        )
    return GateCheck(
        metric="success_rate",
        measured=measured,
        threshold=threshold,
        comparison="minimum",
        status=status,
        message=message,
    )


def _maximum_check(measured: float | None, threshold: float) -> GateCheck:
    if measured is None:
        return GateCheck(
            metric="error_rate",
            measured=None,
            threshold=threshold,
            comparison="maximum",
            status="unavailable",
            message=(
                "error rate is unavailable because no measured requests were recorded; "
                f"the maximum is {threshold * 100:.2f}%"
            ),
        )
    if measured <= threshold:
        status = "passed"
        message = f"error rate {measured * 100:.2f}% is within the maximum {threshold * 100:.2f}%"
    else:
        status = "breached"
        message = f"error rate {measured * 100:.2f}% exceeds the maximum {threshold * 100:.2f}%"
    return GateCheck(
        metric="error_rate",
        measured=measured,
        threshold=threshold,
        comparison="maximum",
        status=status,
        message=message,
    )


def evaluate_quality_gate(
    summary: dict[str, Any], gate: QualityGate
) -> QualityGateResult:
    """Compare the summary's measured rates with the configured thresholds."""

    rates = summary.get("rates") or {}
    checks: list[GateCheck] = []
    if gate.min_success_rate is not None:
        checks.append(_minimum_check(rates.get("success"), gate.min_success_rate))
    if gate.max_error_rate is not None:
        checks.append(_maximum_check(rates.get("failure"), gate.max_error_rate))
    return QualityGateResult(checks=checks)
