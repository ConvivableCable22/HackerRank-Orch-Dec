"""Deterministic primary and secondary metric calculations."""

from __future__ import annotations

from typing import Literal

from schemas import MetricStatus, PrimaryMetricResult, SecondaryMetricResult


def evaluate_secondary_limit(
    value_pct: float | None,
    operator: Literal["<=", ">="],
    limit_pct: float,
    status: MetricStatus,
) -> bool | None:
    """Evaluate whether a confirmed secondary metric satisfies the limit."""
    if status != "confirmed" or value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct
    if operator == ">=":
        return value_pct >= limit_pct
    raise ValueError(f"Unsupported secondary operator: {operator}")


def calculate_primary_metric(
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
    spend_usd: float,
    confirmed_outcomes: int | None,
    outcome_status: MetricStatus,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    pending_note: str | None = None,
) -> PrimaryMetricResult:
    """Compute primary metric from verified spend and outcome counts."""
    unit: Literal["USD", "count"] = "count" if objective == "max_confirmed_outcomes" else "USD"

    if outcome_status != "confirmed" or confirmed_outcomes is None:
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit=unit,
            status=outcome_status,
            note=pending_note or f"Outcomes {outcome_status} at cutoff.",
        )

    if objective == "cost_per_outcome":
        if confirmed_outcomes <= 0:
            return PrimaryMetricResult(
                name=objective,
                value=None,
                unit="USD",
                status="unavailable",
                note="Zero confirmed outcomes; cost per outcome is undefined.",
            )
        return PrimaryMetricResult(
            name=objective,
            value=round(spend_usd / confirmed_outcomes, 2),
            unit="USD",
            status="confirmed",
        )

    if objective == "max_confirmed_outcomes":
        return PrimaryMetricResult(
            name=objective,
            value=int(confirmed_outcomes),
            unit="count",
            status="confirmed",
        )

    if objective == "net_value":
        if outcome_value_usd is None:
            return PrimaryMetricResult(
                name=objective,
                value=None,
                unit="USD",
                status="unavailable",
                note="outcome_value_usd missing in structured request; check question text for per-ad unit values.",
            )
        incentive = incentive_cost_usd or 0.0
        net_val = confirmed_outcomes * (outcome_value_usd - incentive) - spend_usd
        return PrimaryMetricResult(
            name=objective,
            value=round(net_val, 2),
            unit="USD",
            status="confirmed",
        )

    raise ValueError(f"Unsupported objective: {objective}")


def calculate_secondary_metric(
    metric_name: str,
    numerator: int | None,
    denominator: int | None,
    report_status: MetricStatus,
    operator: Literal["<=", ">="],
    limit_pct: float,
    pending_note: str | None = None,
) -> SecondaryMetricResult:
    """Compute secondary metric percentage and limit compliance."""
    if report_status != "confirmed" or numerator is None or denominator is None:
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status=report_status,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=numerator,
            denominator=denominator,
            note=pending_note or f"Secondary metric {report_status} at cutoff.",
        )

    if denominator <= 0:
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status="unavailable",
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=numerator,
            denominator=denominator,
            note="Denominator is zero.",
        )

    rate_pct = round((numerator / denominator) * 100.0, 2)
    meets = evaluate_secondary_limit(rate_pct, operator, limit_pct, "confirmed")
    return SecondaryMetricResult(
        name=metric_name,
        value=rate_pct,
        unit="percent",
        status="confirmed",
        operator=operator,
        limit=limit_pct,
        meets_limit=meets,
        numerator=numerator,
        denominator=denominator,
    )
