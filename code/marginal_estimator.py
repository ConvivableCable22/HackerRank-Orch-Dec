"""Deterministic marginal performance and diminishing-returns estimation engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from schemas import AdScopePerformance


@dataclass
class SpendBandSegment:
    """A single piecewise-linear segment of a response curve."""

    max_spend_usd: float
    marginal_outcomes_per_usd: float
    source: str  # "observed_band", "single_point", or "diminishing_tail"


@dataclass
class MarginalResponseCurve:
    """Piecewise-linear concave response curve for an (ad_id, scope_id) placement."""

    ad_id: str
    scope_id: str
    observed_spend_usd: float
    observed_outcomes: int
    base_rate_per_usd: float
    confidence_weight: float
    segments: list[SpendBandSegment] = field(default_factory=list)
    has_diminishing_returns: bool = False
    note: str = ""

    def predict_outcomes(self, spend_usd: float) -> float:
        """Predict incremental outcomes for a given allocation spend_usd."""
        if spend_usd <= 0 or not self.segments:
            return 0.0
        rem = spend_usd
        total_out = 0.0
        for seg in self.segments:
            take = min(rem, seg.max_spend_usd)
            if take <= 0:
                continue
            total_out += take * seg.marginal_outcomes_per_usd
            rem -= take
            if rem <= 1e-9:
                break
        return total_out


def _compute_confidence_weight(outcomes: int, impressions: int, clicks: int) -> float:
    """Conservative confidence score in (0, 1] based on observed sample size."""
    if outcomes <= 0:
        return 0.0
    # Saturates smoothly toward 1.0 as outcomes reach ~25 and clicks reach ~100
    out_factor = outcomes / (outcomes + 5.0)
    click_factor = clicks / (clicks + 25.0) if clicks > 0 else 0.5
    return round(min(1.0, 0.7 * out_factor + 0.3 * click_factor), 4)


def estimate_marginal_curve(
    perf: AdScopePerformance,
    effective_cap_usd: float,
    spend_bands: list[tuple[float, float]] | None = None,
    bands_are_cumulative: bool = False,
) -> MarginalResponseCurve:
    """Build a conservative piecewise-linear marginal response curve.

    Args:
        perf: Aggregated AdScopePerformance for (ad_id, scope_id).
        effective_cap_usd: Maximum feasible spend for this placement.
        spend_bands: Optional list of (spend_usd, outcomes) observations.
            If `bands_are_cumulative=True`, observations are sorted by cumulative
            spend and differenced to obtain incremental (ds, dy) bands.
            Enforces a concave non-increasing marginal rate envelope via full PAVA.
    """
    spend = float(perf.total_spend_usd)
    outcomes = int(perf.confirmed_outcomes or 0)

    if spend <= 0 or outcomes <= 0 or effective_cap_usd <= 0:
        return MarginalResponseCurve(
            ad_id=perf.ad_id,
            scope_id=perf.scope_id,
            observed_spend_usd=spend,
            observed_outcomes=outcomes,
            base_rate_per_usd=0.0,
            confidence_weight=0.0,
            segments=[],
            has_diminishing_returns=False,
            note="Zero observed spend, outcomes, or effective cap.",
        )

    base_rate = outcomes / spend
    conf = _compute_confidence_weight(outcomes, perf.total_impressions, perf.total_clicks)

    # Case 1: Multi-band observations provided (e.g. spend-band analysis)
    if spend_bands and len(spend_bands) >= 2:
        inc_bands: list[tuple[float, float]] = []
        if bands_are_cumulative:
            ordered = sorted(spend_bands, key=lambda x: x[0])
            prev_s, prev_y = 0.0, 0.0
            for cum_s, cum_y in ordered:
                ds = float(cum_s) - prev_s
                dy = max(0.0, float(cum_y) - prev_y)
                if ds > 1e-9:
                    inc_bands.append((ds, dy))
                    prev_s = float(cum_s)
                    prev_y = max(prev_y, float(cum_y))
        else:
            inc_bands = [(float(ds), max(0.0, float(dy))) for ds, dy in spend_bands if ds > 1e-9]

        raw_rates: list[tuple[float, float]] = [
            (ds, dy / ds) for ds, dy in inc_bands if ds > 0
        ]

        # Enforce non-increasing marginal rates (concave envelope) via full PAVA
        smoothed_rates: list[tuple[float, float]] = []
        for ds, rate in raw_rates:
            cur_ds, cur_rate = ds, rate
            while smoothed_rates and cur_rate > smoothed_rates[-1][1]:
                prev_ds, prev_rate = smoothed_rates.pop()
                pooled_ds = prev_ds + cur_ds
                cur_rate = (prev_ds * prev_rate + cur_ds * cur_rate) / pooled_ds
                cur_ds = pooled_ds
            smoothed_rates.append((cur_ds, cur_rate))

        segments: list[SpendBandSegment] = []
        rem_cap = effective_cap_usd
        for ds, rate in smoothed_rates:
            if rem_cap <= 0:
                break
            take = min(ds, rem_cap)
            segments.append(
                SpendBandSegment(
                    max_spend_usd=round(take, 4),
                    marginal_outcomes_per_usd=rate,
                    source="observed_band",
                )
            )
            rem_cap = round(rem_cap - take, 4)

        if rem_cap > 0 and segments:
            # Conservative diminishing tail beyond observed bands
            tail_rate = segments[-1].marginal_outcomes_per_usd * 0.75
            segments.append(
                SpendBandSegment(
                    max_spend_usd=round(rem_cap, 4),
                    marginal_outcomes_per_usd=tail_rate,
                    source="diminishing_tail",
                )
            )

        has_dim = any(
            segments[i].marginal_outcomes_per_usd < segments[i - 1].marginal_outcomes_per_usd - 1e-9
            for i in range(1, len(segments))
        )
        return MarginalResponseCurve(
            ad_id=perf.ad_id,
            scope_id=perf.scope_id,
            observed_spend_usd=spend,
            observed_outcomes=outcomes,
            base_rate_per_usd=base_rate,
            confidence_weight=conf,
            segments=segments,
            has_diminishing_returns=has_dim,
            note=f"Piecewise concave curve from {len(raw_rates)} spend-band observations.",
        )

    # Case 2: Single historical observation -> constant observed rate up to effective_cap
    # (Do not fabricate an arbitrary kink without multi-band empirical evidence;
    # confidence_weight is preserved for conservative tie-breaking.)
    segments = [
        SpendBandSegment(
            max_spend_usd=round(effective_cap_usd, 4),
            marginal_outcomes_per_usd=base_rate,
            source="single_point",
        )
    ]
    return MarginalResponseCurve(
        ad_id=perf.ad_id,
        scope_id=perf.scope_id,
        observed_spend_usd=spend,
        observed_outcomes=outcomes,
        base_rate_per_usd=base_rate,
        confidence_weight=conf,
        segments=segments,
        has_diminishing_returns=False,
        note="Single historical observation; constant observed rate within cap.",
    )
