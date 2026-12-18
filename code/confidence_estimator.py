"""Deterministic confidence-aware performance estimation and cold-start fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal

from schemas import AdScopePerformance, EvidencePacket

ConfidenceLevel = Literal["high", "moderate", "low", "insufficient"]


@dataclass
class ConfidenceEstimate:
    """Statistical reliability and shrinkage-adjusted rate for a placement."""

    ad_id: str
    scope_id: str
    observed_rate_per_usd: float
    shrunk_rate_per_usd: float
    conservative_lcb_rate_per_usd: float
    prior_rate_per_usd: float
    prior_source: str
    confidence_score: float
    confidence_level: ConfidenceLevel
    wilson_lower_cvr: float | None = None
    wilson_upper_cvr: float | None = None
    recency_factor: float = 1.0
    consistency_factor: float = 1.0
    sample_outcomes: int = 0
    sample_clicks: int = 0
    sample_spend_usd: float = 0.0
    note: str = ""


def wilson_confidence_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float] | None:
    """Compute exact Wilson score confidence interval for binomial proportions."""
    if trials <= 0 or successes < 0:
        return None
    k = min(successes, trials)
    p = k / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / trials) + (z2 / (4.0 * trials * trials)))
    return round(max(0.0, center - half_width), 6), round(min(1.0, center + half_width), 6)


def _recency_decay(delivery_dates: list[str], as_of: str, half_life_days: float = 60.0) -> float:
    if not delivery_dates:
        return 0.5
    try:
        latest = max(delivery_dates)
        d_obs = date.fromisoformat(latest)
        d_cut = date.fromisoformat(as_of)
        age = max(0, (d_cut - d_obs).days)
        return round(math.exp(-age / half_life_days), 4)
    except ValueError:
        return 0.8


def compute_hierarchical_prior(
    perf: AdScopePerformance,
    all_performances: list[AdScopePerformance],
) -> tuple[float, str]:
    """Resolve empirical Bayes prior rate (outcomes/USD) from temporally valid campaign evidence.

    Hierarchy:
    1. Ad-level settled performance across other scopes.
    2. Scope-level settled performance across other ads.
    3. Campaign-level settled baseline across all campaign ads.
    4. Conservative neutral fallback (observed rate if available, else 0.0).
    """
    ad_peers = [
        p for p in all_performances
        if p.ad_id == perf.ad_id
        and p.scope_id != perf.scope_id
        and p.ad_source == "campaign"
        and p.primary_metric.status == "confirmed"
        and p.total_spend_usd > 0
        and p.confirmed_outcomes is not None
    ]
    if ad_peers:
        tot_y = sum(p.confirmed_outcomes or 0 for p in ad_peers)
        tot_s = sum(p.total_spend_usd for p in ad_peers)
        if tot_s > 0:
            return tot_y / tot_s, "ad_level_baseline"

    scope_peers = [
        p for p in all_performances
        if p.scope_id == perf.scope_id
        and p.ad_id != perf.ad_id
        and p.ad_source == "campaign"
        and p.primary_metric.status == "confirmed"
        and p.total_spend_usd > 0
        and p.confirmed_outcomes is not None
    ]
    if scope_peers:
        tot_y = sum(p.confirmed_outcomes or 0 for p in scope_peers)
        tot_s = sum(p.total_spend_usd for p in scope_peers)
        if tot_s > 0:
            return tot_y / tot_s, "scope_level_baseline"

    camp_peers = [
        p for p in all_performances
        if p.ad_source == "campaign"
        and p.primary_metric.status == "confirmed"
        and p.total_spend_usd > 0
        and p.confirmed_outcomes is not None
    ]
    if camp_peers:
        tot_y = sum(p.confirmed_outcomes or 0 for p in camp_peers)
        tot_s = sum(p.total_spend_usd for p in camp_peers)
        if tot_s > 0:
            return tot_y / tot_s, "campaign_baseline"

    if perf.total_spend_usd > 0 and perf.confirmed_outcomes is not None:
        return perf.confirmed_outcomes / perf.total_spend_usd, "self_fallback"
    return 0.0, "neutral_zero_fallback"


def estimate_confidence(
    perf: AdScopePerformance,
    all_performances: list[AdScopePerformance],
    as_of: str,
    prior_strength_usd: float = 20.0,
    lcb_z: float = 0.5,
    variability_cv: float | None = None,
) -> ConfidenceEstimate:
    """Compute statistical confidence, Wilson CI, and Gamma-Poisson shrinkage rate."""
    spend = max(0.0, float(perf.total_spend_usd))
    outcomes = max(0, int(perf.confirmed_outcomes or 0))
    clicks = max(0, int(perf.total_clicks))

    prior_rate, prior_source = compute_hierarchical_prior(perf, all_performances)
    recency = _recency_decay(perf.delivery_dates, as_of)

    if variability_cv is not None:
        consistency = round(1.0 / (1.0 + max(0.0, variability_cv)), 4)
    elif perf.delivery_count >= 2:
        consistency = 0.85
    elif perf.delivery_count == 1:
        consistency = 0.75
    else:
        consistency = 0.0

    # Insufficient evidence / cold-start
    if perf.primary_metric.status != "confirmed" or spend <= 0 or perf.confirmed_outcomes is None:
        return ConfidenceEstimate(
            ad_id=perf.ad_id,
            scope_id=perf.scope_id,
            observed_rate_per_usd=0.0,
            shrunk_rate_per_usd=round(prior_rate, 6),
            conservative_lcb_rate_per_usd=0.0,
            prior_rate_per_usd=round(prior_rate, 6),
            prior_source=prior_source,
            confidence_score=0.0,
            confidence_level="insufficient",
            recency_factor=recency,
            consistency_factor=consistency,
            sample_outcomes=outcomes,
            sample_clicks=clicks,
            sample_spend_usd=spend,
            note=f"Insufficient/unconfirmed evidence ({perf.primary_metric.status}); prior from {prior_source}.",
        )

    obs_rate = outcomes / spend
    # Empirical-Bayes Gamma-Poisson posterior: alpha = outcomes + prior_strength * prior_rate, beta = spend + prior_strength
    alpha_post = outcomes + prior_strength_usd * prior_rate
    beta_post = spend + prior_strength_usd
    shrunk_rate = alpha_post / beta_post
    post_std = math.sqrt(alpha_post) / beta_post
    # Conservative LCB never inflates a confirmed placement above its own observed rate
    lcb_rate = max(0.0, min(obs_rate, shrunk_rate) - lcb_z * post_std)

    wilson = wilson_confidence_interval(outcomes, clicks) if clicks > 0 else None

    # Sample-size & completeness confidence score in (0, 1]
    out_term = outcomes / (outcomes + 8.0)
    spend_term = spend / (spend + 40.0)
    click_term = (clicks / (clicks + 30.0)) if clicks > 0 else 0.4
    raw_score = (0.45 * out_term + 0.25 * spend_term + 0.15 * click_term + 0.15 * recency) * consistency
    conf_score = round(min(1.0, max(0.0, raw_score)), 4)

    if outcomes >= 15 and spend >= 50.0 and conf_score >= 0.55:
        level: ConfidenceLevel = "high"
    elif outcomes >= 5 and spend >= 20.0 and conf_score >= 0.30:
        level = "moderate"
    elif outcomes > 0 or spend > 0:
        level = "low"
    else:
        level = "insufficient"

    return ConfidenceEstimate(
        ad_id=perf.ad_id,
        scope_id=perf.scope_id,
        observed_rate_per_usd=round(obs_rate, 6),
        shrunk_rate_per_usd=round(shrunk_rate, 6),
        conservative_lcb_rate_per_usd=round(lcb_rate, 6),
        prior_rate_per_usd=round(prior_rate, 6),
        prior_source=prior_source,
        confidence_score=conf_score,
        confidence_level=level,
        wilson_lower_cvr=wilson[0] if wilson else None,
        wilson_upper_cvr=wilson[1] if wilson else None,
        recency_factor=recency,
        consistency_factor=consistency,
        sample_outcomes=outcomes,
        sample_clicks=clicks,
        sample_spend_usd=spend,
        note=f"{level} confidence (n={outcomes}, spend=${spend:.2f}, prior={prior_source}).",
    )
