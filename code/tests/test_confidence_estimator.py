"""Tests for Phase 7 confidence-aware estimation, Wilson CIs, shrinkage, and cold-start."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from confidence_estimator import (
    compute_hierarchical_prior,
    estimate_confidence,
    wilson_confidence_interval,
)
from marginal_estimator import estimate_marginal_curve
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AdScopePerformance,
    CampaignBrief,
    CaseScope,
    EvidencePacket,
    MarketingRequest,
    PrimaryMetricResult,
    SecondaryMetricResult,
)


def _req(budget: float = 100.0, objective: str = "max_confirmed_outcomes", outcome_val: float | None = None) -> MarketingRequest:
    return MarketingRequest(
        case_id="conf_01",
        campaign_id="camp_conf",
        question="Optimize budget.",
        as_of="2026-06-15",
        decision_deadline="2026-06-18",
        budget_usd=budget,
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=outcome_val,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _perf(
    ad_id: str,
    scope_id: str,
    spend: float,
    outcomes: int | None,
    clicks: int = 50,
    dates: list[str] | None = None,
    status: str = "confirmed",
    cap: float = 200.0,
) -> AdScopePerformance:
    return AdScopePerformance(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source="campaign",
        eligible=True,
        scope_max_spend_usd=cap,
        effective_max_spend_usd=cap,
        remaining_capacity=1000,
        delivery_count=len(dates) if dates else 1,
        delivery_dates=dates or ["2026-06-10"],
        total_clicks=clicks,
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="max_confirmed_outcomes", value=outcomes, unit="count", status=status  # type: ignore[arg-type]
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True
        ),
        evidence_quality="strong" if (outcomes or 0) >= 15 else "limited",
    )


def _pkt(req: MarketingRequest, scopes: list[CaseScope], perfs: list[AdScopePerformance]) -> EvidencePacket:
    ads = [
        AdCreative(ad_id=p.ad_id, campaign_id=req.campaign_id, ad_copy="c", cta="b", ad_source="campaign", brand="B")
        for p in perfs
    ]
    return EvidencePacket(
        request=req,
        campaign_brief=CampaignBrief(campaign_id=req.campaign_id, title="T", file_path="t.md", raw_markdown=""),
        eligible_scopes=scopes,
        ineligible_scopes=[],
        campaign_ads=ads,
        peer_ads=[],
        ad_scope_performances=perfs,
        ad_limits=[],
        completed_ab_tests=[],
        video_segments=[],
        evidence_refs=[],
    )


class TestConfidenceEstimator(unittest.TestCase):
    def test_wilson_ci_prefers_200_of_250_over_2_of_2(self) -> None:
        tiny = wilson_confidence_interval(2, 2)
        large = wilson_confidence_interval(200, 250)
        self.assertIsNotNone(tiny)
        self.assertIsNotNone(large)
        assert tiny is not None and large is not None
        # 2/2 has lower bound ~0.342, whereas 200/250 has lower bound ~0.746
        self.assertLess(tiny[0], large[0])

    def test_small_lucky_sample_vs_reliable_ad_allocation(self) -> None:
        # Ad_tiny: $2 spend, 2 outcomes (rate=1.0/USD, tiny sample!)
        # Ad_rel: $250 spend, 200 outcomes (rate=0.80/USD, high confidence!)
        # Baseline Phase 6 (use_confidence_lcb=False) picks Ad_tiny; Phase 7 (use_confidence_lcb=True) picks Ad_rel!
        req = _req(budget=100.0, objective="max_confirmed_outcomes")
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=100.0)
        s2 = CaseScope(scope_id="s2", case_id=req.case_id, eligible=True, max_spend_usd=100.0)
        p_tiny = _perf("ad_tiny", "s1", spend=2.0, outcomes=2, clicks=2, cap=100.0)
        p_rel = _perf("ad_rel", "s2", spend=250.0, outcomes=200, clicks=250, cap=100.0)
        pkt = _pkt(req, [s1, s2], [p_tiny, p_rel])
        rules = parse_question_deterministic(req)

        res_p6 = optimize_budget(pkt, rules, use_confidence_lcb=False)
        res_p7 = optimize_budget(pkt, rules, use_confidence_lcb=True)
        self.assertEqual(res_p6.allocations[0].ad_variant_id, "ad_tiny")
        self.assertEqual(res_p7.allocations[0].ad_variant_id, "ad_rel")

    def test_equal_performance_different_sample_sizes(self) -> None:
        req = _req(budget=50.0, objective="max_confirmed_outcomes")
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=50.0)
        s2 = CaseScope(scope_id="s2", case_id=req.case_id, eligible=True, max_spend_usd=50.0)
        p_small = _perf("ad_small", "s1", spend=10.0, outcomes=5, clicks=10, cap=50.0)
        p_large = _perf("ad_large", "s2", spend=100.0, outcomes=50, clicks=100, cap=50.0)
        pkt = _pkt(req, [s1, s2], [p_small, p_large])
        res = optimize_budget(pkt, parse_question_deterministic(req), use_confidence_lcb=True)
        self.assertEqual(res.allocations[0].ad_variant_id, "ad_large")

    def test_recency_and_variability_reduce_confidence(self) -> None:
        p_recent = _perf("ad_1", "s1", spend=60.0, outcomes=15, dates=["2026-06-14"])
        p_old = _perf("ad_1", "s1", spend=60.0, outcomes=15, dates=["2026-01-01"])
        c_rec = estimate_confidence(p_recent, [p_recent], "2026-06-15")
        c_old = estimate_confidence(p_old, [p_old], "2026-06-15")
        self.assertGreater(c_rec.confidence_score, c_old.confidence_score)

        c_stable = estimate_confidence(p_recent, [p_recent], "2026-06-15", variability_cv=0.05)
        c_noisy = estimate_confidence(p_recent, [p_recent], "2026-06-15", variability_cv=1.5)
        self.assertGreater(c_stable.confidence_score, c_noisy.confidence_score)

    def test_cold_start_hierarchical_prior_and_insufficient_gate(self) -> None:
        p_cold = _perf("ad_new", "s1", spend=0.0, outcomes=None, clicks=0, status="unavailable")
        p_scope_peer = _perf("ad_other", "s1", spend=100.0, outcomes=20, clicks=50)
        prior, src = compute_hierarchical_prior(p_cold, [p_cold, p_scope_peer])
        self.assertEqual(src, "scope_level_baseline")
        self.assertAlmostEqual(prior, 0.2, places=4)

        conf = estimate_confidence(p_cold, [p_cold, p_scope_peer], "2026-06-15")
        self.assertEqual(conf.confidence_level, "insufficient")
        self.assertEqual(conf.confidence_score, 0.0)

    def test_cumulative_spend_bands_and_full_pava(self) -> None:
        # Cumulative observations: ($50, 25), ($100, 35), ($150, 80) -> inc rates: 0.5, 0.2, 0.9
        # Full PAVA pools (0.2, 0.9) -> 0.55, then pools with 0.5 -> (25+10+45)/150 = 0.5333
        p = _perf("ad_1", "s1", spend=150.0, outcomes=80, cap=150.0)
        curve = estimate_marginal_curve(
            p,
            150.0,
            spend_bands=[(50.0, 25.0), (100.0, 35.0), (150.0, 80.0)],
            bands_are_cumulative=True,
        )
        self.assertEqual(len(curve.segments), 1)
        self.assertAlmostEqual(curve.segments[0].marginal_outcomes_per_usd, 80.0 / 150.0, places=4)


if __name__ == "__main__":
    unittest.main()
