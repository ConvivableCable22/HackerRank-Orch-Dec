"""Tests for marginal performance estimation, diminishing returns, and decision quality."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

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


def _syn_req(budget: float, objective: str = "max_confirmed_outcomes", outcome_val: float | None = None) -> MarketingRequest:
    return MarketingRequest(
        case_id="marg_01",
        campaign_id="camp_marg",
        question="Optimize budget.",
        as_of="2026-06-10",
        decision_deadline="2026-06-12",
        budget_usd=budget,
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=outcome_val,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _syn_perf(ad_id: str, scope_id: str, spend: float, outcomes: int, cap: float = 500.0) -> AdScopePerformance:
    return AdScopePerformance(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source="campaign",
        eligible=True,
        scope_max_spend_usd=cap,
        effective_max_spend_usd=cap,
        remaining_capacity=1000,
        delivery_count=3,
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="max_confirmed_outcomes", value=outcomes, unit="count", status="confirmed"
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate", value=3.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True
        ),
        evidence_quality="strong",
    )


def _syn_pkt(req: MarketingRequest, scopes: list[CaseScope], perfs: list[AdScopePerformance]) -> EvidencePacket:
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


class TestMarginalOptimization(unittest.TestCase):
    def test_diminishing_returns_beats_naive_average_greedy(self) -> None:
        # Ad A: 100, 60, 25 per $100 (total 185 on $300)
        # Ad B: 75, 70, 65 per $100 (total 210 on $300)
        # Optimal $300 split: Ad A $100 (100) + Ad B $200 (75+70=145) = 245 outcomes!
        req = _syn_req(budget=300.0, objective="max_confirmed_outcomes")
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=300.0)
        s2 = CaseScope(scope_id="s2", case_id=req.case_id, eligible=True, max_spend_usd=300.0)
        pA = _syn_perf("ad_A", "s1", spend=300.0, outcomes=185, cap=300.0)
        pB = _syn_perf("ad_B", "s2", spend=300.0, outcomes=210, cap=300.0)
        bands = {
            ("ad_A", "s1"): [(100.0, 100.0), (100.0, 60.0), (100.0, 25.0)],
            ("ad_B", "s2"): [(100.0, 75.0), (100.0, 70.0), (100.0, 65.0)],
        }
        res = optimize_budget(_syn_pkt(req, [s1, s2], [pA, pB]), parse_question_deterministic(req), spend_bands_by_key=bands)
        alloc_map = {a.ad_variant_id: a.allocation_usd for a in res.allocations}
        self.assertEqual(alloc_map["ad_A"], 100)
        self.assertEqual(alloc_map["ad_B"], 200)
        self.assertEqual(res.expected_total_outcomes, 245.0)
        # Naive average greedy would put all $300 on Ad B (210) or Ad A (185); 245 > 210!
        self.assertGreater(res.expected_total_outcomes, 210.0)

    def test_joint_scope_cap_with_diminishing_returns(self) -> None:
        # Both ads share scope s1 with max_spend_usd=100
        req = _syn_req(budget=200.0, objective="max_confirmed_outcomes")
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=100.0)
        pA = _syn_perf("ad_A", "s1", spend=100.0, outcomes=70, cap=100.0)
        pB = _syn_perf("ad_B", "s1", spend=100.0, outcomes=80, cap=100.0)
        bands = {
            ("ad_A", "s1"): [(50.0, 60.0), (50.0, 10.0)],
            ("ad_B", "s1"): [(50.0, 40.0), (50.0, 40.0)],
        }
        res = optimize_budget(_syn_pkt(req, [s1], [pA, pB]), parse_question_deterministic(req), spend_bands_by_key=bands)
        alloc_map = {a.ad_variant_id: a.allocation_usd for a in res.allocations}
        self.assertEqual(alloc_map["ad_A"], 50)
        self.assertEqual(alloc_map["ad_B"], 50)
        self.assertEqual(res.expected_total_outcomes, 100.0)
        self.assertEqual(res.unallocated_budget_usd, 100)

    def test_net_value_stops_when_marginal_utility_negative(self) -> None:
        # Unit value = $2.00; band 1 yields 1.0 outcomes/$ (net +$1/$), band 2 yields 0.25 outcomes/$ (net -$0.50/$)
        req = _syn_req(budget=200.0, objective="net_value", outcome_val=2.0)
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=200.0)
        pA = _syn_perf("ad_A", "s1", spend=200.0, outcomes=125, cap=200.0)
        pA.primary_metric = PrimaryMetricResult(name="net_value", value=50.0, unit="USD", status="confirmed")
        bands = {("ad_A", "s1"): [(100.0, 100.0), (100.0, 25.0)]}
        res = optimize_budget(_syn_pkt(req, [s1], [pA]), parse_question_deterministic(req), spend_bands_by_key=bands)
        self.assertEqual(len(res.allocations), 1)
        self.assertEqual(res.allocations[0].allocation_usd, 100)
        self.assertEqual(res.unallocated_budget_usd, 100)
        self.assertEqual(res.expected_total_net_value, 100.0)

    def test_non_monotonic_pava_smoothing(self) -> None:
        p = _syn_perf("ad_1", "s1", spend=100.0, outcomes=50, cap=100.0)
        curve = estimate_marginal_curve(p, 100.0, spend_bands=[(50.0, 10.0), (50.0, 40.0)])
        # Non-monotonic (0.2 then 0.8) gets pooled to concave 0.5/USD across $100
        self.assertEqual(len(curve.segments), 1)
        self.assertAlmostEqual(curve.segments[0].marginal_outcomes_per_usd, 0.5, places=4)

    def test_deterministic_tie_breaking(self) -> None:
        req = _syn_req(budget=50.0, objective="max_confirmed_outcomes")
        s1 = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=50.0)
        s2 = CaseScope(scope_id="s2", case_id=req.case_id, eligible=True, max_spend_usd=50.0)
        p1 = _syn_perf("ad_1", "s1", spend=50.0, outcomes=25, cap=50.0)
        p2 = _syn_perf("ad_2", "s2", spend=50.0, outcomes=25, cap=50.0)
        pkt = _syn_pkt(req, [s1, s2], [p1, p2])
        r1 = optimize_budget(pkt, parse_question_deterministic(req))
        r2 = optimize_budget(pkt, parse_question_deterministic(req))
        self.assertEqual(r1.allocations, r2.allocations)


if __name__ == "__main__":
    unittest.main()
