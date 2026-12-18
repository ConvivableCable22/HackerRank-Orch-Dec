"""Phase 10 hardening tests: exact discrete knapsack, Wilson analytical check, objective separation."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from confidence_estimator import wilson_confidence_interval
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AdScopePerformance,
    CampaignBrief,
    CaseScope,
    DiscreteBlockRule,
    EvidencePacket,
    MarketingRequest,
    PrimaryMetricResult,
    QuestionRules,
    SecondaryMetricResult,
)


def _mk_perf(ad_id: str, sid: str, spend: float, outcomes: int, cap: float = 100.0) -> AdScopePerformance:
    return AdScopePerformance(
        ad_id=ad_id,
        scope_id=sid,
        ad_source="campaign",
        eligible=True,
        scope_max_spend_usd=cap,
        effective_max_spend_usd=cap,
        remaining_capacity=1000,
        delivery_count=1,
        delivery_dates=["2026-06-10"],
        total_clicks=100,
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="max_confirmed_outcomes", value=outcomes, unit="count", status="confirmed"
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True
        ),
        evidence_quality="strong",
    )


class TestPhase10Hardening(unittest.TestCase):
    def test_exact_discrete_knapsack_beats_greedy(self) -> None:
        # Budget = $100.
        # Block A: $60 -> 60 outcomes (1.0/USD). Greedy picks A ($60) and leaves $40 idle -> 60 outcomes.
        # Block B: $50 -> 45 outcomes (0.9/USD).
        # Block C: $50 -> 45 outcomes (0.9/USD).
        # Exact branch-and-bound picks B + C ($100) -> 90 outcomes!
        req = MarketingRequest(
            case_id="knap_01",
            campaign_id="camp_k",
            question="Book complete blocks. No partial blocks.",
            as_of="2026-06-15",
            decision_deadline="2026-06-18",
            budget_usd=100.0,
            objective="max_confirmed_outcomes",
            success_event="order",
            secondary_metric="return_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        scopes = [
            CaseScope(scope_id="sA", case_id="knap_01", eligible=True, max_spend_usd=60.0),
            CaseScope(scope_id="sB", case_id="knap_01", eligible=True, max_spend_usd=50.0),
            CaseScope(scope_id="sC", case_id="knap_01", eligible=True, max_spend_usd=50.0),
        ]
        perfs = [
            _mk_perf("ad_A", "sA", spend=60.0, outcomes=60, cap=60.0),
            _mk_perf("ad_B", "sB", spend=50.0, outcomes=45, cap=50.0),
            _mk_perf("ad_C", "sC", spend=50.0, outcomes=45, cap=50.0),
        ]
        ads = [AdCreative(ad_id=p.ad_id, campaign_id="camp_k", ad_copy="c", cta="b", ad_source="campaign", brand="B") for p in perfs]
        pkt = EvidencePacket(
            request=req,
            campaign_brief=CampaignBrief(campaign_id="camp_k", title="K", file_path="k.md", raw_markdown=""),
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
        rules = QuestionRules(
            case_id="knap_01",
            discrete_blocks=DiscreteBlockRule(
                applies=True,
                per_ad_block_usd={"ad_A": 60.0, "ad_B": 50.0, "ad_C": 50.0},
                no_partial_blocks=True,
                max_blocks=None,
                round_projected_down=False,
            ),
        )
        res = optimize_budget(pkt, rules)
        chosen = {a.ad_variant_id for a in res.allocations}
        self.assertEqual(chosen, {"ad_B", "ad_C"})
        self.assertEqual(res.expected_total_outcomes, 90.0)
        self.assertEqual(res.unallocated_budget_usd, 0)

    def test_multi_block_cost_per_outcome_books_blocks(self) -> None:
        req = MarketingRequest(
            case_id="knap_cpo",
            campaign_id="camp_k",
            question="Book complete blocks. No partial blocks.",
            as_of="2026-06-15",
            decision_deadline="2026-06-18",
            budget_usd=100.0,
            objective="cost_per_outcome",
            success_event="order",
            secondary_metric="return_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        scopes = [
            CaseScope(scope_id="sA", case_id="knap_cpo", eligible=True, max_spend_usd=50.0),
            CaseScope(scope_id="sB", case_id="knap_cpo", eligible=True, max_spend_usd=50.0),
        ]
        perfs = [
            _mk_perf("ad_A", "sA", spend=50.0, outcomes=25, cap=50.0),
            _mk_perf("ad_B", "sB", spend=50.0, outcomes=10, cap=50.0),
        ]
        for p in perfs:
            p.primary_metric = PrimaryMetricResult(
                name="cost_per_outcome", value=round(p.total_spend_usd / (p.confirmed_outcomes or 1), 2), unit="USD", status="confirmed"
            )
        ads = [AdCreative(ad_id=p.ad_id, campaign_id="camp_k", ad_copy="c", cta="b", ad_source="campaign", brand="B") for p in perfs]
        pkt = EvidencePacket(
            request=req,
            campaign_brief=CampaignBrief(campaign_id="camp_k", title="K", file_path="k.md", raw_markdown=""),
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
        rules = QuestionRules(
            case_id="knap_cpo",
            discrete_blocks=DiscreteBlockRule(
                applies=True, per_ad_block_usd={"ad_A": 50.0, "ad_B": 50.0}, no_partial_blocks=True, max_blocks=None
            ),
        )
        res = optimize_budget(pkt, rules)
        self.assertEqual(len(res.allocations), 2)
        self.assertEqual(res.unallocated_budget_usd, 0)

    def test_exact_analytical_binomial_wilson_coverage(self) -> None:
        # Verify exact Binomial analytical coverage for p=0.20, n=50 is ~95%
        p, n = 0.20, 50
        cov = 0.0
        for k in range(n + 1):
            ci = wilson_confidence_interval(k, n, z=1.96)
            if ci and ci[0] <= p <= ci[1]:
                prob = math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))
                cov += prob
        self.assertGreaterEqual(cov, 0.93)
        self.assertLessEqual(cov, 0.98)


if __name__ == "__main__":
    unittest.main()
