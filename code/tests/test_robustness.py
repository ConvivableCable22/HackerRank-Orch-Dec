"""Synthetic generalization and robustness tests for edge cases and constraints."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AdScopePerformance,
    CampaignBrief,
    CaseScope,
    EffectiveAdLimit,
    EvidencePacket,
    MarketingRequest,
    PrimaryMetricResult,
    SecondaryMetricResult,
)
from validator import validate_and_repair


def _make_req(
    budget: float = 100.0,
    objective: str = "cost_per_outcome",
    op: str = "<=",
    limit: float = 10.0,
    question: str = "Allocate budget.",
    outcome_val: float | None = None,
) -> MarketingRequest:
    return MarketingRequest(
        case_id="syn_01",
        campaign_id="campaign_syn",
        question=question,
        as_of="2026-06-10",
        decision_deadline="2026-06-12",
        budget_usd=budget,
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=outcome_val,
        secondary_metric="return_rate",
        secondary_operator=op,  # type: ignore[arg-type]
        secondary_limit_pct=limit,
    )


def _make_perf(
    ad_id: str,
    scope_id: str,
    eligible: bool = True,
    cap: float | None = 100.0,
    rem_cap: int | None = 10,
    spend: float = 50.0,
    outcomes: int | None = 10,
    p_val: float | None = 5.0,
    p_status: str = "confirmed",
    s_val: float | None = 4.0,
    s_status: str = "confirmed",
    meets: bool | None = True,
    ad_source: str = "campaign",
    limit_reason: str = "",
) -> AdScopePerformance:
    lim = (
        EffectiveAdLimit(
            limit_id=f"lim_{ad_id}",
            scope_id=scope_id,
            ad_id=ad_id,
            max_spend_usd=cap,
            remaining_capacity=rem_cap,
            effective_on="2026-06-01",
            reported_on="2026-06-01",
            reason=limit_reason,
            source_id=f"lim_{ad_id}",
        )
        if limit_reason or rem_cap is not None
        else None
    )
    return AdScopePerformance(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source=ad_source,  # type: ignore[arg-type]
        eligible=eligible,
        scope_max_spend_usd=cap,
        effective_ad_limit=lim,
        effective_max_spend_usd=cap,
        remaining_capacity=rem_cap,
        delivery_count=1,
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="cost_per_outcome", value=p_val, unit="USD", status=p_status  # type: ignore[arg-type]
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate",
            value=s_val,
            status=s_status,  # type: ignore[arg-type]
            operator="<=",
            limit=10.0,
            meets_limit=meets,
        ),
        evidence_quality="strong",
    )


def _make_packet(req: MarketingRequest, scopes: list[CaseScope], perfs: list[AdScopePerformance]) -> EvidencePacket:
    ads = [
        AdCreative(
            ad_id=p.ad_id,
            campaign_id=req.campaign_id,
            ad_copy="Copy",
            cta="Buy",
            ad_source=p.ad_source,
            brand="Syn",
        )
        for p in perfs
    ]
    return EvidencePacket(
        request=req,
        campaign_brief=CampaignBrief(campaign_id=req.campaign_id, title="Syn", file_path="syn.md", raw_markdown=""),
        eligible_scopes=[s for s in scopes if s.eligible],
        ineligible_scopes=[s for s in scopes if not s.eligible],
        campaign_ads=[a for a in ads if a.ad_source == "campaign"],
        peer_ads=[a for a in ads if a.ad_source == "peer"],
        ad_scope_performances=perfs,
        ad_limits=[],
        completed_ab_tests=[],
        video_segments=[],
        evidence_refs=[],
    )


class TestRobustnessEdgeCases(unittest.TestCase):
    def test_zero_eligible_placements_leaves_all_unallocated(self) -> None:
        req = _make_req(budget=250.0)
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=False, max_spend_usd=200.0)
        perf = _make_perf("ad_1", "s1", eligible=False)
        res = optimize_budget(_make_packet(req, [scope], [perf]), parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 250)

    def test_very_small_and_large_budgets(self) -> None:
        req_small = _make_req(budget=1.0)
        scope = CaseScope(scope_id="s1", case_id=req_small.case_id, eligible=True, max_spend_usd=100.0)
        perf = _make_perf("ad_1", "s1", cap=100.0)
        res_small = optimize_budget(_make_packet(req_small, [scope], [perf]), parse_question_deterministic(req_small))
        self.assertEqual(res_small.allocations[0].allocation_usd, 1)
        self.assertEqual(res_small.unallocated_budget_usd, 0)

        req_large = _make_req(budget=10000.0)
        res_large = optimize_budget(_make_packet(req_large, [scope], [perf]), parse_question_deterministic(req_large))
        self.assertEqual(res_large.allocations[0].allocation_usd, 100)
        self.assertEqual(res_large.unallocated_budget_usd, 9900)

    def test_multiple_ads_sharing_one_scope_respects_scope_cap(self) -> None:
        req = _make_req(budget=200.0)
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=80.0)
        p1 = _make_perf("ad_1", "s1", cap=80.0, spend=40.0, outcomes=10, p_val=4.0)
        p2 = _make_perf("ad_2", "s1", cap=80.0, spend=60.0, outcomes=10, p_val=6.0)
        res = optimize_budget(_make_packet(req, [scope], [p1, p2]), parse_question_deterministic(req))
        self.assertEqual(len(res.allocations), 1)
        self.assertEqual(res.allocations[0].ad_variant_id, "ad_1")
        self.assertEqual(res.allocations[0].allocation_usd, 80)
        self.assertEqual(res.unallocated_budget_usd, 120)

    def test_exhausted_ad_capacity_rejected(self) -> None:
        req = _make_req(budget=100.0)
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=100.0)
        perf = _make_perf("ad_1", "s1", rem_cap=0)
        res = optimize_budget(_make_packet(req, [scope], [perf]), parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 100)

    def test_pending_and_zero_outcomes_rejected(self) -> None:
        req = _make_req(budget=100.0)
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=100.0)
        p_pend = _make_perf("ad_1", "s1", s_val=None, s_status="pending", meets=None)
        p_zero = _make_perf("ad_2", "s1", outcomes=0, p_val=None, p_status="unavailable")
        res = optimize_budget(_make_packet(req, [scope], [p_pend, p_zero]), parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])

    def test_insufficient_budget_for_discrete_block(self) -> None:
        req = _make_req(
            budget=90.0,
            objective="max_confirmed_outcomes",
            question="Book one $125 block. No partial blocks.",
        )
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=125.0)
        perf = _make_perf("ad_1", "s1", cap=125.0, p_val=10, outcomes=10)
        res = optimize_budget(_make_packet(req, [scope], [perf]), parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 90)

    def test_net_value_from_ad_limit_reason(self) -> None:
        req = _make_req(
            budget=135.0,
            objective="net_value",
            question="Use signed contribution terms.",
            outcome_val=None,
        )
        scope = CaseScope(scope_id="s1", case_id=req.case_id, eligible=True, max_spend_usd=135.0)
        perf = _make_perf(
            "ad_1",
            "s1",
            cap=135.0,
            spend=50.0,
            outcomes=10,
            p_val=None,
            p_status="unavailable",
            limit_reason="Signed finance terms: Contribution is $9.20 per qualifying order.",
        )
        pkt = _make_packet(req, [scope], [perf])
        res = optimize_budget(pkt, parse_question_deterministic(req))
        self.assertEqual(len(res.allocations), 1)
        self.assertEqual(res.allocations[0].allocation_usd, 135)
        val = validate_and_repair(
            __import__("schemas").CaseOutputRecord(
                case_id=req.case_id,
                allocations_json=res.allocations,
                unallocated_budget_usd=res.unallocated_budget_usd,
                rationale="ok",
            ),
            pkt,
        )
        self.assertTrue(val.is_valid)


if __name__ == "__main__":
    unittest.main()
