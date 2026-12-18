"""Adversarial edge-case tests for safety, constraint preservation, and fail-safe handling."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_intelligence import analyze_creative_asset, validate_vlm_profile
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AdScopePerformance,
    AllocationEntry,
    CampaignBrief,
    CaseOutputRecord,
    CaseScope,
    CreativeProfile,
    EvidencePacket,
    MarketingRequest,
    PrimaryMetricResult,
    SecondaryMetricResult,
)
from validator import validate_and_repair


def _adv_pkt(
    budget: float = 100.0,
    objective: str = "cost_per_outcome",
    outcome_val: float | None = None,
    scopes: list[CaseScope] | None = None,
    perfs: list[AdScopePerformance] | None = None,
) -> tuple[MarketingRequest, EvidencePacket]:
    req = MarketingRequest(
        case_id="adv_01",
        campaign_id="camp_adv",
        question="Ambiguous or adversarial request.",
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
    sc = scopes or []
    pf = perfs or []
    ads = [
        AdCreative(ad_id=p.ad_id, campaign_id="camp_adv", ad_copy="c", cta="b", ad_source="campaign", brand="Adv")
        for p in pf
    ]
    pkt = EvidencePacket(
        request=req,
        campaign_brief=CampaignBrief(campaign_id="camp_adv", title="Adv", file_path="adv.md", raw_markdown=""),
        eligible_scopes=[s for s in sc if s.eligible],
        ineligible_scopes=[s for s in sc if not s.eligible],
        campaign_ads=ads,
        peer_ads=[],
        ad_scope_performances=pf,
        ad_limits=[],
        completed_ab_tests=[],
        video_segments=[],
        evidence_refs=[],
    )
    return req, pkt


class TestAdversarialCases(unittest.TestCase):
    def test_zero_and_negative_budget_handled_safely(self) -> None:
        for b in (0.0, -50.0):
            req, pkt = _adv_pkt(budget=b)
            res = optimize_budget(pkt, parse_question_deterministic(req))
            self.assertEqual(res.allocations, [])
            self.assertGreaterEqual(res.unallocated_budget_usd, 0.0)

    def test_empty_dataset_no_scopes_no_perfs(self) -> None:
        req, pkt = _adv_pkt(budget=500.0, scopes=[], perfs=[])
        res = optimize_budget(pkt, parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 500)

    def test_missing_contribution_value_for_net_value(self) -> None:
        s1 = CaseScope(scope_id="s1", case_id="adv_01", eligible=True, max_spend_usd=100.0)
        p1 = AdScopePerformance(
            ad_id="ad_1",
            scope_id="s1",
            ad_source="campaign",
            eligible=True,
            effective_max_spend_usd=100.0,
            total_spend_usd=50.0,
            confirmed_outcomes=10,
            primary_metric=PrimaryMetricResult(name="net_value", value=None, unit="USD", status="unavailable"),
            secondary_metric=SecondaryMetricResult(name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True),
            evidence_quality="strong",
        )
        req, pkt = _adv_pkt(budget=100.0, objective="net_value", outcome_val=None, scopes=[s1], perfs=[p1])
        res = optimize_budget(pkt, parse_question_deterministic(req))
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 100)

    def test_multiple_scopes_sharing_one_ad_respects_each_cap(self) -> None:
        s1 = CaseScope(scope_id="s1", case_id="adv_01", eligible=True, max_spend_usd=40.0)
        s2 = CaseScope(scope_id="s2", case_id="adv_01", eligible=True, max_spend_usd=50.0)
        p1 = AdScopePerformance(
            ad_id="ad_1", scope_id="s1", ad_source="campaign", eligible=True,
            effective_max_spend_usd=40.0, total_spend_usd=40.0, confirmed_outcomes=10,
            primary_metric=PrimaryMetricResult(name="cost_per_outcome", value=4.0, unit="USD", status="confirmed"),
            secondary_metric=SecondaryMetricResult(name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True),
            evidence_quality="strong",
        )
        p2 = AdScopePerformance(
            ad_id="ad_1", scope_id="s2", ad_source="campaign", eligible=True,
            effective_max_spend_usd=50.0, total_spend_usd=50.0, confirmed_outcomes=10,
            primary_metric=PrimaryMetricResult(name="cost_per_outcome", value=5.0, unit="USD", status="confirmed"),
            secondary_metric=SecondaryMetricResult(name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True),
            evidence_quality="strong",
        )
        req, pkt = _adv_pkt(budget=120.0, scopes=[s1, s2], perfs=[p1, p2])
        res = optimize_budget(pkt, parse_question_deterministic(req))
        self.assertEqual(sum(a.allocation_usd for a in res.allocations), 90)
        self.assertEqual(res.unallocated_budget_usd, 30)

    def test_validator_rejects_duplicate_and_negative_allocations(self) -> None:
        s1 = CaseScope(scope_id="s1", case_id="adv_01", eligible=True, max_spend_usd=100.0)
        p1 = AdScopePerformance(
            ad_id="ad_1", scope_id="s1", ad_source="campaign", eligible=True,
            effective_max_spend_usd=100.0, total_spend_usd=50.0, confirmed_outcomes=10,
            primary_metric=PrimaryMetricResult(name="cost_per_outcome", value=5.0, unit="USD", status="confirmed"),
            secondary_metric=SecondaryMetricResult(name="return_rate", value=2.0, status="confirmed", operator="<=", limit=10.0, meets_limit=True),
            evidence_quality="strong",
        )
        req, pkt = _adv_pkt(budget=100.0, scopes=[s1], perfs=[p1])
        bad = CaseOutputRecord(
            case_id="adv_01",
            allocations_json=[
                AllocationEntry(ad_variant_id="ad_1", scope={"scope_id": "s1"}, allocation_usd=50.0),
                AllocationEntry(ad_variant_id="ad_1", scope={"scope_id": "s1"}, allocation_usd=50.0),
                AllocationEntry(ad_variant_id="ad_1", scope={"scope_id": "s1"}, allocation_usd=-10.0),
            ],
            unallocated_budget_usd=10.0,
            rationale="bad",
        )
        val = validate_and_repair(bad, pkt)
        self.assertFalse(val.is_valid)
        self.assertEqual(len(val.record.allocations_json), 1)
        self.assertEqual(val.record.unallocated_budget_usd, 50)

    def test_unavailable_asset_and_malformed_vlm(self) -> None:
        ad = AdCreative(
            ad_id="ad_x", campaign_id="c", ad_copy="Test", cta="", media_paths=["media/bad.mp4"],
            resolved_media_paths=[], missing_media_paths=["media/bad.mp4"], ad_source="campaign", brand="B"
        )
        an = analyze_creative_asset(ad, CreativeProfile(ad_id="ad_x", media_type="text_only", visual_theme="", indexed_by="vlm"))
        self.assertFalse(an.vlm_validated)
        self.assertFalse(validate_vlm_profile(CreativeProfile(ad_id="ad_x", media_type="image", visual_theme="   ", indexed_by="vlm")))


if __name__ == "__main__":
    unittest.main()
