"""Unit & calibration tests for Phase 4 modules (parser, optimizer, media, validator, agent)."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import SAMPLE_OUTPUT_CSV
from data_loader import ReadOnlyDataStore
from media_indexer import MediaIndexer, _deterministic_profile
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AllocationEntry,
    CaseOutputRecord,
    MarketingRequest,
)
from validator import validate_and_repair


class TestAgentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = ReadOnlyDataStore()
        cls.indexer = MediaIndexer()

    def test_question_parser_net_value_and_blocks(self) -> None:
        req_nv = MarketingRequest(
            case_id="t1",
            campaign_id="campaign_02",
            question="Use $22 per qualifying unit for ad_09 and $25 for ad_11, effective on 2026-12-15.",
            as_of="2026-12-16",
            decision_deadline="2026-12-19",
            budget_usd=125.0,
            objective="net_value",
            success_event="net_fulfilled_featured_apple_unit",
            secondary_metric="late_gift_fulfillment_rate",
            secondary_operator="<=",
            secondary_limit_pct=6.0,
        )
        rules = parse_question_deterministic(req_nv)
        self.assertEqual(rules.per_ad_outcome_value_usd["ad_09"], 22.0)
        self.assertEqual(rules.per_ad_outcome_value_usd["ad_11"], 25.0)
        self.assertEqual(rules.effective_terms_date, "2026-12-15")

        req_blk = MarketingRequest(
            case_id="t2",
            campaign_id="campaign_09",
            question="Book at most one complete block at its signed amount. No partial blocks. Round the projected count down to a whole outcome.",
            as_of="2026-03-26",
            decision_deadline="2026-03-29",
            budget_usd=160.0,
            objective="max_confirmed_outcomes",
            success_event="retained_eligible_fold8_switcher_order",
            secondary_metric="eligible_fold8_return_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        rules_blk = parse_question_deterministic(req_blk)
        self.assertTrue(rules_blk.discrete_blocks.applies)
        self.assertTrue(rules_blk.discrete_blocks.no_partial_blocks)
        self.assertEqual(rules_blk.discrete_blocks.max_blocks, 1)
        self.assertTrue(rules_blk.discrete_blocks.round_projected_down)

    def test_missing_media_fallback(self) -> None:
        ad = AdCreative(
            ad_id="ad_missing",
            campaign_id="campaign_01",
            ad_copy="Test copy",
            cta="Shop Now",
            media_paths=["media/nonexistent.jpg"],
            resolved_media_paths=[],
            missing_media_paths=["media/nonexistent.jpg"],
            ad_source="campaign",
            brand="Test",
        )
        prof = _deterministic_profile(ad)
        self.assertEqual(prof.media_type, "text_only")
        self.assertEqual(prof.indexed_by, "deterministic_fallback")

    def test_invalid_llm_response_graceful_fallback(self) -> None:
        mock_llm = MagicMock()
        mock_llm.is_available = True
        mock_llm.chat_json.return_value = None  # Simulate API timeout / invalid JSON

        req = self.store.load_requests(sample=True)[0]
        agent = CampaignAgent(self.store, self.indexer, llm_client=mock_llm, use_llm=True)
        out, packet, _ = agent.run_case(req)
        val = validate_and_repair(out, packet)
        self.assertTrue(val.is_valid)

    def test_validator_catches_and_repairs_violations(self) -> None:
        req = self.store.load_requests(sample=True)[0]
        agent = CampaignAgent(self.store, self.indexer, use_llm=False)
        out, packet, _ = agent.run_case(req)

        bad = out.model_copy(deep=True)
        bad.allocations_json.append(
            AllocationEntry(ad_variant_id="ad_fake", scope={"scope_id": "scope_fake"}, allocation_usd=500.0)
        )
        bad.unallocated_budget_usd = 999.0
        val = validate_and_repair(bad, packet)
        self.assertFalse(val.is_valid)
        self.assertIsNotNone(val.record)
        total = sum(a.allocation_usd for a in val.record.allocations_json) + val.record.unallocated_budget_usd
        self.assertAlmostEqual(total, req.budget_usd, places=2)

    def test_37_sample_calibration_all_valid(self) -> None:
        reqs = self.store.load_requests(sample=True)
        agent = CampaignAgent(self.store, self.indexer, use_llm=False)
        with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8") as f:
            expected = {r["case_id"]: r for r in csv.DictReader(f)}

        exact_alloc_matches = 0
        for req in reqs:
            out, packet, _ = agent.run_case(req)
            val = validate_and_repair(out, packet)
            self.assertTrue(val.is_valid, f"{req.case_id} failed validation: {val.errors}")

            pred_map = {(a.ad_variant_id, a.scope["scope_id"]): float(a.allocation_usd) for a in val.record.allocations_json}
            exp_allocs = json.loads(expected[req.case_id]["allocations_json"])
            exp_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in exp_allocs}
            if pred_map == exp_map:
                exact_alloc_matches += 1

        print(f"\n[Sample Calibration] Exact allocation matches: {exact_alloc_matches}/{len(reqs)}")
        self.assertGreaterEqual(exact_alloc_matches, 25)


if __name__ == "__main__":
    unittest.main()
