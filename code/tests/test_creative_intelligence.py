"""Tests for Phase 8 evidence-driven creative intelligence."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from creative_intelligence import (
    analyze_ab_experiment_statistics,
    analyze_creative_asset,
    analyze_video_performance,
    detect_creative_fatigue,
    validate_vlm_profile,
)
from data_loader import ReadOnlyDataStore
from media_indexer import MediaIndexer
from schemas import (
    AbComparisonEvidence,
    AbTestArmResult,
    AdCreative,
    CreativeProfile,
    DeliveryRecord,
    PrimaryMetricResult,
    SecondaryMetricResult,
    VideoSegmentEvidence,
)


def _arm(arm_id: str, ad_id: str, spend: float, outcomes: int, trials: int, sec_rate: float = 4.0, meets: bool = True) -> AbTestArmResult:
    return AbTestArmResult(
        arm_id=arm_id,
        delivery_ids=[f"d_{arm_id}"],
        ad_ids=[ad_id],
        scope_ids=["s1"],
        assignment_method="randomized",
        changed_element="opening",
        held_fixed="audience",
        reported_on="2026-06-05",
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="cost_per_outcome",
            value=round(spend / outcomes, 2) if outcomes > 0 else None,
            unit="USD",
            status="confirmed" if outcomes > 0 else "unavailable",
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate",
            value=sec_rate,
            status="confirmed",
            operator="<=",
            limit=10.0,
            meets_limit=meets,
            numerator=int(round(sec_rate * trials / 100.0)),
            denominator=trials,
        ),
    )


class TestCreativeIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = ReadOnlyDataStore()
        cls.indexer = MediaIndexer()

    def test_real_asset_extraction_and_missing_asset_handling(self) -> None:
        ads = self.store.get_all_ads()
        img_ad = next(a for a in ads if len(a.resolved_media_paths) == 1 and a.resolved_media_paths[0].endswith(".jpg"))
        prof = self.indexer.index_ad(img_ad, use_vlm=False)
        analysis = analyze_creative_asset(img_ad, prof, extract_colors=True)
        self.assertEqual(analysis.creative_format, "image")
        self.assertTrue(analysis.has_accessible_media)
        self.assertGreater(len(analysis.dominant_colors), 0)

        missing_ad = AdCreative(
            ad_id="ad_miss",
            campaign_id="c1",
            ad_copy="",
            cta="",
            media_paths=["media/nope.jpg"],
            resolved_media_paths=[],
            missing_media_paths=["media/nope.jpg"],
            ad_source="campaign",
            brand="B",
        )
        miss_an = analyze_creative_asset(missing_ad, None)
        self.assertEqual(miss_an.creative_format, "text_only")
        self.assertFalse(miss_an.has_accessible_media)
        self.assertEqual(miss_an.creative_completeness_score, 0.0)

    def test_malformed_vlm_profile_rejected(self) -> None:
        bad_vlm = CreativeProfile(
            ad_id="ad_1",
            media_type="image",
            visual_theme="",  # Empty VLM visual_theme -> rejected
            indexed_by="vlm",
        )
        self.assertFalse(validate_vlm_profile(bad_vlm))

    def test_ab_experiment_clear_vs_uncertain_vs_incomplete(self) -> None:
        # Clear winner: arm_02 has much higher conversion rate (120/200 vs 20/200)
        ab_clear = AbComparisonEvidence(
            comparison_id="ab_clear",
            reported_on="2026-06-05",
            arms=[_arm("arm_01", "ad_1", 100.0, 20, 200), _arm("arm_02", "ad_2", 100.0, 120, 200)],
            is_valid_comparison=True,
        )
        res_clear = analyze_ab_experiment_statistics(ab_clear, "cost_per_outcome")
        self.assertEqual(res_clear.status, "clear_winner")
        self.assertEqual(res_clear.winner_arm_id, "arm_02")

        # Uncertain small difference: 11/50 vs 10/50
        ab_unc = AbComparisonEvidence(
            comparison_id="ab_unc",
            reported_on="2026-06-05",
            arms=[_arm("arm_01", "ad_1", 50.0, 10, 50), _arm("arm_02", "ad_2", 50.0, 11, 50)],
            is_valid_comparison=True,
        )
        res_unc = analyze_ab_experiment_statistics(ab_unc, "cost_per_outcome")
        self.assertEqual(res_unc.status, "uncertain")
        self.assertIsNone(res_unc.winner_arm_id)

        # Missing control (<2 arms) -> incomplete
        ab_inc = AbComparisonEvidence(
            comparison_id="ab_inc",
            reported_on="2026-06-05",
            arms=[_arm("arm_01", "ad_1", 50.0, 10, 50)],
            is_valid_comparison=False,
        )
        self.assertEqual(analyze_ab_experiment_statistics(ab_inc, "cost_per_outcome").status, "incomplete")

    def test_video_segment_intelligence_and_non_causality(self) -> None:
        segs = [
            VideoSegmentEvidence(
                segment_report_id="vs_1",
                delivery_id="d1",
                ad_id="ad_v",
                scope_id="s1",
                segment_start_ms=0,
                segment_end_ms=3000,
                timestamp_label="00:00–00:03",
                playbacks_at_start=1000,
                playbacks_at_end=600,
                retention_pct=60.0,
                cta_clicks=10,
                cta_click_rate_pct=1.0,
                reported_on="2026-06-01",
            ),
            VideoSegmentEvidence(
                segment_report_id="vs_2",
                delivery_id="d1",
                ad_id="ad_v",
                scope_id="s1",
                segment_start_ms=3000,
                segment_end_ms=5000,
                timestamp_label="00:03–00:05",
                playbacks_at_start=600,
                playbacks_at_end=500,
                retention_pct=83.33,
                cta_clicks=30,
                cta_click_rate_pct=5.0,
                reported_on="2026-06-01",
            ),
        ]
        summaries = analyze_video_performance(segs)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].peak_cta_timestamp, "00:03–00:05")
        self.assertIn("does not establish conversion causality", summaries[0].note)

    def test_creative_fatigue_detection(self) -> None:
        # Insufficient (<2 deliveries)
        d_one = [DeliveryRecord(delivery_id="d1", scope_id="s1", ad_id="ad_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=20.0)]
        self.assertEqual(detect_creative_fatigue(d_one, "ad_1", "s1").status, "insufficient_evidence")

        # Gradual decline (-20% CTR)
        d_grad = d_one + [DeliveryRecord(delivery_id="d2", scope_id="s1", ad_id="ad_1", delivery_date="2026-06-05", impressions=1000, clicks=40, interactions=50, spend_usd=20.0)]
        self.assertEqual(detect_creative_fatigue(d_grad, "ad_1", "s1").status, "gradual_decline")

        # Sudden decline (-50% CTR)
        d_sud = d_one + [DeliveryRecord(delivery_id="d3", scope_id="s1", ad_id="ad_1", delivery_date="2026-06-05", impressions=1000, clicks=25, interactions=30, spend_usd=20.0)]
        self.assertEqual(detect_creative_fatigue(d_sud, "ad_1", "s1").status, "sudden_decline")

    def test_deterministic_agent_integration(self) -> None:
        req = self.store.load_requests(sample=True)[0]
        agent = CampaignAgent(self.store, self.indexer, use_llm=False)
        out1, _, _ = agent.run_case(req)
        out2, _, _ = agent.run_case(req)
        self.assertEqual(out1.model_dump(), out2.model_dump())


if __name__ == "__main__":
    unittest.main()
