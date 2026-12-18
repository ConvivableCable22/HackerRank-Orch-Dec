"""Automated tests for the Phase 3 deterministic data intelligence foundation."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import SAMPLE_OUTPUT_CSV
from data_loader import ReadOnlyDataStore, classify_report_status
from experiment_analyzer import build_evidence_packet
from metrics import calculate_primary_metric, calculate_secondary_metric


class TestDeterministicFoundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = ReadOnlyDataStore()

    def test_all_eight_databases_accessible(self) -> None:
        counts = self.store.verify_databases()
        self.assertEqual(len(counts), 8)
        for name, cnt in counts.items():
            self.assertGreater(cnt, 0, f"Database {name} should be non-empty")

    def test_csv_loading(self) -> None:
        scored = self.store.load_requests(sample=False)
        sample = self.store.load_requests(sample=True)
        self.assertEqual(len(scored), 500)
        self.assertEqual(len(sample), 37)

    def test_all_30_campaign_briefs_loaded(self) -> None:
        briefs = self.store.load_all_campaign_briefs()
        self.assertEqual(len(briefs), 30)

    def test_all_221_ads_and_media_resolution(self) -> None:
        ads = self.store.get_all_ads()
        self.assertEqual(len(ads), 221)
        multi_image_ads = [a for a in ads if len(a.media_paths) > 1]
        self.assertEqual(len(multi_image_ads), 6)
        for a in ads:
            self.assertEqual(
                len(a.missing_media_paths),
                0,
                f"Ad {a.ad_id} has missing media: {a.missing_media_paths}",
            )

    def test_temporal_status_classification(self) -> None:
        # Future reported_on -> unavailable
        st, _ = classify_report_status(10, "2026-06-10", None, "2026-06-05")
        self.assertEqual(st, "unavailable")
        # Future settles_on -> pending
        st, _ = classify_report_status(None, "2026-06-05", "2026-06-08", "2026-06-05", denominator=28)
        self.assertEqual(st, "pending")
        # Measured zero -> confirmed
        st, _ = classify_report_status(0, "2026-06-08", None, "2026-06-08", denominator=28)
        self.assertEqual(st, "confirmed")
        # Zero denominator -> unavailable
        st, _ = classify_report_status(0, "2026-06-08", None, "2026-06-08", denominator=0)
        self.assertEqual(st, "unavailable")

    def test_ad_limits_effective_date_selection(self) -> None:
        # scope_1006 / ad_117 has limits on 2026-07-09, 2026-07-14, and 2026-07-19
        lim_early = self.store.get_effective_ad_limits(["scope_1006"], "2026-07-14")
        self.assertEqual(lim_early[("scope_1006", "ad_117")].limit_id, "ad-limit_419")
        lim_late = self.store.get_effective_ad_limits(["scope_1006"], "2026-07-20")
        self.assertEqual(lim_late[("scope_1006", "ad_117")].limit_id, "ad-limit_420")

    def test_outcome_report_snapshot_deduplication(self) -> None:
        # delivery_1000 has outcome-report_2056 (140 on 2026-08-20) replaced by outcome-report_2059 (70 on 2026-08-28)
        snaps = self.store.get_latest_outcome_reports(["delivery_1000"], "2026-08-30")
        target = [s for s in snaps if s["event"] == "verified_first_sandbox_campaign_published"]
        self.assertEqual(len(target), 1)
        self.assertEqual(target[0]["report_id"], "outcome-report_2059")
        self.assertEqual(target[0]["count"], 70)

    def test_secondary_operators_and_measured_zero(self) -> None:
        sec_le = calculate_secondary_metric("rate", 0, 25, "confirmed", "<=", 10.0)
        self.assertEqual(sec_le.value, 0.0)
        self.assertTrue(sec_le.meets_limit)

        sec_ge_exact = calculate_secondary_metric("rate", 92, 100, "confirmed", ">=", 92.0)
        self.assertEqual(sec_ge_exact.value, 92.0)
        self.assertTrue(sec_ge_exact.meets_limit)

        sec_ge_fail = calculate_secondary_metric("rate", 90, 100, "confirmed", ">=", 92.0)
        self.assertFalse(sec_ge_fail.meets_limit)

    def test_all_37_sample_requests_and_regression_metrics(self) -> None:
        sample_reqs = self.store.load_requests(sample=True)
        with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8") as f:
            expected_by_case = {r["case_id"]: r for r in csv.DictReader(f)}

        checked_metrics = 0
        mismatches: list[str] = []

        for req in sample_reqs:
            packet = build_evidence_packet(self.store, req)
            self.assertEqual(packet.request.case_id, req.case_id)
            self.assertGreater(len(packet.evidence_refs), 0)

            perf_map = {(p.ad_id, p.scope_id): p for p in packet.ad_scope_performances}
            exp_dms = json.loads(expected_by_case[req.case_id]["decision_metrics_json"])
            for dm in exp_dms:
                key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
                if key not in perf_map:
                    continue
                p = perf_map[key]
                exp_prim = dm["primary"]
                exp_sec = dm["secondary"]

                if exp_prim["status"] == "confirmed" and p.primary_metric.status == "confirmed":
                    checked_metrics += 1
                    if round(float(p.primary_metric.value), 2) != round(float(exp_prim["value"]), 2):
                        mismatches.append(
                            f"{req.case_id} {key} primary: got {p.primary_metric.value} vs {exp_prim['value']}"
                        )
                if exp_sec["status"] == "confirmed" and p.secondary_metric.status == "confirmed":
                    checked_metrics += 1
                    if round(float(p.secondary_metric.value), 2) != round(float(exp_sec["value"]), 2):
                        mismatches.append(
                            f"{req.case_id} {key} secondary: got {p.secondary_metric.value} vs {exp_sec['value']}"
                        )
                    if p.secondary_metric.meets_limit != exp_sec["meets_limit"]:
                        mismatches.append(
                            f"{req.case_id} {key} meets_limit: got {p.secondary_metric.meets_limit} vs {exp_sec['meets_limit']}"
                        )

        self.assertGreater(checked_metrics, 100)
        self.assertEqual(mismatches, [], f"Metric mismatches found: {mismatches[:5]}")


if __name__ == "__main__":
    unittest.main()
