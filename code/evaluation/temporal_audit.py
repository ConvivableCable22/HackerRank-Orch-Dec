"""Temporal integrity and counterfactual future-data leakage audit."""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import DB_PATHS
from data_loader import ReadOnlyDataStore
from experiment_analyzer import build_evidence_packet
from media_indexer import MediaIndexer


def run_temporal_leakage_audit(sample: bool = False) -> dict[str, int | bool]:
    """Audit all requests for any post-as_of data leakage."""
    store = ReadOnlyDataStore()
    reqs = store.load_requests(sample=sample)
    violations = 0
    checked_records = 0

    for req in reqs:
        pkt = build_evidence_packet(store, req)
        for p in pkt.ad_scope_performances:
            for d_date in p.delivery_dates:
                checked_records += 1
                if d_date > req.as_of:
                    violations += 1
            for o in p.outcome_snapshots:
                checked_records += 1
                if o.reported_on > req.as_of:
                    violations += 1
                if o.status == "confirmed" and o.settles_on and o.settles_on > req.as_of:
                    violations += 1
            for s in p.secondary_snapshots:
                checked_records += 1
                if s.reported_on > req.as_of:
                    violations += 1
                if s.status == "confirmed" and s.settles_on and s.settles_on > req.as_of:
                    violations += 1
            if p.effective_ad_limit:
                checked_records += 1
                if p.effective_ad_limit.reported_on > req.as_of or p.effective_ad_limit.effective_on > req.as_of:
                    violations += 1
        for ab in pkt.completed_ab_tests:
            checked_records += 1
            if ab.reported_on > req.as_of:
                violations += 1
        for vs in pkt.video_segments:
            checked_records += 1
            if vs.reported_on > req.as_of:
                violations += 1

    return {"requests_checked": len(reqs), "records_checked": checked_records, "violations": violations, "passed": violations == 0}


def run_counterfactual_future_mutation_test(num_cases: int = 10) -> bool:
    """Mutate records strictly after as_of in a temp DB copy and assert identical agent outputs."""
    orig_store = ReadOnlyDataStore()
    reqs = orig_store.load_requests(sample=True)[:num_cases]
    indexer = MediaIndexer()
    orig_agent = CampaignAgent(orig_store, indexer, use_llm=False)
    orig_outputs = [orig_agent.run_case(r)[0].model_dump() for r in reqs]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        temp_dbs: dict[str, Path] = {}
        for k, src in DB_PATHS.items():
            dst = tmp_dir / src.name
            shutil.copy2(src, dst)
            temp_dbs[k] = dst

        # Inject future records (as_of + 5 days) for each test request
        for idx, r in enumerate(reqs):
            future_date = (date.fromisoformat(r.as_of) + timedelta(days=5)).isoformat()
            scopes = orig_store.get_case_scopes(r.case_id)
            ads = orig_store.get_ads_for_campaign(r.campaign_id)
            if not scopes or not ads:
                continue
            sid = scopes[0].scope_id
            aid = ads[0].ad_id
            did = f"future_del_{idx}"

            with closing(sqlite3.connect(temp_dbs["delivery_report"])) as c:
                c.execute(
                    "INSERT INTO delivery_report VALUES (?, ?, ?, 99999, 9999, 9999, 9999, 1.0, ?)",
                    (did, sid, future_date, aid),
                )
                c.commit()
            with closing(sqlite3.connect(temp_dbs["outcome_reports"])) as c:
                c.execute(
                    "INSERT INTO outcome_reports VALUES (?, ?, ?, 'outcome', 9999, ?, NULL, NULL)",
                    (f"future_out_{idx}", did, r.success_event, future_date),
                )
                c.commit()
            with closing(sqlite3.connect(temp_dbs["ad_limits"])) as c:
                c.execute(
                    "INSERT INTO ad_limits VALUES (?, ?, ?, 9999.0, 9999, ?, ?, 'Future limit')",
                    (f"future_lim_{idx}", sid, aid, future_date, future_date),
                )
                c.commit()
            with closing(sqlite3.connect(temp_dbs["secondary_reports"])) as c:
                c.execute(
                    "INSERT INTO secondary_reports VALUES (?, ?, ?, 0, 100, 7, ?, NULL)",
                    (f"future_sec_{idx}", did, r.secondary_metric, future_date),
                )
                c.commit()
            with closing(sqlite3.connect(temp_dbs["ab_tests"])) as c:
                c.execute(
                    "INSERT INTO ab_tests VALUES (?, 'arm_01', ?, 'rand', 'future', 'fixed', ?)",
                    (f"future_ab_{idx}", did, future_date),
                )
                c.commit()
            with closing(sqlite3.connect(temp_dbs["video_segment_metrics"])) as c:
                c.execute(
                    "INSERT INTO video_segment_metrics VALUES (?, ?, 0, 3000, 500, 450, 99, ?)",
                    (f"future_vs_{idx}", did, future_date),
                )
                c.commit()

        mut_store = ReadOnlyDataStore(db_paths=temp_dbs)
        mut_agent = CampaignAgent(mut_store, indexer, use_llm=False)
        mut_outputs = [mut_agent.run_case(r)[0].model_dump() for r in reqs]
        mut_store.close()
        orig_store.close()

        return orig_outputs == mut_outputs
