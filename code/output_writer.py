"""Strict UTF-8 LF CSV writer for output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from schemas import CaseOutputRecord

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _compact_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _format_num(val: float | int) -> str:
    r = round(float(val), 2)
    return str(int(r)) if r == int(r) else str(r)


def write_output_csv(records: list[CaseOutputRecord], out_path: Path) -> Path:
    """Write validated CaseOutputRecord rows to CSV in exact contract format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_HEADER)
        for rec in records:
            writer.writerow(
                [
                    rec.case_id,
                    _compact_json([a.model_dump() for a in rec.allocations_json]),
                    _format_num(rec.unallocated_budget_usd),
                    _compact_json(rec.decision_metrics_json),
                    _compact_json([c.model_dump(exclude_none=True) for c in rec.creative_recommendations_json]),
                    _compact_json([c.model_dump(exclude_none=True) for c in rec.comparisons_json]),
                    _compact_json([e.model_dump() for e in rec.evidence_refs_json]),
                    rec.rationale.replace("\r\n", " ").replace("\n", " ").strip(),
                ]
            )
    return out_path
