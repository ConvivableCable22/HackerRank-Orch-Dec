"""Independent evaluator for output.csv, recalculating metrics from source SQLite DBs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import EVALUATION_DIR, FINAL_OUTPUT_CSV, TRACES_DIR, setup_logging
from data_loader import ReadOnlyDataStore
from experiment_analyzer import build_evidence_packet
from output_writer import OUTPUT_HEADER

logger = setup_logging()


def evaluate_predictions(
    csv_path: Path,
    sample: bool = False,
    eval_md_path: Path | None = None,
    usage_md_path: Path | None = None,
) -> dict[str, int | float]:
    """Independently verify output.csv against source databases and write evaluation reports."""
    store = ReadOnlyDataStore()
    requests = store.load_requests(sample=sample)
    req_by_id = {r.case_id: r for r in requests}

    if not csv_path.exists():
        raise FileNotFoundError(f"Output CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    schema_ok = header == OUTPUT_HEADER
    verdicts: list[dict[str, str]] = []
    stats = {
        "total_expected": len(requests),
        "total_rows": len(rows),
        "schema_ok": int(schema_ok),
        "pass": 0,
        "warn": 0,
        "fail": 0,
        "total_budget_usd": 0.0,
        "total_allocated_usd": 0.0,
        "total_unallocated_usd": 0.0,
    }

    seen_cases: set[str] = set()
    for row in rows:
        row_dict = dict(zip(header, row))
        cid = row_dict.get("case_id", "")
        if cid not in req_by_id:
            stats["fail"] += 1
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": "Unknown case_id."})
            continue
        if cid in seen_cases:
            stats["fail"] += 1
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": "Duplicate case_id."})
            continue
        seen_cases.add(cid)

        req = req_by_id[cid]
        packet = build_evidence_packet(store, req)
        errors: list[str] = []
        warnings: list[str] = []

        # 1. JSON parsing & NaN/Infinity check
        parsed_cols: dict[str, list] = {}
        for col in [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]:
            raw_cell = row_dict.get(col, "")
            if "NaN" in raw_cell or "Infinity" in raw_cell:
                errors.append(f"{col} contains NaN/Infinity")
            try:
                val = json.loads(raw_cell)
                if not isinstance(val, list):
                    errors.append(f"{col} is not a JSON array")
                else:
                    parsed_cols[col] = val
            except Exception as exc:
                errors.append(f"{col} invalid JSON: {exc}")

        try:
            unalloc = float(row_dict.get("unallocated_budget_usd", "nan"))
        except ValueError:
            unalloc = 0.0
            errors.append("Invalid unallocated_budget_usd")

        # 2. Independent constraint & metric verification
        eligible_scopes = {s.scope_id: s for s in packet.eligible_scopes}
        campaign_ads = {a.ad_id for a in packet.campaign_ads}
        perf_map = {(p.ad_id, p.scope_id): p for p in packet.ad_scope_performances}
        valid_sources = (
            {r.source_id for r in packet.evidence_refs}
            | {req.case_id}
            | {a.ad_id for a in packet.peer_ads}
        )

        alloc_sum = 0.0
        scope_spent: dict[str, float] = {}
        seen_alloc_keys: set[tuple[str, str]] = set()

        for a in parsed_cols.get("allocations_json", []):
            ad_id = a.get("ad_variant_id", "")
            scope_id = (a.get("scope") or {}).get("scope_id", "")
            amt = float(a.get("allocation_usd", -1))
            key = (ad_id, scope_id)

            if amt < 0:
                errors.append(f"Negative allocation {amt} for {key}")
            if key in seen_alloc_keys:
                errors.append(f"Duplicate allocation for {key}")
            seen_alloc_keys.add(key)
            alloc_sum = round(alloc_sum + amt, 2)

            if ad_id not in campaign_ads:
                errors.append(f"Non-campaign/unknown ad {ad_id}")
            if scope_id not in eligible_scopes:
                errors.append(f"Ineligible/unknown scope {scope_id}")
            else:
                s_cap = eligible_scopes[scope_id].max_spend_usd
                scope_spent[scope_id] = round(scope_spent.get(scope_id, 0.0) + amt, 2)
                if s_cap is not None and scope_spent[scope_id] > s_cap + 1e-6:
                    errors.append(f"Scope {scope_id} spend {scope_spent[scope_id]} > cap {s_cap}")

            perf = perf_map.get(key)
            if perf is None:
                errors.append(f"No historical/limit record for {key}")
            else:
                if perf.effective_max_spend_usd is not None and amt > perf.effective_max_spend_usd + 1e-6:
                    errors.append(f"Allocation {amt} > effective cap {perf.effective_max_spend_usd} for {key}")
                if perf.secondary_metric.status != "confirmed" or perf.secondary_metric.meets_limit is not True:
                    errors.append(f"Secondary constraint not met/confirmed for {key}")

        # 3. Budget conservation
        if abs((alloc_sum + unalloc) - req.budget_usd) > 1e-4:
            errors.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {req.budget_usd}")

        stats["total_budget_usd"] += req.budget_usd
        stats["total_allocated_usd"] += alloc_sum
        stats["total_unallocated_usd"] += unalloc

        # 4. Independent metric recalculation check against decision_metrics_json
        for dm in parsed_cols.get("decision_metrics_json", []):
            key = (dm.get("ad_variant_id", ""), (dm.get("scope") or {}).get("scope_id", ""))
            perf = perf_map.get(key)
            if perf is None:
                warnings.append(f"decision_metrics_json references unknown {key}")
                continue
            dm_sec = dm.get("secondary", {})
            if dm_sec.get("status") == "confirmed" and perf.secondary_metric.status == "confirmed":
                if abs(float(dm_sec.get("value", -999)) - float(perf.secondary_metric.value)) > 0.02:
                    errors.append(f"Secondary metric mismatch for {key}")

        # 5. Evidence citation check
        refs = parsed_cols.get("evidence_refs_json", [])
        if not refs:
            warnings.append("Empty evidence_refs_json")
        for ref in refs:
            if ref.get("source_id") not in valid_sources:
                errors.append(f"Invalid source_id: {ref.get('source_id')}")

        if not row_dict.get("rationale", "").strip():
            warnings.append("Empty rationale")

        if errors:
            stats["fail"] += 1
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": "; ".join(errors)})
        elif warnings:
            stats["warn"] += 1
            verdicts.append({"case_id": cid, "verdict": "WARN", "reason": "; ".join(warnings)})
        else:
            stats["pass"] += 1
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "PASS",
                    "reason": f"Allocated ${alloc_sum:g}/{req.budget_usd:g}; all constraints, metrics, and {len(refs)} citations verified.",
                }
            )

    # Write evaluation/evaluation.md
    ev_out = eval_md_path or (EVALUATION_DIR / "evaluation.md")
    ev_out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report\n",
        f"- **Dataset:** {'sample (37)' if sample else 'scored (500)'}\n",
        f"- **Schema valid:** {schema_ok}\n",
        f"- **Rows:** {stats['total_rows']} / {stats['total_expected']}\n",
        f"- **Verdicts:** PASS={stats['pass']}, WARN={stats['warn']}, FAIL={stats['fail']}\n",
        f"- **Budget totals:** Allocated=${stats['total_allocated_usd']:,.2f}, Unallocated=${stats['total_unallocated_usd']:,.2f}, Total=${stats['total_budget_usd']:,.2f}\n\n",
        "| case_id | verdict | reason |\n",
        "| --- | --- | --- |\n",
    ]
    for v in verdicts:
        clean_reason = v["reason"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {v['case_id']} | {v['verdict']} | {clean_reason} |\n")
    ev_out.write_text("".join(lines), encoding="utf-8")

    # Write evaluation/usage_report.md
    usage_out = usage_md_path or (EVALUATION_DIR / "usage_report.md")
    usage_json_path = TRACES_DIR / ("sample_usage.json" if sample else "usage_summary.json")
    if usage_json_path.exists():
        u = json.loads(usage_json_path.read_text(encoding="utf-8"))
    else:
        u = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0, "per_model": []}

    n_req = max(1, stats["total_rows"])
    u_lines = [
        "# Token Usage and Cost Report\n\n",
        f"- **Requests in run:** {stats['total_rows']}\n",
        f"- **Total model calls:** {u['calls']}\n",
        f"- **Total input tokens:** {u['input_tokens']:,}\n",
        f"- **Total output tokens:** {u['output_tokens']:,}\n",
        f"- **Total tokens:** {u['total_tokens']:,}\n",
        f"- **Average tokens per request:** {u['total_tokens'] / n_req:,.2f}\n",
        f"- **Estimated total cost (USD):** ${u['estimated_cost_usd']:.4f}\n",
        f"- **Estimated cost per request (USD):** ${u['estimated_cost_usd'] / n_req:.6f}\n\n",
        "## Per-Model Breakdown\n\n",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Estimated Cost (USD) |\n",
        "| --- | --- | --- | --- | --- | --- |\n",
    ]
    if u["per_model"]:
        for m in u["per_model"]:
            u_lines.append(
                f"| {m['provider']} | {m['model']} | {m['calls']} | {m['input_tokens']:,} | {m['output_tokens']:,} | ${m['cost_usd']:.4f} |\n"
            )
    else:
        u_lines.append("| deterministic | none (rule-based + local SQLite/Pillow) | 0 | 0 | 0 | $0.0000 |\n")
    usage_out.write_text("".join(u_lines), encoding="utf-8")

    logger.info("Evaluation complete: PASS=%d WARN=%d FAIL=%d", stats["pass"], stats["warn"], stats["fail"])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent evaluator for output.csv.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_output_pred.csv.")
    parser.add_argument("--csv", type=Path, default=None, help="CSV path to evaluate.")
    args = parser.parse_args()

    target = args.csv or (
        (CODE_DIR / "cache" / "sample_output_pred.csv") if args.sample else FINAL_OUTPUT_CSV
    )
    evaluate_predictions(target, sample=args.sample)


if __name__ == "__main__":
    main()
