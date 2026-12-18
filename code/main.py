"""CLI entry point for running the HackerRank Orchestrate December 2026 agent."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import CACHE_DIR, FINAL_OUTPUT_CSV, TRACES_DIR, setup_logging
from data_loader import ReadOnlyDataStore
from llm_client import LLMClient
from media_indexer import MediaIndexer
from output_writer import write_output_csv
from validator import validate_and_repair

logger = setup_logging()


def run_pipeline(
    sample: bool = False,
    use_llm: bool = False,
    use_vlm: bool = False,
    out_path: Path | None = None,
) -> tuple[Path, dict[str, int]]:
    t0 = time.perf_counter()
    store = ReadOnlyDataStore()
    llm = LLMClient()
    indexer = MediaIndexer(llm_client=llm)

    logger.info("Indexing creative media catalog (use_vlm=%s)...", use_vlm)
    indexer.index_all(store, use_vlm=use_vlm)

    requests = store.load_requests(sample=sample)
    agent = CampaignAgent(store=store, media_indexer=indexer, llm_client=llm, use_llm=use_llm)

    target_csv = out_path or (
        (CACHE_DIR / "sample_output_pred.csv") if sample else FINAL_OUTPUT_CSV
    )
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = TRACES_DIR / ("sample_traces.jsonl" if sample else "scored_traces.jsonl")

    records = []
    stats = {"total": len(requests), "valid": 0, "repaired": 0}

    with trace_file.open("w", encoding="utf-8", newline="\n") as tf:
        for idx, req in enumerate(requests, start=1):
            output, packet, opt = agent.run_case(req)
            val = validate_and_repair(output, packet)
            assert val.record is not None
            if val.is_valid:
                stats["valid"] += 1
            else:
                stats["repaired"] += 1
                logger.warning("Repaired %s: %s", req.case_id, val.repairs)

            records.append(val.record)
            tf.write(
                json.dumps(
                    {
                        "case_id": req.case_id,
                        "campaign_id": req.campaign_id,
                        "objective": req.objective,
                        "allocations": [a.model_dump() for a in val.record.allocations_json],
                        "unallocated_budget_usd": val.record.unallocated_budget_usd,
                        "validation_errors": val.errors,
                        "repairs": val.repairs,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if idx % 100 == 0 or idx == len(requests):
                logger.info("Processed %d/%d requests...", idx, len(requests))

    write_output_csv(records, target_csv)
    llm.save_usage_log("sample_usage.json" if sample else "usage_summary.json")
    elapsed = round(time.perf_counter() - t0, 2)
    logger.info("Completed %d requests in %.2fs -> %s", len(records), elapsed, target_csv)
    return target_csv, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign agent.")
    parser.add_argument("--sample", action="store_true", help="Run on the 37 sample requests.")
    parser.add_argument("--use-llm", action="store_true", help="Enable LLM semantic enrichment.")
    parser.add_argument("--use-vlm", action="store_true", help="Enable VLM indexing for images.")
    parser.add_argument("--out", type=Path, default=None, help="Override output CSV path.")
    args = parser.parse_args()

    run_pipeline(
        sample=args.sample,
        use_llm=args.use_llm,
        use_vlm=args.use_vlm,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
