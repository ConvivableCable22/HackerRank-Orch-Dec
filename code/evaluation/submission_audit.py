"""Independent submission CSV, ZIP, determinism, and memory/runtime audit."""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import FINAL_OUTPUT_CSV, REPO_ROOT
from data_loader import ReadOnlyDataStore
from media_indexer import MediaIndexer
from output_writer import OUTPUT_HEADER

_SECRET_RE = re.compile(r"(sk-or-v1-[A-Za-z0-9]{10,}|sk-ant-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z\-_]{20,})")


def audit_output_csv(csv_path: Path = FINAL_OUTPUT_CSV) -> dict[str, object]:
    store = ReadOnlyDataStore()
    expected_ids = [r.case_id for r in store.load_requests(sample=False)]

    raw_bytes = csv_path.read_bytes()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    got_ids = [r[0] for r in rows]
    nan_inf = sum(1 for r in rows for c in r if "NaN" in c or "Infinity" in c)
    json_ok = True
    for r in rows:
        for idx in (1, 3, 4, 5, 6):
            val = json.loads(r[idx])
            if not isinstance(val, list):
                json_ok = False

    return {
        "exists": csv_path.exists(),
        "size_bytes": csv_path.stat().st_size,
        "header_exact": header == OUTPUT_HEADER,
        "row_count": len(rows),
        "unique_case_ids": len(set(got_ids)),
        "matches_expected_order": got_ids == expected_ids,
        "lf_only": raw_bytes.count(b"\r\n") == 0,
        "json_valid": json_ok,
        "nan_inf_count": nan_inf,
    }


def audit_zip_archive(zip_path: Path) -> dict[str, object]:
    if not zip_path.exists():
        return {"exists": False}
    with zipfile.ZipFile(zip_path) as zf:
        corrupt = zf.testzip()
        names = zf.namelist()
        secret_hits = []
        for n in names:
            if n.endswith((".py", ".md", ".txt", ".json", ".jsonl")):
                txt = zf.read(n).decode("utf-8", errors="replace")
                if _SECRET_RE.search(txt):
                    secret_hits.append(n)
    return {
        "exists": True,
        "size_bytes": zip_path.stat().st_size,
        "corrupt_member": corrupt,
        "file_count": len(names),
        "secret_hits": secret_hits,
    }


def audit_determinism_and_memory(num_cases: int = 50) -> dict[str, object]:
    store = ReadOnlyDataStore()
    indexer = MediaIndexer()
    agent = CampaignAgent(store, indexer, use_llm=False)
    reqs = store.load_requests(sample=False)[:num_cases]

    tracemalloc.start()
    t0 = time.perf_counter()
    run1 = [agent.run_case(r)[0].model_dump() for r in reqs]
    elapsed = round(time.perf_counter() - t0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    run2 = [agent.run_case(r)[0].model_dump() for r in reqs]
    return {
        "cases_tested": num_cases,
        "deterministic_identical": run1 == run2,
        "runtime_sec": elapsed,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
    }
