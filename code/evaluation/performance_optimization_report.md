# Performance Optimization Report — HackerRank Orchestrate

## 1. Runtime & Memory Comparison (500 Scored Requests)

| Metric | Before (Frozen Baseline) | After (Optimized) | Improvement |
| --- | ---: | ---: | ---: |
| **Wall-clock `python code/main.py`** | 7.82s | 1.71s | **-78.1% (4.57x faster)** |
| **Profiled / `tracemalloc` runtime** | 14.974s | 4.71s | **-68.5%** |
| **Per-request average (`main.py`)** | 15.64 ms | 3.42 ms | **-78.1%** |
| **Peak traced memory** | 8.71 MB | 9.18 MB | Minimal footprint |
| **External API cost** | $0.0000 | $0.0000 | Unchanged |

## 2. Identified Bottlenecks (via `cProfile`)

1. **Repeated `Path.exists()` filesystem checks (`12,497` calls, `3.45s`):** `get_ads_for_campaign` re-queried `ads.sqlite` 500 times and re-checked media file existence on disk on every request.
2. **Repeated SQLite open/close (`4,299` `sqlite3.connect` calls, `2.40s` + `2.67s` execute):** Every query opened and closed a fresh SQLite connection.
3. **Unnecessary Pydantic `model_copy(deep=True)` (`2,074` calls, `1.44s`):** Deep-copied nested snapshot lists in `optimizer.py` and `validator.py` even when immutable.

## 3. Changes Made (100% Temporally Invariant)

- [code/data_loader.py](file:///c:/Users/arnav/OneDrive/Desktop/Projects/Competitions/hackerrank-orchestrate-december26/code/data_loader.py): Added persistent read-only SQLite connection pool (`_conns`, `close()`) and static `ads_by_campaign` cache (no `as_of` dependency).
- [code/agent.py](file:///c:/Users/arnav/OneDrive/Desktop/Projects/Competitions/hackerrank-orchestrate-december26/code/agent.py): Cached static `CreativeAssetAnalysis` per `ad_id` on `CampaignAgent`.
- [code/optimizer.py](file:///c:/Users/arnav/OneDrive/Desktop/Projects/Competitions/hackerrank-orchestrate-december26/code/optimizer.py) & [code/validator.py](file:///c:/Users/arnav/OneDrive/Desktop/Projects/Competitions/hackerrank-orchestrate-december26/code/validator.py): Replaced `model_copy(deep=True)` with `model_copy(deep=False)` and shallow list copies where mutated.

## 4. Correctness & Regression Verification

- **Output equivalence:** **Byte-for-byte identical `output.csv`** (`orig_bytes == new_bytes` -> `True`).
- **Automated tests:** 41 / 41 unit/hardening + 6 / 6 adversarial = **47 / 47 PASS**.
- **Independent evaluator (`code/evaluation/main.py`):** **PASS=500, WARN=0, FAIL=0**.
- **Temporal & counterfactual audits:** **0** violations across 7,032 records; 6-table future mutation test **`passed=True`**.

## 5. Remaining Bottlenecks

- Remaining ~1.71s is dominated by per-request SQLite `WHERE IN (...)` queries across `outcome_reports`, `secondary_reports`, `delivery_report`, and `ad_limits` (already fast and memory-safe).
