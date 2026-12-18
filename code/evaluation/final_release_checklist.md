# Final Release Gate Checklist — HackerRank Orchestrate December 2026

## 1. Verified Checks

- **Branch-and-bound solver audit (`code/optimizer.py`):**
  - Caught and fixed multi-block `cost_per_outcome` guard (`if max_b == 1 or len(feasible_blocks) > 25 or req.objective == "cost_per_outcome":`) so `_dfs` only runs on additive objectives (`max_confirmed_outcomes`, `net_value`) where `suffix_pos[idx]` is a valid admissible upper bound.
  - Recursion depth is bounded by `len(feasible_blocks) <= 25`; fallback to greedy sorting is enforced for `len(feasible_blocks) > 25`, `max_b == 1`, or `cost_per_outcome`.
  - Respects `budget_usd`, `ad_limits`, `scope_max_map`, `remaining_capacity`, and `secondary` constraints.
- **Automated Regression & Adversarial Suite:** 41 unit/hardening tests (`code/tests`) + 6 adversarial tests (`code/evaluation/adversarial_tests.py`) = **47 / 47 PASS** (`36 / 37` sample allocation matches; `case_22` differs legitimately due to posterior LCB).
- **500-Case Pipeline & Independent Evaluator:** `python code/main.py` + `python code/evaluation/main.py` → **PASS=500, WARN=0, FAIL=0**, external API cost **\$0.0000**.
- **Clean-Environment & Temporal Integrity:** Verified in Phase 10 (`Clean-env match: True`, `7,032` records temporally audited with `0` violations, counterfactual 6-table future mutation `passed=True`).

## 2. Final Artifacts (Repository Root)

- `output.csv`
- `code.zip`
- `chat_transcript.zip`

## 3. Remaining Limitations & Unresolved Risks

- Continuous marginal water-filling assumes separable concave response curves within each `(ad_id, scope_id)`.
- 2,090 / 2,100 `(ad_id, scope_id)` pairs in the dataset have `delivery_count == 1`; multi-band diminishing returns apply primarily to multi-band/synthetic inputs.
- `OPENROUTER_API_KEY` in this environment returned `401 Unauthorized`; default execution uses deterministic mode (\$0.00 API cost).
- `chat_transcript.zip` is packaged prior to the very final assistant response closing; per `agent_trace_instructions.md`, users may optionally re-export `agent-trace.zip` after closing the session if desired.
