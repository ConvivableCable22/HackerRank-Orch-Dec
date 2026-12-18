# Phase 9 — Independent Decision-Quality & Adversarial Validation Report

## Section A: System Reliability
- **Automated unit/regression/creative tests (`code/tests`):** 38/38 PASS
- **Adversarial tests (`code/evaluation/adversarial_tests.py`):** 6/6 PASS
- **Deterministic reproducibility (50 cases):** True
- **CSV Audit:** header_exact=True, rows=500, unique_ids=500, lf_only=True, json_valid=True, nan_inf=0

## Section B: Business Decision Quality (500 Scored Requests)

| Strategy | Allocated ($) | Util (%) | Agg CPO ($) | Net Value ($) | Max-Out Outcomes | Violations | Avg HHI | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal Allocation | $61,258.50 | 87.34% | $5.8575 | $23,676.08 | 619.8 | 0 | 0.5741 | 0.011s |
| Random Feasible (seed=42) | $61,595.00 | 87.82% | $6.0411 | $23,394.71 | 611.0 | 0 | 0.8380 | 0.016s |
| Phase 6 Marginal (LCB=False) | $63,619.00 | 90.71% | $5.1176 | $25,166.63 | 626.9 | 0 | 0.9110 | 0.159s |
| Phase 7/8 Confidence-Aware (LCB=True) | $63,619.00 | 90.71% | $5.1176 | $25,166.63 | 626.9 | 0 | 0.9110 | 0.196s |

## Section C: Statistical Reliability & Temporal Integrity
- **Temporal Leakage Audit (500 scored requests):** {'requests_checked': 500, 'records_checked': 7032, 'violations': 0, 'passed': True}
- **Counterfactual Future-Mutation Invariance (10 cases):** passed=True

### Wilson 95% CI Empirical Coverage (400 Monte Carlo trials/cell, seed=123)

| True p | n | Empirical Coverage (%) |
| ---: | ---: | ---: |
| 0.05 | 10 | 91.25% |
| 0.05 | 50 | 95.25% |
| 0.05 | 250 | 95.50% |
| 0.20 | 10 | 95.50% |
| 0.20 | 50 | 94.50% |
| 0.20 | 250 | 95.50% |
| 0.50 | 10 | 99.00% |
| 0.50 | 50 | 96.00% |
| 0.50 | 250 | 96.00% |

## Section D: Creative Intelligence
- Verified via `test_creative_intelligence.py` (6/6 PASS) and `output.csv` (85/500 creative recommendations, 104/500 comparisons, 0 invalid citations).

## Section E: Generalization & Synthetic Oracle Benchmarks

| Scenario | Passed | Agent Value | Baseline Value | Oracle Value | Detail |
| --- | :---: | ---: | ---: | ---: | --- |
| A. Diminishing Returns (Oracle=245) | True | 245.0 | 210.0 | 245.0 | Marginal water-filling matched ground-truth oracle (245 vs 210 naive avg). |
| B. Small-Sample Trap (2/2 vs 200/250) | True | 80.0 | 25.0 | 80.0 | Phase 7 picked ad_rel (reliable); Phase 6 picked ad_tiny (lucky). |
| C. Cold-Start Conservative Unallocated | True | 100.0 | 100.0 | 100.0 | Unsupported cold-start ad left $100 unallocated. |
| D. Secondary Constraint Conflict | True | 20.0 | 0.0 | 20.0 | Rejected failing ad_cheap_bad; funded ad_safe_ok. |

## Section F: Engineering & Resource Footprint
- **50-case benchmark runtime:** 0.866s, **Peak traced memory:** 0.54 MB
- **External API cost (default deterministic mode):** $0.0000

## Section G: Remaining Weaknesses
- 2,090/2,100 real `(ad_id, scope_id)` pairs have `delivery_count == 1`, so multi-band diminishing returns activate mainly on multi-band/synthetic data.
- `OPENROUTER_API_KEY` in the sandbox returned `401 Unauthorized`, so VLM visual enrichment is unverified live and defaults to deterministic metadata.
