# HackerRank Orchestrate · December 2026 — Solution

## Architecture

This solution implements a **Hybrid Deterministic + Evidence-Driven Marketing Intelligence Pipeline** across 30 client campaigns and 500 scored requests:

1. **Deterministic Data & Temporal Layer (`data_loader.py`, `campaign_tools.py`, `metrics.py`, `performance_analyzer.py`, `experiment_analyzer.py`):**
   - Opens all 8 SQLite databases in strict read-only URI mode (`?mode=ro`) with a persistent connection pool and parameterized queries.
   - Enforces `as_of` cutoffs across `delivery_date`, `reported_on`, `settles_on`, and `effective_on`.
   - Deduplicates cumulative snapshots in `outcome_reports` and `secondary_reports` (latest `reported_on` snapshot per delivery/event or delivery/metric) and selects the latest effective `ad_limits` record per `(scope_id, ad_id)`.
   - Pools A/B test arms (`ab_tests.sqlite`) and video segment engagement (`video_segment_metrics.sqlite`) into a verified `EvidencePacket`.

2. **Creative & Question Intelligence (`media_indexer.py`, `creative_intelligence.py`, `question_parser.py`):**
   - `media_indexer.py`: Indexes all 221 ads (including `\n`-separated multi-image carousels and 88 media files) once into `cache/creative_cache.json`, using Pillow metadata + deterministic copy/CTA/language extraction (and optional VLM enrichment when `--use-vlm` and a valid API key are present).
   - `creative_intelligence.py`: Extracts format, dimensions, quantized dominant colors, offer claims, A/B statistical significance (two-proportion z-test + Wilson 95% CIs), video segment retention/CTA peaks, and scope-specific CTR fatigue, separating creative completeness from campaign effectiveness without causal overclaiming.
   - `question_parser.py`: Extracts per-ad unit values, effective term dates, discrete block booking rules, and test/creative intent flags from `question` text (with optional LLM fallback when `--use-llm` is enabled).

3. **Confidence-Aware Marginal Optimizer & Independent Validator (`confidence_estimator.py`, `marginal_estimator.py`, `optimizer.py`, `agent.py`, `validator.py`):**
   - `confidence_estimator.py`: Computes Wilson 95% CIs, exponential recency decay, consistency factors, and Empirical-Bayes Gamma-Poisson shrinkage with a hierarchical cold-start prior and conservative LCB rate ($\min(\hat{r}_{\text{obs}}, \hat{r}_{\text{Bayes}}) - z_{\text{LCB}} \cdot \text{SE}$).
   - `marginal_estimator.py`: Builds piecewise-linear concave response curves per `(ad_id, scope_id)` using spend-band observations (supporting incremental and cumulative bands) with full iterative PAVA smoothing.
   - `optimizer.py`: Performs confidence-adjusted marginal-segment water-filling across `cost_per_outcome`, `net_value` (stopping when marginal net value $\le 0$), and `max_confirmed_outcomes`, plus an exact branch-and-bound solver for multi-block discrete knapsack under `budget_usd`, `ad_limits`, `remaining_capacity`, **scope-level `case_scopes.max_spend_usd`**, and secondary `<=`/`>=` constraints.
   - Extracts signed per-order contribution terms from `ad_limits.reason` when omitted from `marketing_requests.csv`.
   - `validator.py` independently verifies schema, budget conservation, caps, secondary limits, and `source_id` citations before `output_writer.py` writes `output.csv`.

4. **Independent Evaluation & Hardening (`evaluation/`):**
   - `evaluation/main.py`: Re-reads `output.csv` and independently recalculates metrics and constraints from the source SQLite databases, generating `evaluation/evaluation.md` (500 per-case verdicts) and `evaluation/usage_report.md`.
   - `evaluation/decision_quality.py`, `evaluation/synthetic_benchmarks.py`, `evaluation/temporal_audit.py`, `evaluation/adversarial_tests.py`, and `evaluation/submission_audit.py`: Multi-strategy benchmarks, synthetic oracle checks, 6-table counterfactual temporal leakage audit, adversarial tests, and CSV/ZIP audits.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r code/requirements.txt
```

### Dataset Requirements

Place the official kickoff `dataset/` directory at the repository root (`../dataset` relative to `code/`).

### Environment Variables (Optional for LLM/VLM Enrichment)

- `OPENROUTER_API_KEY`: Optional OpenRouter API key for `--use-llm` / `--use-vlm`.
- `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`: Optional Anthropic-compatible endpoint variables.

Without valid external API credentials, the pipeline runs in **100% deterministic mode** (`temperature=0`, 0 external calls, completely reproducible).

## Commands

### 1. Run Automated & Adversarial Tests (47 tests total)
```bash
python -m unittest discover -s code/tests -v
python -m unittest discover -s code/evaluation -p "*tests.py" -v
```

### 2. Generate `output.csv` (500 scored requests)
```bash
python code/main.py
```
*(Add `--use-llm --use-vlm` if a valid `OPENROUTER_API_KEY` is configured.)*

### 3. Run Independent Evaluator & Generate Reports
```bash
python code/evaluation/main.py
```
This writes `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

## Reproducibility & Nondeterminism

- In default deterministic mode (`python code/main.py`), all outputs are 100% reproducible across runs with zero API cost (~1.7s for 500 requests).
- In `--use-llm` / `--use-vlm` mode, `temperature=0.0` is used, with automatic retry (`tenacity`) and deterministic fallback if any API call fails.
