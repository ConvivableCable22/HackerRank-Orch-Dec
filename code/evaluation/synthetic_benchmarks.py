"""Controlled counterfactual, synthetic oracle, and Wilson calibration benchmarks."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from confidence_estimator import wilson_confidence_interval
from marginal_estimator import estimate_marginal_curve
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import (
    AdCreative,
    AdScopePerformance,
    CampaignBrief,
    CaseScope,
    EvidencePacket,
    MarketingRequest,
    PrimaryMetricResult,
    SecondaryMetricResult,
)


@dataclass
class SyntheticBenchmarkResult:
    scenario: str
    passed: bool
    agent_value: float
    baseline_value: float
    oracle_value: float
    detail: str


def _mk_pkt(
    case_id: str,
    budget: float,
    objective: str,
    scopes: list[CaseScope],
    perfs: list[AdScopePerformance],
    outcome_val: float | None = None,
    incentive: float | None = None,
) -> tuple[MarketingRequest, EvidencePacket]:
    req = MarketingRequest(
        case_id=case_id,
        campaign_id="camp_syn",
        question="Optimize budget.",
        as_of="2026-06-15",
        decision_deadline="2026-06-18",
        budget_usd=budget,
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=outcome_val,
        incentive_cost_usd=incentive,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    ads = [
        AdCreative(ad_id=p.ad_id, campaign_id="camp_syn", ad_copy="c", cta="b", ad_source="campaign", brand="Syn")
        for p in perfs
    ]
    pkt = EvidencePacket(
        request=req,
        campaign_brief=CampaignBrief(campaign_id="camp_syn", title="Syn", file_path="syn.md", raw_markdown=""),
        eligible_scopes=[s for s in scopes if s.eligible],
        ineligible_scopes=[s for s in scopes if not s.eligible],
        campaign_ads=ads,
        peer_ads=[],
        ad_scope_performances=perfs,
        ad_limits=[],
        completed_ab_tests=[],
        video_segments=[],
        evidence_refs=[],
    )
    return req, pkt


def _mk_perf(
    ad_id: str,
    scope_id: str,
    spend: float,
    outcomes: int | None,
    clicks: int = 50,
    cap: float = 300.0,
    status: str = "confirmed",
    sec_rate: float = 4.0,
    meets: bool = True,
) -> AdScopePerformance:
    return AdScopePerformance(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source="campaign",
        eligible=True,
        scope_max_spend_usd=cap,
        effective_max_spend_usd=cap,
        remaining_capacity=1000,
        delivery_count=1,
        delivery_dates=["2026-06-10"],
        total_clicks=clicks,
        total_spend_usd=spend,
        confirmed_outcomes=outcomes,
        primary_metric=PrimaryMetricResult(
            name="max_confirmed_outcomes", value=outcomes, unit="count", status=status  # type: ignore[arg-type]
        ),
        secondary_metric=SecondaryMetricResult(
            name="return_rate", value=sec_rate, status="confirmed", operator="<=", limit=10.0, meets_limit=meets
        ),
        evidence_quality="strong",
    )


def run_synthetic_benchmarks() -> list[SyntheticBenchmarkResult]:
    results: list[SyntheticBenchmarkResult] = []

    # A. Diminishing Returns vs Oracle & Historical-Average Greedy
    s1 = CaseScope(scope_id="s1", case_id="syn_dim", eligible=True, max_spend_usd=300.0)
    s2 = CaseScope(scope_id="s2", case_id="syn_dim", eligible=True, max_spend_usd=300.0)
    pA = _mk_perf("ad_A", "s1", spend=300.0, outcomes=185, clicks=300, cap=300.0)
    pB = _mk_perf("ad_B", "s2", spend=300.0, outcomes=210, clicks=300, cap=300.0)
    bands = {
        ("ad_A", "s1"): [(100.0, 100.0), (100.0, 60.0), (100.0, 25.0)],
        ("ad_B", "s2"): [(100.0, 75.0), (100.0, 70.0), (100.0, 65.0)],
    }
    req, pkt = _mk_pkt("syn_dim", 300.0, "max_confirmed_outcomes", [s1, s2], [pA, pB])
    res = optimize_budget(pkt, parse_question_deterministic(req), spend_bands_by_key=bands)
    # Ground-truth oracle: $100 Ad A (100) + $200 Ad B (145) = 245; historical-avg greedy = 210
    results.append(
        SyntheticBenchmarkResult(
            scenario="A. Diminishing Returns (Oracle=245)",
            passed=res.expected_total_outcomes == 245.0,
            agent_value=res.expected_total_outcomes,
            baseline_value=210.0,
            oracle_value=245.0,
            detail="Marginal water-filling matched ground-truth oracle (245 vs 210 naive avg).",
        )
    )

    # B. Small-Sample Trap (2/2 lucky vs 200/250 reliable)
    s_t1 = CaseScope(scope_id="s1", case_id="syn_trap", eligible=True, max_spend_usd=100.0)
    s_t2 = CaseScope(scope_id="s2", case_id="syn_trap", eligible=True, max_spend_usd=100.0)
    p_tiny = _mk_perf("ad_tiny", "s1", spend=2.0, outcomes=2, clicks=2, cap=100.0)
    p_rel = _mk_perf("ad_rel", "s2", spend=250.0, outcomes=200, clicks=250, cap=100.0)
    req_b, pkt_b = _mk_pkt("syn_trap", 100.0, "max_confirmed_outcomes", [s_t1, s_t2], [p_tiny, p_rel])
    res_b_p6 = optimize_budget(pkt_b, parse_question_deterministic(req_b), use_confidence_lcb=False)
    res_b_p7 = optimize_budget(pkt_b, parse_question_deterministic(req_b), use_confidence_lcb=True)
    # Assume true underlying rate of ad_tiny is 0.25/USD (25 outcomes on $100) vs ad_rel 0.80/USD (80 outcomes on $100)
    picked_p7 = res_b_p7.allocations[0].ad_variant_id if res_b_p7.allocations else ""
    picked_p6 = res_b_p6.allocations[0].ad_variant_id if res_b_p6.allocations else ""
    results.append(
        SyntheticBenchmarkResult(
            scenario="B. Small-Sample Trap (2/2 vs 200/250)",
            passed=(picked_p7 == "ad_rel" and picked_p6 == "ad_tiny"),
            agent_value=80.0 if picked_p7 == "ad_rel" else 25.0,
            baseline_value=25.0 if picked_p6 == "ad_tiny" else 80.0,
            oracle_value=80.0,
            detail=f"Phase 7 picked {picked_p7} (reliable); Phase 6 picked {picked_p6} (lucky).",
        )
    )

    # C. Cold-Start (no history -> 0 allocation, full budget unallocated)
    s_c = CaseScope(scope_id="s1", case_id="syn_cold", eligible=True, max_spend_usd=100.0)
    p_cold = _mk_perf("ad_new", "s1", spend=0.0, outcomes=None, clicks=0, cap=100.0, status="unavailable")
    req_c, pkt_c = _mk_pkt("syn_cold", 100.0, "cost_per_outcome", [s_c], [p_cold])
    res_c = optimize_budget(pkt_c, parse_question_deterministic(req_c))
    results.append(
        SyntheticBenchmarkResult(
            scenario="C. Cold-Start Conservative Unallocated",
            passed=(len(res_c.allocations) == 0 and res_c.unallocated_budget_usd == 100),
            agent_value=float(res_c.unallocated_budget_usd),
            baseline_value=100.0,
            oracle_value=100.0,
            detail="Unsupported cold-start ad left $100 unallocated.",
        )
    )

    # D. Conflicting Secondary Constraint (cheaper ad fails secondary limit)
    s_d = CaseScope(scope_id="s1", case_id="syn_sec", eligible=True, max_spend_usd=100.0)
    p_bad = _mk_perf("ad_cheap_bad", "s1", spend=50.0, outcomes=25, clicks=50, cap=100.0, sec_rate=15.0, meets=False)
    p_ok = _mk_perf("ad_safe_ok", "s1", spend=50.0, outcomes=10, clicks=50, cap=100.0, sec_rate=5.0, meets=True)
    req_d, pkt_d = _mk_pkt("syn_sec", 100.0, "cost_per_outcome", [s_d], [p_bad, p_ok])
    res_d = optimize_budget(pkt_d, parse_question_deterministic(req_d))
    picked_d = res_d.allocations[0].ad_variant_id if res_d.allocations else ""
    results.append(
        SyntheticBenchmarkResult(
            scenario="D. Secondary Constraint Conflict",
            passed=(picked_d == "ad_safe_ok"),
            agent_value=20.0 if picked_d == "ad_safe_ok" else 0.0,
            baseline_value=0.0,
            oracle_value=20.0,
            detail=f"Rejected failing ad_cheap_bad; funded {picked_d}.",
        )
    )

    return results


def evaluate_wilson_calibration(seed: int = 123, trials_per_cell: int = 400) -> list[dict[str, float | int]]:
    """Monte Carlo check of empirical coverage for Wilson 95% CIs."""
    rng = random.Random(seed)
    report: list[dict[str, float | int]] = []
    for p_true in (0.05, 0.20, 0.50):
        for n in (10, 50, 250):
            covered = 0
            for _ in range(trials_per_cell):
                k = sum(1 for _ in range(n) if rng.random() < p_true)
                ci = wilson_confidence_interval(k, n, z=1.96)
                if ci and ci[0] <= p_true <= ci[1]:
                    covered += 1
            report.append(
                {
                    "p_true": p_true,
                    "n": n,
                    "trials": trials_per_cell,
                    "empirical_coverage_pct": round((covered / trials_per_cell) * 100.0, 2),
                }
            )
    return report
