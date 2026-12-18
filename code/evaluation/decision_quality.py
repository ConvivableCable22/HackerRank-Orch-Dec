"""Independent decision-quality evaluator and multi-strategy benchmark."""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import ReadOnlyDataStore
from experiment_analyzer import build_evidence_packet
from optimizer import optimize_budget
from question_parser import parse_question_deterministic
from schemas import AllocationEntry, EvidencePacket, MarketingRequest


@dataclass
class StrategyMetrics:
    name: str
    cases: int = 0
    total_budget_usd: float = 0.0
    total_allocated_usd: float = 0.0
    utilization_pct: float = 0.0
    cpo_cases: int = 0
    cpo_total_spend: float = 0.0
    cpo_total_outcomes: float = 0.0
    aggregate_cpo: float | None = None
    net_value_cases: int = 0
    total_net_value: float = 0.0
    max_out_cases: int = 0
    max_out_total_outcomes: float = 0.0
    constraint_violations: int = 0
    runtime_sec: float = 0.0
    hhi_concentration_avg: float = 0.0


def evaluate_allocations_independently(
    allocations: list[AllocationEntry],
    packet: EvidencePacket,
    true_curves: dict[tuple[str, str], object] | None = None,
) -> dict[str, float | int | bool | None]:
    """Independently reconstruct spend, outcomes, objective value, and violations from source data."""
    req = packet.request
    eligible_scopes = {s.scope_id: s for s in packet.eligible_scopes}
    campaign_ads = {a.ad_id for a in packet.campaign_ads}
    perf_map = {(p.ad_id, p.scope_id): p for p in packet.ad_scope_performances}

    violations = 0
    alloc_sum = 0.0
    proj_outcomes = 0.0
    proj_net_value = 0.0
    scope_spent: dict[str, float] = {}
    seen: set[tuple[str, str]] = set()
    shares: list[float] = []

    for a in allocations:
        ad_id = a.ad_variant_id
        sid = a.scope.get("scope_id", "")
        amt = float(a.allocation_usd)
        key = (ad_id, sid)
        if amt < 0 or key in seen:
            violations += 1
        seen.add(key)
        alloc_sum = round(alloc_sum + amt, 2)

        if ad_id not in campaign_ads or sid not in eligible_scopes:
            violations += 1
            continue
        s_cap = eligible_scopes[sid].max_spend_usd
        scope_spent[sid] = round(scope_spent.get(sid, 0.0) + amt, 2)
        if s_cap is not None and scope_spent[sid] > s_cap + 1e-6:
            violations += 1

        perf = perf_map.get(key)
        if perf is None:
            violations += 1
            continue
        if perf.effective_max_spend_usd is not None and amt > perf.effective_max_spend_usd + 1e-6:
            violations += 1
        if perf.secondary_metric.status != "confirmed" or perf.secondary_metric.meets_limit is not True:
            violations += 1

        if true_curves and key in true_curves:
            out_est = float(true_curves[key].predict_outcomes(amt))  # type: ignore[attr-defined]
        elif perf.total_spend_usd > 0 and perf.confirmed_outcomes is not None:
            out_est = amt * (perf.confirmed_outcomes / perf.total_spend_usd)
        else:
            out_est = 0.0
        proj_outcomes += out_est

        if req.objective == "net_value":
            val = req.outcome_value_usd or 0.0
            inc = req.incentive_cost_usd or 0.0
            proj_net_value += out_est * (val - inc) - amt

    if alloc_sum > req.budget_usd + 1e-6:
        violations += 1

    if alloc_sum > 0:
        shares = [float(a.allocation_usd) / alloc_sum for a in allocations if float(a.allocation_usd) > 0]
    hhi = sum(s * s for s in shares) if shares else 0.0

    cpo = round(alloc_sum / proj_outcomes, 4) if proj_outcomes > 0 else None
    return {
        "allocated_usd": alloc_sum,
        "projected_outcomes": round(proj_outcomes, 2),
        "cpo": cpo,
        "net_value": round(proj_net_value, 2),
        "violations": violations,
        "hhi": round(hhi, 4),
    }


def _baseline_equal_alloc(packet: EvidencePacket) -> list[AllocationEntry]:
    eligible = [
        p for p in packet.ad_scope_performances
        if p.ad_source == "campaign"
        and p.eligible
        and p.primary_metric.status == "confirmed"
        and p.secondary_metric.status == "confirmed"
        and p.secondary_metric.meets_limit is True
        and (p.effective_max_spend_usd is None or p.effective_max_spend_usd > 0)
        and (p.remaining_capacity is None or p.remaining_capacity > 0)
    ]
    if not eligible:
        return []
    share = round(packet.request.budget_usd / len(eligible), 2)
    rem = packet.request.budget_usd
    scope_spent: dict[str, float] = {}
    scope_max = {s.scope_id: s.max_spend_usd for s in packet.eligible_scopes}
    allocs: list[AllocationEntry] = []
    for p in eligible:
        cap = p.effective_max_spend_usd if p.effective_max_spend_usd is not None else rem
        s_cap = scope_max.get(p.scope_id)
        s_rem = (s_cap - scope_spent.get(p.scope_id, 0.0)) if s_cap is not None else rem
        amt = round(min(share, rem, cap, s_rem), 2)
        if amt <= 0:
            continue
        allocs.append(AllocationEntry(ad_variant_id=p.ad_id, scope={"scope_id": p.scope_id}, allocation_usd=amt))
        scope_spent[p.scope_id] = round(scope_spent.get(p.scope_id, 0.0) + amt, 2)
        rem = round(rem - amt, 2)
    return allocs


def _baseline_random_alloc(packet: EvidencePacket, seed: int = 42) -> list[AllocationEntry]:
    rng = random.Random(seed)
    eligible = [
        p for p in packet.ad_scope_performances
        if p.ad_source == "campaign"
        and p.eligible
        and p.primary_metric.status == "confirmed"
        and p.secondary_metric.status == "confirmed"
        and p.secondary_metric.meets_limit is True
        and (p.effective_max_spend_usd is None or p.effective_max_spend_usd > 0)
        and (p.remaining_capacity is None or p.remaining_capacity > 0)
    ]
    if not eligible:
        return []
    rng.shuffle(eligible)
    rem = packet.request.budget_usd
    scope_spent: dict[str, float] = {}
    scope_max = {s.scope_id: s.max_spend_usd for s in packet.eligible_scopes}
    allocs: list[AllocationEntry] = []
    for p in eligible:
        if rem <= 0:
            break
        cap = p.effective_max_spend_usd if p.effective_max_spend_usd is not None else rem
        s_cap = scope_max.get(p.scope_id)
        s_rem = (s_cap - scope_spent.get(p.scope_id, 0.0)) if s_cap is not None else rem
        amt = round(min(rem, cap, s_rem), 2)
        if amt <= 0:
            continue
        allocs.append(AllocationEntry(ad_variant_id=p.ad_id, scope={"scope_id": p.scope_id}, allocation_usd=amt))
        scope_spent[p.scope_id] = round(scope_spent.get(p.scope_id, 0.0) + amt, 2)
        rem = round(rem - amt, 2)
    return allocs


def benchmark_strategies_on_dataset(sample: bool = False) -> list[StrategyMetrics]:
    """Compare Equal, Random(seed=42), Phase 6 Marginal, and Phase 7/8 Confidence-Aware on real requests."""
    store = ReadOnlyDataStore()
    reqs = store.load_requests(sample=sample)
    packets_and_rules = [
        (r, build_evidence_packet(store, r), parse_question_deterministic(r))
        for r in reqs
    ]

    strategies = {
        "Equal Allocation": lambda r, pkt, rules: _baseline_equal_alloc(pkt),
        "Random Feasible (seed=42)": lambda r, pkt, rules: _baseline_random_alloc(pkt, seed=42),
        "Phase 6 Marginal (LCB=False)": lambda r, pkt, rules: optimize_budget(pkt, rules, use_confidence_lcb=False).allocations,
        "Phase 7/8 Confidence-Aware (LCB=True)": lambda r, pkt, rules: optimize_budget(pkt, rules, use_confidence_lcb=True).allocations,
    }

    results: list[StrategyMetrics] = []
    for name, fn in strategies.items():
        sm = StrategyMetrics(name=name, cases=len(reqs))
        t0 = time.perf_counter()
        hhis: list[float] = []
        for r, pkt, rules in packets_and_rules:
            allocs = fn(r, pkt, rules)
            ev = evaluate_allocations_independently(allocs, pkt)
            sm.total_budget_usd += r.budget_usd
            sm.total_allocated_usd += float(ev["allocated_usd"] or 0.0)
            sm.constraint_violations += int(ev["violations"] or 0)
            hhis.append(float(ev["hhi"] or 0.0))
            if r.objective == "cost_per_outcome":
                sm.cpo_cases += 1
                sm.cpo_total_spend += float(ev["allocated_usd"] or 0.0)
                sm.cpo_total_outcomes += float(ev["projected_outcomes"] or 0.0)
            elif r.objective == "net_value":
                sm.net_value_cases += 1
                sm.total_net_value += float(ev["net_value"] or 0.0)
            elif r.objective == "max_confirmed_outcomes":
                sm.max_out_cases += 1
                sm.max_out_total_outcomes += float(ev["projected_outcomes"] or 0.0)
        sm.runtime_sec = round(time.perf_counter() - t0, 3)
        sm.utilization_pct = round((sm.total_allocated_usd / sm.total_budget_usd) * 100.0, 2) if sm.total_budget_usd else 0.0
        sm.aggregate_cpo = round(sm.cpo_total_spend / sm.cpo_total_outcomes, 4) if sm.cpo_total_outcomes > 0 else None
        sm.hhi_concentration_avg = round(sum(hhis) / len(hhis), 4) if hhis else 0.0
        results.append(sm)
    return results
