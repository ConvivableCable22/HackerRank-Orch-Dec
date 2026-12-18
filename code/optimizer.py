"""Objective-aware marginal-performance budget optimizer respecting all constraints."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from confidence_estimator import ConfidenceEstimate, estimate_confidence
from marginal_estimator import MarginalResponseCurve, estimate_marginal_curve
from metrics import calculate_primary_metric
from schemas import (
    AdScopePerformance,
    AllocationEntry,
    EvidencePacket,
    QuestionRules,
)

_CONTRIB_REASON_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


@dataclass
class OptimizationCandidate:
    perf: AdScopePerformance
    effective_cap_usd: float
    computed_primary_value: float | int
    curve: MarginalResponseCurve
    confidence: ConfidenceEstimate
    unit_net_margin: float = 0.0  # (outcome_value - incentive_cost) for net_value
    block_cost_usd: float | None = None
    projected_outcomes: int | None = None


@dataclass
class OptimizationResult:
    allocations: list[AllocationEntry] = field(default_factory=list)
    unallocated_budget_usd: float = 0.0
    updated_performances: list[AdScopePerformance] = field(default_factory=list)
    rejected_reasons: dict[tuple[str, str], str] = field(default_factory=dict)
    confidence_estimates: dict[tuple[str, str], ConfidenceEstimate] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    expected_total_outcomes: float = 0.0
    expected_total_net_value: float | None = None


def _clean_usd(val: float) -> float | int:
    r = round(val, 2)
    return int(r) if r == int(r) else r


def optimize_budget(
    packet: EvidencePacket,
    rules: QuestionRules,
    spend_bands_by_key: dict[tuple[str, str], list[tuple[float, float]]] | None = None,
    use_confidence_lcb: bool = True,
) -> OptimizationResult:
    """Select optimal allocations using marginal response curves under all constraints."""
    req = packet.request
    budget = float(req.budget_usd)
    result = OptimizationResult(unallocated_budget_usd=_clean_usd(max(0.0, budget)))
    if budget <= 0:
        result.notes.append("Non-positive budget.")
        return result

    updated_perfs: list[AdScopePerformance] = []
    candidates: list[OptimizationCandidate] = []
    terms_valid = not (rules.effective_terms_date and rules.effective_terms_date > req.as_of)

    for p in packet.ad_scope_performances:
        perf = p.model_copy(deep=False)
        key = (perf.ad_id, perf.scope_id)

        unit_val: float | None = req.outcome_value_usd
        inc_val: float = req.incentive_cost_usd or 0.0

        # Apply question-extracted or effective ad_limit.reason per-ad unit values for net_value
        if req.objective == "net_value" and terms_valid:
            if perf.ad_id in rules.per_ad_outcome_value_usd:
                unit_val = rules.per_ad_outcome_value_usd[perf.ad_id]
            elif unit_val is None and rules.default_outcome_value_usd is not None:
                unit_val = rules.default_outcome_value_usd
            elif unit_val is None and perf.effective_ad_limit and perf.effective_ad_limit.reason:
                m_c = _CONTRIB_REASON_RE.search(perf.effective_ad_limit.reason)
                if m_c:
                    unit_val = float(m_c.group(1))

            if perf.ad_id in rules.per_ad_incentive_cost_usd:
                inc_val = rules.per_ad_incentive_cost_usd[perf.ad_id]
            elif rules.default_incentive_cost_usd is not None:
                inc_val = rules.default_incentive_cost_usd

            if (
                perf.primary_metric.status == "unavailable"
                and perf.confirmed_outcomes is not None
                and unit_val is not None
            ):
                perf.primary_metric = calculate_primary_metric(
                    objective="net_value",
                    spend_usd=perf.total_spend_usd,
                    confirmed_outcomes=perf.confirmed_outcomes,
                    outcome_status="confirmed",
                    outcome_value_usd=unit_val,
                    incentive_cost_usd=inc_val,
                )

        updated_perfs.append(perf)

        # Eligibility & constraint gates
        if perf.ad_source != "campaign":
            result.rejected_reasons[key] = "Peer ad (benchmark only, not fundable)."
            continue
        if not perf.eligible:
            result.rejected_reasons[key] = "Scope is ineligible."
            continue
        if perf.ad_id in rules.restricted_ad_ids or perf.scope_id in rules.restricted_scope_ids:
            result.rejected_reasons[key] = "Restricted by question-specific rule."
            continue
        if perf.remaining_capacity is not None and perf.remaining_capacity <= 0:
            result.rejected_reasons[key] = "Zero remaining capacity."
            continue
        if perf.effective_max_spend_usd is not None and perf.effective_max_spend_usd <= 0:
            reason = (
                perf.effective_ad_limit.reason
                if perf.effective_ad_limit and perf.effective_ad_limit.reason
                else "Effective spend cap is $0."
            )
            result.rejected_reasons[key] = reason
            continue
        if perf.primary_metric.status != "confirmed" or perf.primary_metric.value is None:
            result.rejected_reasons[key] = f"Primary metric is {perf.primary_metric.status}."
            continue
        if perf.secondary_metric.status != "confirmed":
            result.rejected_reasons[key] = f"Secondary metric is {perf.secondary_metric.status}."
            continue
        if perf.secondary_metric.meets_limit is not True:
            result.rejected_reasons[key] = (
                f"Failed secondary limit ({perf.secondary_metric.value}% "
                f"{perf.secondary_metric.operator} {perf.secondary_metric.limit}%)."
            )
            continue

        cap = perf.effective_max_spend_usd if perf.effective_max_spend_usd is not None else budget
        cap = min(cap, budget)
        if cap <= 0:
            result.rejected_reasons[key] = "Effective cap <= 0."
            continue

        pval = float(perf.primary_metric.value)
        if req.objective == "cost_per_outcome" and pval <= 0:
            result.rejected_reasons[key] = "Non-positive cost_per_outcome."
            continue
        if req.objective == "net_value" and (pval <= 0 or perf.total_spend_usd <= 0 or unit_val is None):
            result.rejected_reasons[key] = f"Non-positive or undefined net_value ({pval})."
            continue
        if req.objective == "max_confirmed_outcomes" and ((perf.confirmed_outcomes or 0) <= 0 or perf.total_spend_usd <= 0):
            result.rejected_reasons[key] = "Zero confirmed outcomes."
            continue

        bands = spend_bands_by_key.get(key) if spend_bands_by_key else None
        curve = estimate_marginal_curve(perf, cap, spend_bands=bands)
        if not curve.segments:
            result.rejected_reasons[key] = "No positive marginal response segments."
            continue

        conf = estimate_confidence(perf, packet.ad_scope_performances, req.as_of)
        result.confidence_estimates[key] = conf

        candidates.append(
            OptimizationCandidate(
                perf=perf,
                effective_cap_usd=cap,
                computed_primary_value=perf.primary_metric.value,
                curve=curve,
                confidence=conf,
                unit_net_margin=(unit_val - inc_val) if unit_val is not None else 0.0,
            )
        )

    result.updated_performances = updated_perfs
    if not candidates:
        result.notes.append("No eligible candidates passed all primary, secondary, and temporal gates.")
        return result

    scope_max_map = {
        s.scope_id: float(s.max_spend_usd)
        for s in (packet.eligible_scopes + packet.ineligible_scopes)
        if s.max_spend_usd is not None
    }

    # Discrete block optimization mode
    if rules.discrete_blocks.applies:
        blk = rules.discrete_blocks
        feasible_blocks: list[tuple[float, OptimizationCandidate]] = []
        for c in candidates:
            block_cost = blk.per_ad_block_usd.get(c.perf.ad_id) or blk.block_size_usd or c.effective_cap_usd
            s_cap = scope_max_map.get(c.perf.scope_id, budget)
            if block_cost <= 0 or block_cost > c.effective_cap_usd or block_cost > s_cap or block_cost > budget:
                continue
            c.block_cost_usd = block_cost
            pred_out = c.curve.predict_outcomes(block_cost)
            if blk.round_projected_down:
                pred_out = float(math.floor(pred_out))
            c.projected_outcomes = int(round(pred_out))
            if req.objective == "net_value":
                obj_score = pred_out * c.unit_net_margin - block_cost
                if obj_score <= 0:
                    continue
            elif req.objective == "cost_per_outcome":
                obj_score = -(block_cost / pred_out) if pred_out > 0 else -1e12
            else:
                obj_score = pred_out
            feasible_blocks.append((obj_score, c))

        feasible_blocks.sort(
            key=lambda x: (
                round(x[0], 8),
                x[1].curve.confidence_weight,
                -(x[1].block_cost_usd or 0.0),
                x[1].perf.ad_id,
                x[1].perf.scope_id,
            ),
            reverse=True,
        )
        max_b = blk.max_blocks if blk.max_blocks is not None else len(feasible_blocks)
        if max_b == 1 or len(feasible_blocks) > 25 or req.objective == "cost_per_outcome":
            remaining = budget
            scope_spent: dict[str, float] = {}
            blocks_booked = 0
            for obj_score, c in feasible_blocks:
                if blocks_booked >= max_b:
                    break
                cost = c.block_cost_usd or 0.0
                sid = c.perf.scope_id
                s_rem = round(scope_max_map[sid] - scope_spent.get(sid, 0.0), 2) if sid in scope_max_map else remaining
                if cost <= remaining and cost <= s_rem:
                    result.allocations.append(
                        AllocationEntry(
                            ad_variant_id=c.perf.ad_id,
                            scope={"scope_id": sid},
                            allocation_usd=_clean_usd(cost),
                        )
                    )
                    scope_spent[sid] = round(scope_spent.get(sid, 0.0) + cost, 2)
                    remaining = round(remaining - cost, 2)
                    result.expected_total_outcomes += float(c.projected_outcomes or 0)
                    if req.objective == "net_value":
                        result.expected_total_net_value = round(
                            (result.expected_total_net_value or 0.0) + obj_score, 2
                        )
                    blocks_booked += 1
            result.unallocated_budget_usd = _clean_usd(remaining)
            return result

        # Exact branch-and-bound solver for multi-block discrete knapsack under budget + scope caps
        best_val = -1e18
        best_choice: list[tuple[float, OptimizationCandidate]] = []
        suffix_pos = [0.0] * (len(feasible_blocks) + 1)
        for i in range(len(feasible_blocks) - 1, -1, -1):
            suffix_pos[i] = suffix_pos[i + 1] + max(0.0, feasible_blocks[i][0])

        def _dfs(
            idx: int,
            rem_b: float,
            cnt: int,
            cur_val: float,
            s_spent: dict[str, float],
            chosen: list[tuple[float, OptimizationCandidate]],
        ) -> None:
            nonlocal best_val, best_choice
            if cur_val > best_val + 1e-9:
                best_val = cur_val
                best_choice = list(chosen)
            if idx >= len(feasible_blocks) or cnt >= max_b:
                return
            if cur_val + suffix_pos[idx] <= best_val + 1e-9:
                return
            obj_sc, cand = feasible_blocks[idx]
            cost = cand.block_cost_usd or 0.0
            sid = cand.perf.scope_id
            s_rem = round(scope_max_map[sid] - s_spent.get(sid, 0.0), 2) if sid in scope_max_map else rem_b
            if cost <= rem_b + 1e-6 and cost <= s_rem + 1e-6:
                s_spent[sid] = round(s_spent.get(sid, 0.0) + cost, 2)
                chosen.append((obj_sc, cand))
                _dfs(idx + 1, round(rem_b - cost, 2), cnt + 1, cur_val + obj_sc, s_spent, chosen)
                chosen.pop()
                s_spent[sid] = round(s_spent[sid] - cost, 2)
            _dfs(idx + 1, rem_b, cnt, cur_val, s_spent, chosen)

        _dfs(0, budget, 0, 0.0, {}, [])
        remaining = budget
        for obj_sc, cand in best_choice:
            cost = cand.block_cost_usd or 0.0
            result.allocations.append(
                AllocationEntry(
                    ad_variant_id=cand.perf.ad_id,
                    scope={"scope_id": cand.perf.scope_id},
                    allocation_usd=_clean_usd(cost),
                )
            )
            remaining = round(remaining - cost, 2)
            result.expected_total_outcomes += float(cand.projected_outcomes or 0)
            if req.objective == "net_value":
                result.expected_total_net_value = round(
                    (result.expected_total_net_value or 0.0) + obj_sc, 2
                )
        result.unallocated_budget_usd = _clean_usd(max(0.0, remaining))
        return result

    # Marginal-segment water-filling optimization (confidence-aware + diminishing returns + joint scope caps)
    tranches: list[tuple[float, float, int, OptimizationCandidate, float]] = []
    for c in candidates:
        # Posterior uncertainty adjustment: for single-point observations use LCB rate;
        # for multi-band observations shift each band conservatively by posterior uncertainty.
        unc_shift = max(0.0, c.confidence.observed_rate_per_usd - c.confidence.conservative_lcb_rate_per_usd)
        for seg_idx, seg in enumerate(c.curve.segments):
            raw_rate = seg.marginal_outcomes_per_usd
            if raw_rate <= 0:
                continue
            if use_confidence_lcb:
                eff_rate = (
                    c.confidence.conservative_lcb_rate_per_usd
                    if seg.source == "single_point"
                    else max(0.0, raw_rate - 0.5 * unc_shift)
                )
            else:
                eff_rate = raw_rate
            if eff_rate <= 0:
                continue
            if req.objective == "net_value":
                marginal_util = eff_rate * c.unit_net_margin - 1.0
                if marginal_util <= 0:
                    continue
            else:
                marginal_util = eff_rate
            tranches.append((marginal_util, c.confidence.confidence_score, seg_idx, c, seg.max_spend_usd))

    # Sort tranches by highest marginal utility, then deterministic tie-breakers
    tranches.sort(
        key=lambda t: (
            round(t[0], 8),
            t[1],
            t[3].perf.confirmed_outcomes or 0,
            -t[3].effective_cap_usd,
            -t[2],
            t[3].perf.ad_id,
            t[3].perf.scope_id,
        ),
        reverse=True,
    )

    remaining = budget
    scope_spent: dict[str, float] = {}
    ad_scope_spent: dict[tuple[str, str], float] = {}
    ad_scope_order: list[tuple[str, str]] = []

    for marginal_util, _conf, _seg_idx, c, seg_cap in tranches:
        if remaining <= 1e-6:
            break
        key = (c.perf.ad_id, c.perf.scope_id)
        sid = c.perf.scope_id

        s_rem = round(scope_max_map[sid] - scope_spent.get(sid, 0.0), 4) if sid in scope_max_map else remaining
        as_rem = round(c.effective_cap_usd - ad_scope_spent.get(key, 0.0), 4)
        take = min(remaining, seg_cap, s_rem, as_rem)
        if take <= 1e-6:
            continue

        if key not in ad_scope_spent:
            ad_scope_order.append(key)
        ad_scope_spent[key] = round(ad_scope_spent.get(key, 0.0) + take, 4)
        scope_spent[sid] = round(scope_spent.get(sid, 0.0) + take, 4)
        remaining = round(remaining - take, 4)

    # Emit consolidated allocations & compute expected outcomes / net value
    cand_by_key = {(c.perf.ad_id, c.perf.scope_id): c for c in candidates}
    total_alloc = 0.0
    for key in ad_scope_order:
        amt = _clean_usd(ad_scope_spent[key])
        if amt <= 0:
            continue
        c = cand_by_key[key]
        pred_out = c.curve.predict_outcomes(float(amt))
        result.expected_total_outcomes += pred_out
        if req.objective == "net_value":
            nv = pred_out * c.unit_net_margin - float(amt)
            result.expected_total_net_value = round((result.expected_total_net_value or 0.0) + nv, 2)
        result.allocations.append(
            AllocationEntry(
                ad_variant_id=key[0],
                scope={"scope_id": key[1]},
                allocation_usd=amt,
            )
        )
        total_alloc = round(total_alloc + float(amt), 2)

    result.expected_total_outcomes = round(result.expected_total_outcomes, 2)
    result.unallocated_budget_usd = _clean_usd(max(0.0, round(budget - total_alloc, 2)))
    return result
