"""Independent constraint, budget, temporal, and citation validator with safe repair."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import setup_logging
from schemas import CaseOutputRecord, EvidencePacket

logger = setup_logging()


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    record: CaseOutputRecord | None = None


def validate_and_repair(
    output: CaseOutputRecord,
    packet: EvidencePacket,
) -> ValidationResult:
    """Independently verify all constraints and safely repair invalid entries if needed."""
    req = packet.request
    errors: list[str] = []
    repairs: list[str] = []
    rec = output.model_copy(deep=False)
    rec.allocations_json = [a.model_copy(deep=False) for a in output.allocations_json]
    rec.evidence_refs_json = list(output.evidence_refs_json)

    if rec.case_id != req.case_id:
        errors.append(f"case_id mismatch: {rec.case_id} != {req.case_id}")
        rec.case_id = req.case_id
        repairs.append("Corrected case_id to match request.")

    eligible_scope_ids = {s.scope_id for s in packet.eligible_scopes}
    scope_max_map = {
        s.scope_id: float(s.max_spend_usd)
        for s in packet.eligible_scopes
        if s.max_spend_usd is not None
    }
    scope_spent: dict[str, float] = {}
    campaign_ad_ids = {a.ad_id for a in packet.campaign_ads}
    perf_map = {(p.ad_id, p.scope_id): p for p in packet.ad_scope_performances}
    valid_source_ids = (
        {r.source_id for r in packet.evidence_refs}
        | {req.case_id}
        | {a.ad_id for a in packet.peer_ads}
    )

    seen_keys: set[tuple[str, str]] = set()
    clean_allocs = []
    for a in rec.allocations_json:
        ad_id = a.ad_variant_id
        scope_id = a.scope.get("scope_id", "")
        key = (ad_id, scope_id)

        if key in seen_keys:
            errors.append(f"Duplicate allocation for {key}")
            repairs.append(f"Dropped duplicate allocation {key}")
            continue
        if a.allocation_usd < 0:
            errors.append(f"Negative allocation for {key}: {a.allocation_usd}")
            repairs.append(f"Dropped negative allocation {key}")
            continue
        if ad_id not in campaign_ad_ids:
            errors.append(f"Non-campaign or unknown ad_id: {ad_id}")
            repairs.append(f"Dropped non-campaign ad {ad_id}")
            continue
        if scope_id not in eligible_scope_ids:
            errors.append(f"Ineligible or unknown scope_id: {scope_id}")
            repairs.append(f"Dropped ineligible scope {scope_id}")
            continue

        perf = perf_map.get(key)
        if perf is None:
            errors.append(f"No performance record for {key}")
            repairs.append(f"Dropped unsupported allocation {key}")
            continue
        if perf.secondary_metric.status != "confirmed" or perf.secondary_metric.meets_limit is not True:
            errors.append(f"Secondary limit not confirmed/passed for {key}")
            repairs.append(f"Dropped limit-failing allocation {key}")
            continue
        if perf.remaining_capacity is not None and perf.remaining_capacity <= 0:
            errors.append(f"Zero remaining capacity for {key}")
            repairs.append(f"Dropped zero-capacity allocation {key}")
            continue
        if perf.effective_max_spend_usd is not None and a.allocation_usd > perf.effective_max_spend_usd + 1e-6:
            errors.append(
                f"Allocation {a.allocation_usd} exceeds cap {perf.effective_max_spend_usd} for {key}"
            )
            a.allocation_usd = perf.effective_max_spend_usd
            repairs.append(f"Clamped {key} allocation to cap {perf.effective_max_spend_usd}")

        if scope_id in scope_max_map:
            avail_scope = round(scope_max_map[scope_id] - scope_spent.get(scope_id, 0.0), 2)
            if a.allocation_usd > avail_scope + 1e-6:
                errors.append(
                    f"Scope {scope_id} total spend exceeds scope max_spend_usd {scope_max_map[scope_id]}"
                )
                if avail_scope <= 0:
                    repairs.append(f"Dropped {key}: scope {scope_id} cap exhausted")
                    continue
                a.allocation_usd = avail_scope
                repairs.append(f"Clamped {key} to remaining scope cap {avail_scope}")

        scope_spent[scope_id] = round(scope_spent.get(scope_id, 0.0) + a.allocation_usd, 2)
        seen_keys.add(key)
        clean_allocs.append(a)

    rec.allocations_json = clean_allocs

    # Budget conservation check
    total_alloc = round(sum(a.allocation_usd for a in rec.allocations_json), 2)
    if total_alloc > req.budget_usd + 1e-6:
        errors.append(f"Total allocation {total_alloc} exceeds budget {req.budget_usd}")
        # Trim from end to enforce hard budget ceiling
        remaining = req.budget_usd
        trimmed = []
        for a in rec.allocations_json:
            if remaining <= 0:
                break
            amt = min(a.allocation_usd, remaining)
            if amt > 0:
                a.allocation_usd = round(amt, 2)
                trimmed.append(a)
                remaining = round(remaining - a.allocation_usd, 2)
        rec.allocations_json = trimmed
        total_alloc = round(sum(a.allocation_usd for a in rec.allocations_json), 2)
        repairs.append("Trimmed allocations to fit budget_usd.")

    expected_unalloc = round(req.budget_usd - total_alloc, 2)
    if abs(rec.unallocated_budget_usd - expected_unalloc) > 1e-4:
        errors.append(
            f"Budget conservation mismatch: {total_alloc} + {rec.unallocated_budget_usd} != {req.budget_usd}"
        )
        rec.unallocated_budget_usd = (
            int(expected_unalloc) if expected_unalloc == int(expected_unalloc) else expected_unalloc
        )
        repairs.append(f"Recomputed unallocated_budget_usd={rec.unallocated_budget_usd}")

    # Verify evidence_refs_json source_ids exist
    clean_refs = [r for r in rec.evidence_refs_json if r.source_id in valid_source_ids]
    if len(clean_refs) != len(rec.evidence_refs_json):
        errors.append("Found invalid source_id(s) in evidence_refs_json")
        repairs.append("Filtered invalid source_id(s) from evidence_refs_json")
        rec.evidence_refs_json = clean_refs

    return ValidationResult(
        is_valid=(len(errors) == 0),
        errors=errors,
        repairs=repairs,
        record=rec,
    )
