"""Aggregates delivery, outcome, and secondary performance per (ad_id, scope_id)."""

from __future__ import annotations

from collections import defaultdict

from campaign_tools import (
    compute_effective_spend_cap,
    get_campaign_context,
    get_partitioned_scopes,
)
from data_loader import ReadOnlyDataStore, classify_report_status
from metrics import calculate_primary_metric, calculate_secondary_metric
from schemas import (
    AdScopePerformance,
    CaseScope,
    DeliveryRecord,
    EvidencePacket,
    EvidenceRef,
    MarketingRequest,
    MetricStatus,
    OutcomeSnapshot,
    SecondarySnapshot,
)


def _merge_statuses(statuses: list[MetricStatus]) -> MetricStatus:
    if not statuses:
        return "unavailable"
    if all(s == "confirmed" for s in statuses):
        return "confirmed"
    if "pending" in statuses:
        return "pending"
    if "partial_window" in statuses:
        return "partial_window"
    return "unavailable"


def analyze_ad_scope_performance(
    store: ReadOnlyDataStore,
    request: MarketingRequest,
    scopes: list[CaseScope],
    ad_source_map: dict[str, str],
) -> tuple[list[AdScopePerformance], list[DeliveryRecord], list[EvidenceRef]]:
    """Aggregate deliveries, outcomes, secondary metrics, and limits per (ad_id, scope_id)."""
    scope_ids = [s.scope_id for s in scopes]
    scope_map = {s.scope_id: s for s in scopes}
    deliveries = store.get_deliveries_for_scopes(scope_ids, request.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]

    limits_map = store.get_effective_ad_limits(scope_ids, request.as_of)
    raw_outcomes = store.get_latest_outcome_reports(delivery_ids, request.as_of)
    raw_secondaries = store.get_latest_secondary_reports(
        delivery_ids, request.secondary_metric, request.as_of
    )

    outcomes_by_delivery: dict[str, list[OutcomeSnapshot]] = defaultdict(list)
    for r in raw_outcomes:
        status, reason = classify_report_status(
            r["count"], r["reported_on"], r["settles_on"], request.as_of
        )
        outcomes_by_delivery[r["delivery_id"]].append(
            OutcomeSnapshot(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                event=r["event"],
                stage=r["stage"],
                count=r["count"],
                reported_on=r["reported_on"],
                settles_on=r["settles_on"],
                measurement_definition=r["measurement_definition"],
                status=status,
                pending_reason=reason,
            )
        )

    sec_by_delivery: dict[str, SecondarySnapshot] = {}
    for r in raw_secondaries:
        status, reason = classify_report_status(
            r["numerator"],
            r["reported_on"],
            r["settles_on"],
            request.as_of,
            denominator=r["denominator"],
        )
        sec_by_delivery[r["delivery_id"]] = SecondarySnapshot(
            report_id=r["report_id"],
            delivery_id=r["delivery_id"],
            metric=r["metric"],
            numerator=r["numerator"],
            denominator=r["denominator"],
            window_days=r["window_days"],
            reported_on=r["reported_on"],
            settles_on=r["settles_on"],
            status=status,
            pending_reason=reason,
        )

    grouped_deliveries: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
    for d in deliveries:
        grouped_deliveries[(d.ad_id, d.scope_id)].append(d)

    # Include any (ad_id, scope_id) that has an explicit ad_limit even with zero deliveries
    all_keys = set(grouped_deliveries.keys()) | {
        (ad_id, scope_id) for (scope_id, ad_id) in limits_map.keys()
    }

    performances: list[AdScopePerformance] = []
    evidence_refs: list[EvidenceRef] = []

    for ad_id, scope_id in sorted(all_keys, key=lambda x: (x[1], x[0])):
        scope = scope_map[scope_id]
        d_list = grouped_deliveries.get((ad_id, scope_id), [])
        ad_limit = limits_map.get((scope_id, ad_id))
        eff_cap = compute_effective_spend_cap(scope, ad_limit)

        total_spend = round(sum(d.spend_usd for d in d_list), 2)
        total_impr = sum(d.impressions for d in d_list)
        total_clicks = sum(d.clicks for d in d_list)
        total_inter = sum(d.interactions for d in d_list)
        v_starts = [d.video_starts for d in d_list if d.video_starts is not None]
        total_v_starts = sum(v_starts) if v_starts else None

        # Aggregate outcomes & funnel events across deliveries
        target_snaps: list[OutcomeSnapshot] = []
        all_snaps: list[OutcomeSnapshot] = []
        funnel_totals: dict[str, int] = defaultdict(int)
        for d in d_list:
            for snap in outcomes_by_delivery.get(d.delivery_id, []):
                all_snaps.append(snap)
                if snap.event == request.success_event:
                    target_snaps.append(snap)
                elif snap.status == "confirmed" and snap.count is not None:
                    funnel_totals[snap.event] += snap.count

        if target_snaps:
            out_status = _merge_statuses([s.status for s in target_snaps])
            confirmed_outcomes = (
                sum(s.count for s in target_snaps if s.count is not None)
                if out_status == "confirmed"
                else None
            )
            out_notes = "; ".join(
                s.pending_reason for s in target_snaps if s.pending_reason
            ) or None
        else:
            out_status = "unavailable"
            confirmed_outcomes = None
            out_notes = (
                f"No outcome report for event '{request.success_event}' by {request.as_of}."
                if d_list
                else "No deliveries recorded."
            )

        primary = calculate_primary_metric(
            objective=request.objective,
            spend_usd=total_spend,
            confirmed_outcomes=confirmed_outcomes,
            outcome_status=out_status,
            outcome_value_usd=request.outcome_value_usd,
            incentive_cost_usd=request.incentive_cost_usd,
            pending_note=out_notes,
        )

        # Aggregate secondary reports across deliveries
        sec_snaps = [sec_by_delivery[d.delivery_id] for d in d_list if d.delivery_id in sec_by_delivery]
        if sec_snaps:
            sec_status = _merge_statuses([s.status for s in sec_snaps])
            sec_num = (
                sum(s.numerator for s in sec_snaps if s.numerator is not None)
                if sec_status == "confirmed"
                else None
            )
            sec_den = sum(s.denominator for s in sec_snaps)
            sec_notes = "; ".join(
                s.pending_reason for s in sec_snaps if s.pending_reason
            ) or None
        else:
            sec_status = "unavailable"
            sec_num = None
            sec_den = None
            sec_notes = (
                f"No secondary report for '{request.secondary_metric}' by {request.as_of}."
                if d_list
                else "No deliveries recorded."
            )

        secondary = calculate_secondary_metric(
            metric_name=request.secondary_metric,
            numerator=sec_num,
            denominator=sec_den,
            report_status=sec_status,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            pending_note=sec_notes,
        )

        # Evidence quality classification
        if primary.status == "confirmed" and secondary.status == "confirmed":
            if (confirmed_outcomes or 0) >= 10 and (sec_den or 0) >= 20:
                eq = "strong"
            else:
                eq = "limited"
        elif primary.status == "pending" or secondary.status == "pending":
            eq = "pending"
        else:
            eq = "unavailable"

        # Trend note if multiple deliveries exist
        trend_note = None
        if len(d_list) >= 2:
            trend_note = f"{len(d_list)} deliveries spanning {d_list[0].delivery_date} to {d_list[-1].delivery_date}."

        src_ids = (
            [scope_id]
            + [d.delivery_id for d in d_list]
            + [s.report_id for s in target_snaps]
            + [s.report_id for s in sec_snaps]
            + ([ad_limit.limit_id] if ad_limit else [])
        )

        ad_source = ad_source_map.get(ad_id, "campaign")
        performances.append(
            AdScopePerformance(
                ad_id=ad_id,
                scope_id=scope_id,
                ad_source=ad_source,  # type: ignore[arg-type]
                eligible=scope.eligible,
                scope_max_spend_usd=scope.max_spend_usd,
                effective_ad_limit=ad_limit,
                effective_max_spend_usd=eff_cap,
                remaining_capacity=ad_limit.remaining_capacity if ad_limit else None,
                delivery_ids=[d.delivery_id for d in d_list],
                delivery_dates=[d.delivery_date for d in d_list],
                delivery_count=len(d_list),
                total_impressions=total_impr,
                total_clicks=total_clicks,
                total_interactions=total_inter,
                total_video_starts=total_v_starts,
                total_spend_usd=total_spend,
                confirmed_outcomes=confirmed_outcomes,
                funnel_totals=dict(funnel_totals),
                outcome_snapshots=all_snaps,
                secondary_snapshots=sec_snaps,
                primary_metric=primary,
                secondary_metric=secondary,
                evidence_quality=eq,  # type: ignore[arg-type]
                trend_note=trend_note,
                source_ids=src_ids,
            )
        )

        # Build traceable EvidenceRefs
        for d in d_list:
            evidence_refs.append(
                EvidenceRef(
                    source_id=d.delivery_id,
                    source_type="delivery_report",
                    detail=f"{ad_id} in {scope_id} on {d.delivery_date}: ${d.spend_usd} spend, {d.impressions} impr, {d.clicks} clicks.",
                )
            )
        for s in target_snaps:
            evidence_refs.append(
                EvidenceRef(
                    source_id=s.report_id,
                    source_type="outcome_report",
                    detail=f"{s.delivery_id} {s.event}: count={s.count} ({s.status}, reported {s.reported_on}).",
                )
            )
        for s in sec_snaps:
            evidence_refs.append(
                EvidenceRef(
                    source_id=s.report_id,
                    source_type="secondary_report",
                    detail=f"{s.delivery_id} {s.metric}: {s.numerator}/{s.denominator} ({s.status}, reported {s.reported_on}).",
                )
            )
        if ad_limit:
            evidence_refs.append(
                EvidenceRef(
                    source_id=ad_limit.limit_id,
                    source_type="ad_limit",
                    detail=f"{ad_id} in {scope_id}: max_spend=${ad_limit.max_spend_usd}, remaining_capacity={ad_limit.remaining_capacity}. {ad_limit.reason}",
                )
            )

    return performances, deliveries, evidence_refs
