"""Analyzes completed A/B comparisons, video segments, and builds full EvidencePackets."""

from __future__ import annotations

from collections import defaultdict

from campaign_tools import get_campaign_context, get_partitioned_scopes
from data_loader import ReadOnlyDataStore, classify_report_status
from metrics import calculate_primary_metric, calculate_secondary_metric
from performance_analyzer import _merge_statuses, analyze_ad_scope_performance
from schemas import (
    AbComparisonEvidence,
    AbTestArmResult,
    EvidencePacket,
    EvidenceRef,
    MarketingRequest,
    OutcomeSnapshot,
    SecondarySnapshot,
    VideoSegmentEvidence,
)


def _ms_to_timestamp(ms: int) -> str:
    sec = ms // 1000
    return f"{sec // 60:02d}:{sec % 60:02d}"


def analyze_ab_tests(
    store: ReadOnlyDataStore,
    request: MarketingRequest,
    delivery_ids: list[str],
) -> tuple[list[AbComparisonEvidence], list[EvidenceRef]]:
    """Retrieve and pool completed A/B comparisons visible by as_of."""
    rows = store.get_ab_tests_for_deliveries(delivery_ids, request.as_of)
    if not rows:
        return [], []

    all_ab_delivery_ids = sorted({r["delivery_id"] for r in rows})
    deliveries = {
        d.delivery_id: d
        for d in store.get_deliveries_by_ids(all_ab_delivery_ids, request.as_of)
    }
    raw_outcomes = store.get_latest_outcome_reports(all_ab_delivery_ids, request.as_of)
    raw_secondaries = store.get_latest_secondary_reports(
        all_ab_delivery_ids, request.secondary_metric, request.as_of
    )

    out_by_del: dict[str, OutcomeSnapshot] = {}
    for r in raw_outcomes:
        if r["event"] != request.success_event:
            continue
        status, reason = classify_report_status(
            r["count"], r["reported_on"], r["settles_on"], request.as_of
        )
        out_by_del[r["delivery_id"]] = OutcomeSnapshot(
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

    sec_by_del: dict[str, SecondarySnapshot] = {}
    for r in raw_secondaries:
        status, reason = classify_report_status(
            r["numerator"],
            r["reported_on"],
            r["settles_on"],
            request.as_of,
            denominator=r["denominator"],
        )
        sec_by_del[r["delivery_id"]] = SecondarySnapshot(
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

    by_comp: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_comp[r["comparison_id"]][r["arm_id"]].append(r)

    comparisons: list[AbComparisonEvidence] = []
    refs: list[EvidenceRef] = []

    for comp_id, arms_dict in sorted(by_comp.items()):
        arm_results: list[AbTestArmResult] = []
        comp_sources: list[str] = [comp_id]
        comp_reported_on = ""

        for arm_id, arm_rows in sorted(arms_dict.items()):
            comp_reported_on = max(comp_reported_on, max(r["reported_on"] for r in arm_rows))
            d_ids = [r["delivery_id"] for r in arm_rows]
            d_objs = [deliveries[did] for did in d_ids if did in deliveries]
            ad_ids = sorted({d.ad_id for d in d_objs})
            scope_ids = sorted({d.scope_id for d in d_objs})
            spend = round(sum(d.spend_usd for d in d_objs), 2)

            o_snaps = [out_by_del[did] for did in d_ids if did in out_by_del]
            o_status = _merge_statuses([s.status for s in o_snaps]) if o_snaps else "unavailable"
            outcomes = (
                sum(s.count for s in o_snaps if s.count is not None)
                if o_status == "confirmed"
                else None
            )
            primary = calculate_primary_metric(
                objective=request.objective,
                spend_usd=spend,
                confirmed_outcomes=outcomes,
                outcome_status=o_status,
                outcome_value_usd=request.outcome_value_usd,
                incentive_cost_usd=request.incentive_cost_usd,
            )

            s_snaps = [sec_by_del[did] for did in d_ids if did in sec_by_del]
            s_status = _merge_statuses([s.status for s in s_snaps]) if s_snaps else "unavailable"
            s_num = (
                sum(s.numerator for s in s_snaps if s.numerator is not None)
                if s_status == "confirmed"
                else None
            )
            s_den = sum(s.denominator for s in s_snaps) if s_snaps else None
            secondary = calculate_secondary_metric(
                metric_name=request.secondary_metric,
                numerator=s_num,
                denominator=s_den,
                report_status=s_status,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
            )

            arm_sources = (
                d_ids
                + [s.report_id for s in o_snaps]
                + [s.report_id for s in s_snaps]
            )
            comp_sources.extend(arm_sources)

            arm_results.append(
                AbTestArmResult(
                    arm_id=arm_id,
                    delivery_ids=d_ids,
                    ad_ids=ad_ids,
                    scope_ids=scope_ids,
                    assignment_method=arm_rows[0]["assignment_method"] or "",
                    changed_element=arm_rows[0]["changed_element"] or "",
                    held_fixed=arm_rows[0]["held_fixed"] or "",
                    reported_on=arm_rows[0]["reported_on"],
                    total_spend_usd=spend,
                    confirmed_outcomes=outcomes,
                    primary_metric=primary,
                    secondary_metric=secondary,
                    source_ids=arm_sources,
                )
            )

        is_valid = len(arm_results) >= 2 and all(
            a.primary_metric.status == "confirmed" for a in arm_results
        )
        comparisons.append(
            AbComparisonEvidence(
                comparison_id=comp_id,
                reported_on=comp_reported_on,
                arms=arm_results,
                is_valid_comparison=is_valid,
                notes=None if is_valid else "One or more arms have pending/unavailable outcomes.",
                source_ids=comp_sources,
            )
        )
        refs.append(
            EvidenceRef(
                source_id=comp_id,
                source_type="ab_test",
                detail=f"Completed A/B comparison with {len(arm_results)} arms (reported {comp_reported_on}).",
            )
        )

    return comparisons, refs


def analyze_video_segments(
    store: ReadOnlyDataStore,
    request: MarketingRequest,
    deliveries_by_id: dict,
) -> tuple[list[VideoSegmentEvidence], list[EvidenceRef]]:
    """Retrieve video segment engagement visible by as_of."""
    d_ids = list(deliveries_by_id.keys())
    rows = store.get_video_segments_for_deliveries(d_ids, request.as_of)
    segments: list[VideoSegmentEvidence] = []
    refs: list[EvidenceRef] = []
    for r in rows:
        d = deliveries_by_id.get(r["delivery_id"])
        if not d:
            continue
        p_start = r["playbacks_at_start"]
        p_end = r["playbacks_at_end"]
        retention = round((p_end / p_start) * 100.0, 2) if p_start > 0 else None
        cta_rate = round((r["cta_clicks"] / p_start) * 100.0, 2) if p_start > 0 else None
        label = f"{_ms_to_timestamp(r['segment_start_ms'])}–{_ms_to_timestamp(r['segment_end_ms'])}"
        segments.append(
            VideoSegmentEvidence(
                segment_report_id=r["segment_report_id"],
                delivery_id=r["delivery_id"],
                ad_id=d.ad_id,
                scope_id=d.scope_id,
                segment_start_ms=r["segment_start_ms"],
                segment_end_ms=r["segment_end_ms"],
                timestamp_label=label,
                playbacks_at_start=p_start,
                playbacks_at_end=p_end,
                retention_pct=retention,
                cta_clicks=r["cta_clicks"],
                cta_click_rate_pct=cta_rate,
                reported_on=r["reported_on"],
            )
        )
        refs.append(
            EvidenceRef(
                source_id=r["segment_report_id"],
                source_type="video_segment_metric",
                detail=f"{d.ad_id} ({r['delivery_id']}) {label}: {p_start}->{p_end} playbacks, {r['cta_clicks']} CTA clicks.",
            )
        )
    return segments, refs


def build_evidence_packet(
    store: ReadOnlyDataStore, request: MarketingRequest
) -> EvidencePacket:
    """Build a complete, temporally verified EvidencePacket for a marketing request."""
    brief, campaign_ads, peer_ads = get_campaign_context(store, request.campaign_id)
    eligible_scopes, ineligible_scopes = get_partitioned_scopes(store, request.case_id)
    all_scopes = eligible_scopes + ineligible_scopes
    ad_source_map = {a.ad_id: a.ad_source for a in (campaign_ads + peer_ads)}

    performances, deliveries, perf_refs = analyze_ad_scope_performance(
        store, request, all_scopes, ad_source_map
    )
    deliveries_by_id = {d.delivery_id: d for d in deliveries}
    ab_tests, ab_refs = analyze_ab_tests(store, request, list(deliveries_by_id.keys()))
    video_segments, vid_refs = analyze_video_segments(store, request, deliveries_by_id)

    ad_limits = [p.effective_ad_limit for p in performances if p.effective_ad_limit is not None]
    base_refs = [
        EvidenceRef(
            source_id=request.case_id,
            source_type="marketing_request",
            detail=f"Budget=${request.budget_usd}, objective={request.objective}, secondary={request.secondary_metric} {request.secondary_operator} {request.secondary_limit_pct}%.",
        )
    ]
    all_refs = base_refs + perf_refs + ab_refs + vid_refs

    warnings: list[str] = []
    if request.objective == "net_value" and request.outcome_value_usd is None:
        warnings.append(
            "outcome_value_usd is empty in CSV; downstream question parser must extract per-ad unit values from question text."
        )

    return EvidencePacket(
        request=request,
        campaign_brief=brief,
        eligible_scopes=eligible_scopes,
        ineligible_scopes=ineligible_scopes,
        campaign_ads=campaign_ads,
        peer_ads=peer_ads,
        ad_scope_performances=performances,
        ad_limits=ad_limits,
        completed_ab_tests=ab_tests,
        video_segments=video_segments,
        evidence_refs=all_refs,
        data_warnings=warnings,
    )
