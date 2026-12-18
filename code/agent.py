"""Decision Intelligence Agent combining deterministic evidence, optimization, and LLM synthesis."""

from __future__ import annotations

import json
import re

from creative_intelligence import (
    analyze_ab_experiment_statistics,
    analyze_creative_asset,
    analyze_video_performance,
    detect_creative_fatigue,
    generate_creative_recommendations,
)
from data_loader import ReadOnlyDataStore
from experiment_analyzer import build_evidence_packet
from llm_client import LLMClient
from media_indexer import MediaIndexer
from optimizer import OptimizationResult, optimize_budget
from question_parser import parse_question
from schemas import (
    CaseOutputRecord,
    ComparisonEntry,
    CreativeRecommendationEntry,
    EvidencePacket,
    EvidenceRefOutput,
    MarketingRequest,
    QuestionRules,
)


def _build_decision_metrics_json(opt: OptimizationResult) -> list[dict]:
    items: list[dict] = []
    for p in opt.updated_performances:
        if p.ad_source != "campaign" or not p.eligible:
            continue
        if p.delivery_count == 0 and p.effective_ad_limit is None:
            continue
        entry: dict = {
            "ad_variant_id": p.ad_id,
            "scope": {"scope_id": p.scope_id},
            "primary": p.primary_metric.model_dump(exclude={"note"}),
            "secondary": p.secondary_metric.model_dump(exclude={"note"}),
        }
        if p.total_spend_usd > 0:
            entry["spend_usd"] = p.total_spend_usd
        if p.confirmed_outcomes is not None:
            entry["qualifying_outcomes"] = p.confirmed_outcomes
        items.append(entry)
    return items


def _build_deterministic_comparisons(
    packet: EvidencePacket,
    opt: OptimizationResult,
    rules: QuestionRules,
    exp_stats: list | None = None,
) -> list[ComparisonEntry]:
    stat_by_id = {e.comparison_id: e for e in (exp_stats or [])}
    comps: list[ComparisonEntry] = []
    for ab in packet.completed_ab_tests:
        arm_ids = [a.arm_id for a in ab.arms]
        changed = [ab.arms[1].changed_element] if len(ab.arms) > 1 and ab.arms[1].changed_element else [ab.arms[0].changed_element]
        fixed = [ab.arms[0].held_fixed] if ab.arms[0].held_fixed else ["audience", "placement"]
        parts = []
        for a in ab.arms:
            parts.append(
                f"{a.arm_id} ({','.join(a.ad_ids)}): spend=${a.total_spend_usd}, "
                f"outcomes={a.confirmed_outcomes}, primary={a.primary_metric.value} ({a.primary_metric.status}), "
                f"secondary={a.secondary_metric.value}% (meets_limit={a.secondary_metric.meets_limit})"
            )
        stat_note = stat_by_id[ab.comparison_id].note if ab.comparison_id in stat_by_id else ""
        finding_text = "; ".join(parts) + (f" [{stat_note}]" if stat_note else "")
        comps.append(
            ComparisonEntry(
                status="analyzed",
                comparison_id=ab.comparison_id,
                arms=arm_ids,
                varied=[c for c in changed if c],
                held_fixed=[f for f in fixed if f],
                finding=finding_text,
            )
        )

    if rules.asks_for_test_proposal or (not comps and packet.video_segments):
        est_cost = rules.test_cost_spec.total_estimated_cost_usd
        avail = opt.unallocated_budget_usd
        fits_budget = (est_cost <= avail) if est_cost is not None else None
        comps.append(
            ComparisonEntry(
                status="proposed",
                comparison_id=None,
                arms=["current creative", "proposed variant"],
                varied=["creative element"],
                held_fixed=["target audience", "placement", "offer", "CTA"],
                decision_rule=(
                    f"Switch if the variant improves {packet.request.objective} while keeping "
                    f"{packet.request.secondary_metric} {packet.request.secondary_operator} "
                    f"{packet.request.secondary_limit_pct}% after settlement."
                ),
                estimated_cost_usd=est_cost,
                available_for_test_usd=avail if est_cost is not None else None,
                fits_budget=fits_budget,
            )
        )
    return comps


def _build_deterministic_creative_recs(
    packet: EvidencePacket, rules: QuestionRules
) -> list[CreativeRecommendationEntry]:
    if not (packet.video_segments or rules.asks_for_new_creative or rules.asks_for_test_proposal):
        return []
    recs: list[CreativeRecommendationEntry] = []
    if packet.video_segments:
        # Pick segment with highest CTA click rate (or best retention after opening)
        best_seg = max(
            packet.video_segments,
            key=lambda s: (s.cta_click_rate_pct or 0.0, s.cta_clicks),
        )
        recs.append(
            CreativeRecommendationEntry(
                ad_variant_id=best_seg.ad_id,
                element="video opening",
                proposed_change=f"Test leading with the {best_seg.timestamp_label} segment where CTA engagement peaked.",
                reference=best_seg.timestamp_label,
                reason=f"Segment logged {best_seg.cta_clicks} CTA clicks ({best_seg.cta_click_rate_pct}% rate).",
                source_id=best_seg.segment_report_id,
            )
        )
    return recs


def _build_deterministic_rationale(
    packet: EvidencePacket, opt: OptimizationResult
) -> str:
    if opt.allocations:
        alloc_str = ", ".join(
            f"{a.ad_variant_id} in {a.scope['scope_id']} (${a.allocation_usd})"
            for a in opt.allocations
        )
        rej_str = ""
        if opt.rejected_reasons:
            sample_rej = list(opt.rejected_reasons.items())[:2]
            rej_str = " Excluded: " + "; ".join(f"{k[0]}/{k[1]} ({v})" for k, v in sample_rej) + "."
        return (
            f"Allocated to {alloc_str} to optimize {packet.request.objective} within "
            f"{packet.request.secondary_metric} {packet.request.secondary_operator} {packet.request.secondary_limit_pct}%. "
            f"Unallocated budget: ${opt.unallocated_budget_usd}.{rej_str}"
        )
    return (
        f"Left full ${opt.unallocated_budget_usd} unallocated because no eligible placement had confirmed "
        f"primary and secondary metrics meeting {packet.request.secondary_metric} "
        f"{packet.request.secondary_operator} {packet.request.secondary_limit_pct}% by {packet.request.as_of}."
    )


class CampaignAgent:
    """Runs the end-to-end decision pipeline for a single marketing request."""

    def __init__(
        self,
        store: ReadOnlyDataStore,
        media_indexer: MediaIndexer,
        llm_client: LLMClient | None = None,
        use_llm: bool = False,
    ) -> None:
        self.store = store
        self.media_indexer = media_indexer
        self.llm = llm_client
        self.use_llm = use_llm and bool(llm_client and llm_client.is_available)
        self._asset_cache: dict[str, object] = {}

    def run_case(self, request: MarketingRequest) -> tuple[CaseOutputRecord, EvidencePacket, OptimizationResult]:
        rules = parse_question(request, llm_client=self.llm, use_llm=self.use_llm)
        packet = build_evidence_packet(self.store, request)
        creative_profiles = {
            ad.ad_id: self.media_indexer.index_ad(ad, use_vlm=False)
            for ad in (packet.campaign_ads + packet.peer_ads)
        }
        asset_analyses = {}
        for ad in (packet.campaign_ads + packet.peer_ads):
            if ad.ad_id not in self._asset_cache:
                self._asset_cache[ad.ad_id] = analyze_creative_asset(ad, creative_profiles.get(ad.ad_id))
            asset_analyses[ad.ad_id] = self._asset_cache[ad.ad_id]
        opt = optimize_budget(packet, rules)

        exp_stats = [
            analyze_ab_experiment_statistics(ab, request.objective)
            for ab in packet.completed_ab_tests
        ]
        video_summaries = analyze_video_performance(packet.video_segments)
        fatigue_list = [
            detect_creative_fatigue(
                self.store.get_deliveries_for_scopes([p.scope_id], request.as_of),
                p.ad_id,
                p.scope_id,
            )
            for p in packet.ad_scope_performances
            if p.delivery_count >= 2
        ]

        decision_metrics = _build_decision_metrics_json(opt)
        comparisons = _build_deterministic_comparisons(packet, opt, rules, exp_stats=exp_stats)
        creative_recs = generate_creative_recommendations(
            packet=packet,
            rules=rules,
            confidence_map=opt.confidence_estimates,
            video_summaries=video_summaries,
            exp_stats=exp_stats,
            fatigue_list=fatigue_list,
        )
        rationale = _build_deterministic_rationale(packet, opt)
        evidence_refs = [
            EvidenceRefOutput(source_id=r.source_id, detail=r.detail)
            for r in packet.evidence_refs[:20]
        ]

        # Optional semantic enrichment via LLM (never alters allocations or deterministic metrics)
        if self.use_llm and self.llm:
            valid_source_ids = {r.source_id for r in packet.evidence_refs}
            prompt_payload = {
                "case_id": request.case_id,
                "question": request.question,
                "as_of": request.as_of,
                "decision_deadline": request.decision_deadline,
                "objective": request.objective,
                "budget_usd": request.budget_usd,
                "allocations": [a.model_dump() for a in opt.allocations],
                "unallocated_budget_usd": opt.unallocated_budget_usd,
                "rejected_reasons": {f"{k[0]}|{k[1]}": v for k, v in opt.rejected_reasons.items()},
                "decision_metrics": decision_metrics,
                "creative_profiles": {k: v.model_dump() for k, v in creative_profiles.items()},
                "completed_ab_tests": [c.model_dump() for c in packet.completed_ab_tests],
                "video_segments": [v.model_dump() for v in packet.video_segments],
                "valid_source_ids": sorted(valid_source_ids),
            }
            res = self.llm.chat_json(
                system_prompt=(
                    "You are a senior marketing analyst. Given verified allocations and metrics, "
                    "return JSON with keys: creative_recommendations (list), comparisons (list), "
                    "evidence_refs (list of {source_id, detail} using ONLY valid_source_ids), and rationale (concise string). "
                    "Never invent numbers or source_ids."
                ),
                user_prompt=json.dumps(prompt_payload, ensure_ascii=False),
            )
            if isinstance(res, dict):
                if isinstance(res.get("rationale"), str) and res["rationale"].strip():
                    rationale = res["rationale"].strip()
                if isinstance(res.get("evidence_refs"), list):
                    filtered_refs = [
                        EvidenceRefOutput(source_id=str(x["source_id"]), detail=str(x["detail"]))
                        for x in res["evidence_refs"]
                        if isinstance(x, dict)
                        and x.get("source_id") in valid_source_ids
                        and x.get("detail")
                    ]
                    if filtered_refs:
                        evidence_refs = filtered_refs
                if isinstance(res.get("creative_recommendations"), list) and res["creative_recommendations"]:
                    parsed_recs = []
                    for x in res["creative_recommendations"]:
                        if isinstance(x, dict) and x.get("element") and x.get("proposed_change"):
                            src = x.get("source_id")
                            if src and src not in valid_source_ids:
                                src = None
                            parsed_recs.append(
                                CreativeRecommendationEntry(
                                    ad_variant_id=x.get("ad_variant_id"),
                                    element=str(x["element"]),
                                    proposed_change=str(x["proposed_change"]),
                                    reference=x.get("reference"),
                                    reason=x.get("reason"),
                                    source_id=src,
                                )
                            )
                    if parsed_recs:
                        creative_recs = parsed_recs
                if isinstance(res.get("comparisons"), list) and res["comparisons"]:
                    parsed_comps = []
                    for x in res["comparisons"]:
                        if isinstance(x, dict) and x.get("status") in {"analyzed", "proposed"}:
                            try:
                                parsed_comps.append(ComparisonEntry(**x))
                            except Exception:
                                pass
                    if parsed_comps:
                        comparisons = parsed_comps

        output = CaseOutputRecord(
            case_id=request.case_id,
            allocations_json=opt.allocations,
            unallocated_budget_usd=opt.unallocated_budget_usd,
            decision_metrics_json=decision_metrics,
            creative_recommendations_json=creative_recs,
            comparisons_json=comparisons,
            evidence_refs_json=evidence_refs,
            rationale=rationale,
        )
        return output, packet, opt
