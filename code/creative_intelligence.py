"""Evidence-driven creative intelligence: asset, experiment, video, and fatigue analysis."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image

from confidence_estimator import ConfidenceEstimate, wilson_confidence_interval
from schemas import (
    AbComparisonEvidence,
    AdCreative,
    AdScopePerformance,
    CreativeProfile,
    CreativeRecommendationEntry,
    DeliveryRecord,
    EvidencePacket,
    QuestionRules,
    VideoSegmentEvidence,
)

_OFFER_RE = re.compile(
    r"(\$\d+(?:\.\d+)?(?:\s*off)?|\d+%\s*off|free\s+\w+|trial|bonus|credit|discount)",
    re.IGNORECASE,
)


@dataclass
class CreativeAssetAnalysis:
    ad_id: str
    creative_format: Literal["image", "carousel", "video", "text_only"]
    has_accessible_media: bool
    dimensions: list[str] = field(default_factory=list)
    dominant_colors: list[str] = field(default_factory=list)
    language: str = "en"
    cta: str = ""
    has_cta: bool = False
    offer_claims: list[str] = field(default_factory=list)
    copy_length: int = 0
    creative_completeness_score: float = 0.0
    vlm_validated: bool = False
    note: str = ""


@dataclass
class ExperimentStatResult:
    comparison_id: str
    status: Literal["clear_winner", "uncertain", "incomplete", "invalid"]
    winner_arm_id: str | None = None
    winner_ad_ids: list[str] = field(default_factory=list)
    z_score: float | None = None
    arm_summaries: list[dict] = field(default_factory=list)
    note: str = ""


@dataclass
class VideoIntelligenceSummary:
    ad_id: str
    delivery_id: str
    segment_count: int
    total_duration_ms: int
    opening_retention_pct: float | None = None
    peak_cta_segment_id: str | None = None
    peak_cta_timestamp: str | None = None
    peak_cta_clicks: int = 0
    peak_cta_rate_pct: float | None = None
    max_dropoff_timestamp: str | None = None
    note: str = ""


@dataclass
class FatigueAssessment:
    ad_id: str
    scope_id: str
    status: Literal["consistent", "gradual_decline", "sudden_decline", "insufficient_evidence"]
    observation_count: int
    ctr_change_pct: float | None = None
    note: str = ""


def _extract_dominant_color_name(img_path: Path) -> str | None:
    """Extract a simple dominant color label from an accessible image without inventing details."""
    try:
        with Image.open(img_path) as im:
            small = im.convert("RGB").resize((16, 16))
            pixels = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
        r = sum(p[0] for p in pixels) / len(pixels)
        g = sum(p[1] for p in pixels) / len(pixels)
        b = sum(p[2] for p in pixels) / len(pixels)
        if max(r, g, b) < 60:
            return "dark"
        if min(r, g, b) > 200:
            return "light"
        if r >= g + 30 and r >= b + 30:
            return "warm-red"
        if b >= r + 30 and b >= g + 20:
            return "cool-blue"
        if g >= r + 25 and g >= b + 25:
            return "green"
        return "neutral"
    except Exception:
        return None


def validate_vlm_profile(profile: CreativeProfile) -> bool:
    """Validate untrusted VLM output; return False if malformed or empty."""
    if profile.indexed_by != "vlm":
        return False
    if not profile.visual_theme.strip():
        return False
    return True


def analyze_creative_asset(
    ad: AdCreative,
    profile: CreativeProfile | None = None,
    extract_colors: bool = False,
) -> CreativeAssetAnalysis:
    """Extract deterministic visual, text, and format attributes from actual asset data."""
    paths = [Path(p) for p in ad.resolved_media_paths if Path(p).exists()]
    exts = {p.suffix.lower() for p in paths}
    if not paths:
        fmt: Literal["image", "carousel", "video", "text_only"] = "text_only"
    elif ".mp4" in exts:
        fmt = "video"
    elif len(paths) > 1:
        fmt = "carousel"
    else:
        fmt = "image"

    dims = list(profile.dimensions) if profile else []
    colors: list[str] = []
    if extract_colors and paths and fmt in {"image", "carousel"}:
        for p in paths[:2]:
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                c = _extract_dominant_color_name(p)
                if c:
                    colors.append(c)

    copy = (ad.ad_copy or "").strip()
    cta = (ad.cta or "").strip()
    offers = [m.group(0) for m in _OFFER_RE.finditer(copy)]
    lang = profile.language if profile and profile.language else "en"

    # Completeness reflects metadata & asset availability, NOT campaign effectiveness
    completeness = 0.0
    if copy:
        completeness += 0.35
    if cta:
        completeness += 0.25
    if paths:
        completeness += 0.30
    if offers:
        completeness += 0.10

    vlm_ok = validate_vlm_profile(profile) if profile else False
    note = ""
    if ad.missing_media_paths:
        note = f"{len(ad.missing_media_paths)} media path(s) missing or inaccessible."
    elif not paths:
        note = "Text-only creative or no media file attached."

    return CreativeAssetAnalysis(
        ad_id=ad.ad_id,
        creative_format=fmt,
        has_accessible_media=len(paths) > 0,
        dimensions=dims,
        dominant_colors=colors,
        language=lang,
        cta=cta,
        has_cta=bool(cta),
        offer_claims=offers,
        copy_length=len(copy),
        creative_completeness_score=round(completeness, 2),
        vlm_validated=vlm_ok,
        note=note,
    )


def analyze_ab_experiment_statistics(
    ab: AbComparisonEvidence,
    objective: str,
) -> ExperimentStatResult:
    """Evaluate A/B comparison with Wilson CIs and two-proportion z-test without false certainty."""
    if len(ab.arms) < 2:
        return ExperimentStatResult(
            comparison_id=ab.comparison_id,
            status="incomplete",
            note="Fewer than 2 arms present; cannot establish a valid comparison.",
        )

    if not ab.is_valid_comparison:
        return ExperimentStatResult(
            comparison_id=ab.comparison_id,
            status="incomplete",
            note=ab.notes or "One or more arms have pending or unavailable outcomes.",
        )

    arm_summaries: list[dict] = []
    passing_arms = []
    for a in ab.arms:
        outcomes = int(a.confirmed_outcomes or 0)
        # Use secondary denominator as cohort size if available, else spend-proxy trials
        trials = int(a.secondary_metric.denominator or 0)
        ci = wilson_confidence_interval(outcomes, trials) if trials >= outcomes and trials > 0 else None
        meets = a.secondary_metric.meets_limit is True
        summary = {
            "arm_id": a.arm_id,
            "ad_ids": a.ad_ids,
            "spend_usd": a.total_spend_usd,
            "outcomes": outcomes,
            "primary_value": a.primary_metric.value,
            "secondary_value": a.secondary_metric.value,
            "meets_limit": meets,
            "wilson_ci": ci,
        }
        arm_summaries.append(summary)
        if meets and a.primary_metric.value is not None:
            passing_arms.append((a, summary))

    if not passing_arms:
        return ExperimentStatResult(
            comparison_id=ab.comparison_id,
            status="uncertain",
            arm_summaries=arm_summaries,
            note="No arm passed the secondary metric limit.",
        )

    if len(passing_arms) == 1:
        win_arm, _ = passing_arms[0]
        return ExperimentStatResult(
            comparison_id=ab.comparison_id,
            status="clear_winner",
            winner_arm_id=win_arm.arm_id,
            winner_ad_ids=win_arm.ad_ids,
            arm_summaries=arm_summaries,
            note=f"{win_arm.arm_id} is the only arm passing the secondary limit.",
        )

    # Compare top two passing arms statistically
    reverse = objective in {"net_value", "max_confirmed_outcomes"}
    passing_arms.sort(key=lambda x: float(x[0].primary_metric.value or 0.0), reverse=reverse)
    a1, s1 = passing_arms[0]
    a2, s2 = passing_arms[1]

    y1, n1 = s1["outcomes"], int(a1.secondary_metric.denominator or 0)
    y2, n2 = s2["outcomes"], int(a2.secondary_metric.denominator or 0)
    z_score: float | None = None
    if n1 > 0 and n2 > 0 and y1 <= n1 and y2 <= n2:
        p_pool = (y1 + y2) / (n1 + n2)
        se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
        z_score = round(((y1 / n1) - (y2 / n2)) / se, 3)

    if z_score is not None and abs(z_score) < 1.96:
        return ExperimentStatResult(
            comparison_id=ab.comparison_id,
            status="uncertain",
            z_score=z_score,
            arm_summaries=arm_summaries,
            note=f"Difference between {a1.arm_id} and {a2.arm_id} is not statistically significant at 95% (z={z_score}).",
        )

    return ExperimentStatResult(
        comparison_id=ab.comparison_id,
        status="clear_winner",
        winner_arm_id=a1.arm_id,
        winner_ad_ids=a1.ad_ids,
        z_score=z_score,
        arm_summaries=arm_summaries,
        note=f"{a1.arm_id} leads on {objective} while meeting secondary limit.",
    )


def analyze_video_performance(
    segments: list[VideoSegmentEvidence],
) -> list[VideoIntelligenceSummary]:
    """Summarize video segment retention, drop-off, and CTA peaks per delivery."""
    if not segments:
        return []
    by_del: dict[str, list[VideoSegmentEvidence]] = {}
    for s in segments:
        by_del.setdefault(s.delivery_id, []).append(s)

    summaries: list[VideoIntelligenceSummary] = []
    for del_id, segs in sorted(by_del.items()):
        segs_sorted = sorted(segs, key=lambda x: x.segment_start_ms)
        total_dur = max(s.segment_end_ms for s in segs_sorted) - min(s.segment_start_ms for s in segs_sorted)
        opening_ret = segs_sorted[0].retention_pct
        peak = max(segs_sorted, key=lambda s: (s.cta_click_rate_pct or 0.0, s.cta_clicks))
        worst_drop = min(
            segs_sorted,
            key=lambda s: s.retention_pct if s.retention_pct is not None else 100.0,
        )
        summaries.append(
            VideoIntelligenceSummary(
                ad_id=segs_sorted[0].ad_id,
                delivery_id=del_id,
                segment_count=len(segs_sorted),
                total_duration_ms=total_dur,
                opening_retention_pct=opening_ret,
                peak_cta_segment_id=peak.segment_report_id,
                peak_cta_timestamp=peak.timestamp_label,
                peak_cta_clicks=peak.cta_clicks,
                peak_cta_rate_pct=peak.cta_click_rate_pct,
                max_dropoff_timestamp=worst_drop.timestamp_label,
                note=(
                    f"Peak CTA at {peak.timestamp_label} ({peak.cta_clicks} clicks); "
                    "segment engagement does not establish conversion causality."
                ),
            )
        )
    return summaries


def detect_creative_fatigue(
    deliveries: list[DeliveryRecord],
    ad_id: str,
    scope_id: str,
) -> FatigueAssessment:
    """Detect CTR/engagement decline across >=2 time-ordered deliveries in the same scope."""
    pts = sorted(
        [d for d in deliveries if d.ad_id == ad_id and d.scope_id == scope_id and d.impressions > 0],
        key=lambda d: (d.delivery_date, d.delivery_id),
    )
    if len(pts) < 2:
        return FatigueAssessment(
            ad_id=ad_id,
            scope_id=scope_id,
            status="insufficient_evidence",
            observation_count=len(pts),
            note="Fewer than 2 time-series deliveries in scope; cannot distinguish fatigue from baseline noise.",
        )

    ctrs = [d.clicks / d.impressions for d in pts]
    first_ctr, last_ctr = ctrs[0], ctrs[-1]
    if first_ctr <= 0:
        return FatigueAssessment(
            ad_id=ad_id,
            scope_id=scope_id,
            status="insufficient_evidence",
            observation_count=len(pts),
            note="Initial CTR is zero; relative decline undefined.",
        )

    rel_change_pct = round(((last_ctr - first_ctr) / first_ctr) * 100.0, 2)
    if rel_change_pct <= -35.0:
        status: Literal["consistent", "gradual_decline", "sudden_decline", "insufficient_evidence"] = "sudden_decline"
        note = f"CTR dropped {rel_change_pct}% from {pts[0].delivery_date} to {pts[-1].delivery_date}; investigate creative fatigue vs seasonal/audience shifts."
    elif rel_change_pct <= -15.0:
        status = "gradual_decline"
        note = f"CTR declined {rel_change_pct}% across {len(pts)} deliveries; monitor for creative fatigue."
    else:
        status = "consistent"
        note = f"CTR remained stable ({rel_change_pct:+.1f}% change across {len(pts)} deliveries)."

    return FatigueAssessment(
        ad_id=ad_id,
        scope_id=scope_id,
        status=status,
        observation_count=len(pts),
        ctr_change_pct=rel_change_pct,
        note=note,
    )


def generate_creative_recommendations(
    packet: EvidencePacket,
    rules: QuestionRules,
    confidence_map: dict[tuple[str, str], ConfidenceEstimate],
    video_summaries: list[VideoIntelligenceSummary],
    exp_stats: list[ExperimentStatResult],
    fatigue_list: list[FatigueAssessment],
) -> list[CreativeRecommendationEntry]:
    """Generate specific, evidence-grounded, non-causal creative recommendations."""
    recs: list[CreativeRecommendationEntry] = []

    # 1. Video segment opening recommendations
    if video_summaries and (packet.video_segments or rules.asks_for_test_proposal or rules.asks_for_new_creative):
        best_vid = max(video_summaries, key=lambda v: (v.peak_cta_rate_pct or 0.0, v.peak_cta_clicks))
        if best_vid.peak_cta_segment_id and best_vid.peak_cta_timestamp:
            recs.append(
                CreativeRecommendationEntry(
                    ad_variant_id=best_vid.ad_id,
                    element="video opening",
                    proposed_change=f"Test leading with the {best_vid.peak_cta_timestamp} segment where CTA engagement peaked.",
                    reference=best_vid.peak_cta_timestamp,
                    reason=(
                        f"Segment logged {best_vid.peak_cta_clicks} CTA clicks "
                        f"({best_vid.peak_cta_rate_pct}% rate). Engagement suggests a testable hook; verify with qualifying outcomes."
                    ),
                    source_id=best_vid.peak_cta_segment_id,
                )
            )

    # 2. Creative fatigue alerts (only when >=2 time-series deliveries show decline)
    for fat in fatigue_list:
        if fat.status in {"gradual_decline", "sudden_decline"}:
            recs.append(
                CreativeRecommendationEntry(
                    ad_variant_id=fat.ad_id,
                    element="creative refresh",
                    proposed_change=f"Investigate {fat.status.replace('_', ' ')} in {fat.scope_id} and test a refreshed hook/CTA.",
                    reference=f"{fat.ctr_change_pct}% CTR change across {fat.observation_count} deliveries",
                    reason=fat.note,
                    source_id=fat.scope_id,
                )
            )

    # 3. Uncertain or incomplete A/B experiments -> recommend collecting more data
    for exp in exp_stats:
        if exp.status == "uncertain" and (rules.asks_for_test_proposal or rules.asks_for_completed_comparison):
            recs.append(
                CreativeRecommendationEntry(
                    ad_variant_id=None,
                    element="experiment sample size",
                    proposed_change="Collect additional settled deliveries before declaring a creative winner.",
                    reference=exp.comparison_id,
                    reason=exp.note,
                    source_id=exp.comparison_id,
                )
            )

    # 4. Peer benchmark inspiration when new creative requested and no video rec was emitted
    if rules.asks_for_new_creative and not recs and packet.peer_ads:
        peer = packet.peer_ads[0]
        recs.append(
            CreativeRecommendationEntry(
                ad_variant_id=None,
                element="new creative concept",
                proposed_change=f"Test an ad concept inspired by peer {peer.brand} positioning with CTA '{peer.cta or 'Learn More'}', adapted to client offer.",
                reference=peer.ad_id,
                reason="Peer creative benchmark surfaced; validate with a controlled A/B test on primary and secondary metrics.",
                source_id=peer.ad_id,
            )
        )

    return recs
