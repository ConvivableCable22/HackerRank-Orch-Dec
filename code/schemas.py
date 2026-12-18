"""Pydantic v2 schemas for requests, campaign context, metrics, and EvidencePackets."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    campaign_id: str
    title: str
    file_path: str
    raw_markdown: str


class CaseScope(BaseModel):
    scope_id: str
    case_id: str
    country: str | None = None
    region: str | None = None
    audience: str | None = None
    platform: str | None = None
    channel: str | None = None
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: bool
    max_spend_usd: float | None = None


class AdCreative(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str
    media_paths: list[str] = Field(default_factory=list)
    resolved_media_paths: list[str] = Field(default_factory=list)
    missing_media_paths: list[str] = Field(default_factory=list)
    ad_source: Literal["campaign", "peer"]
    brand: str


class EffectiveAdLimit(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str
    source_id: str


class DeliveryRecord(BaseModel):
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int
    video_starts: int | None = None
    spend_usd: float


class OutcomeSnapshot(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None
    status: MetricStatus
    pending_reason: str | None = None


class SecondarySnapshot(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int
    window_days: int
    reported_on: str
    settles_on: str | None = None
    status: MetricStatus
    pending_reason: str | None = None


class PrimaryMetricResult(BaseModel):
    name: str
    value: float | int | None = None
    unit: Literal["USD", "count"]
    status: MetricStatus
    note: str | None = None


class SecondaryMetricResult(BaseModel):
    name: str
    value: float | None = None
    unit: Literal["percent"] = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None
    note: str | None = None


class AdScopePerformance(BaseModel):
    ad_id: str
    scope_id: str
    ad_source: Literal["campaign", "peer"]
    eligible: bool
    scope_max_spend_usd: float | None = None
    effective_ad_limit: EffectiveAdLimit | None = None
    effective_max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    delivery_ids: list[str] = Field(default_factory=list)
    delivery_dates: list[str] = Field(default_factory=list)
    delivery_count: int = 0
    total_impressions: int = 0
    total_clicks: int = 0
    total_interactions: int = 0
    total_video_starts: int | None = None
    total_spend_usd: float = 0.0
    confirmed_outcomes: int | None = None
    funnel_totals: dict[str, int] = Field(default_factory=dict)
    outcome_snapshots: list[OutcomeSnapshot] = Field(default_factory=list)
    secondary_snapshots: list[SecondarySnapshot] = Field(default_factory=list)
    primary_metric: PrimaryMetricResult
    secondary_metric: SecondaryMetricResult
    evidence_quality: Literal["strong", "limited", "pending", "unavailable"]
    trend_note: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class AbTestArmResult(BaseModel):
    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    scope_ids: list[str]
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    total_spend_usd: float
    confirmed_outcomes: int | None = None
    primary_metric: PrimaryMetricResult
    secondary_metric: SecondaryMetricResult
    source_ids: list[str] = Field(default_factory=list)


class AbComparisonEvidence(BaseModel):
    comparison_id: str
    reported_on: str
    arms: list[AbTestArmResult]
    is_valid_comparison: bool
    notes: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class VideoSegmentEvidence(BaseModel):
    segment_report_id: str
    delivery_id: str
    ad_id: str
    scope_id: str
    segment_start_ms: int
    segment_end_ms: int
    timestamp_label: str
    playbacks_at_start: int
    playbacks_at_end: int
    retention_pct: float | None = None
    cta_clicks: int
    cta_click_rate_pct: float | None = None
    reported_on: str


class EvidenceRef(BaseModel):
    source_id: str
    source_type: str
    detail: str


class EvidencePacket(BaseModel):
    request: MarketingRequest
    campaign_brief: CampaignBrief
    eligible_scopes: list[CaseScope]
    ineligible_scopes: list[CaseScope]
    campaign_ads: list[AdCreative]
    peer_ads: list[AdCreative]
    ad_scope_performances: list[AdScopePerformance]
    ad_limits: list[EffectiveAdLimit]
    completed_ab_tests: list[AbComparisonEvidence]
    video_segments: list[VideoSegmentEvidence]
    evidence_refs: list[EvidenceRef]
    data_warnings: list[str] = Field(default_factory=list)


class CreativeProfile(BaseModel):
    ad_id: str
    media_type: Literal["image", "carousel", "video", "text_only"]
    file_count: int = 0
    dimensions: list[str] = Field(default_factory=list)
    visual_theme: str = ""
    ocr_text: str = ""
    messaging: str = ""
    cta: str = ""
    language: str = ""
    offer: str = ""
    audience_cues: str = ""
    strengths_weaknesses: str = ""
    indexed_by: Literal["vlm", "deterministic_fallback"] = "deterministic_fallback"


class DiscreteBlockRule(BaseModel):
    applies: bool = False
    block_size_usd: float | None = None
    per_ad_block_usd: dict[str, float] = Field(default_factory=dict)
    no_partial_blocks: bool = False
    max_blocks: int | None = None
    round_projected_down: bool = False


class TestCostSpec(BaseModel):
    arm_cost_usd: float | None = None
    num_arms: int = 2
    one_time_fee_usd: float = 0.0
    total_estimated_cost_usd: float | None = None
    delivery_days: int | None = None
    reporting_days: int | None = None
    result_needed_by: str | None = None


class QuestionRules(BaseModel):
    case_id: str
    per_ad_outcome_value_usd: dict[str, float] = Field(default_factory=dict)
    default_outcome_value_usd: float | None = None
    per_ad_incentive_cost_usd: dict[str, float] = Field(default_factory=dict)
    default_incentive_cost_usd: float | None = None
    effective_terms_date: str | None = None
    discrete_blocks: DiscreteBlockRule = Field(default_factory=DiscreteBlockRule)
    test_cost_spec: TestCostSpec = Field(default_factory=TestCostSpec)
    restricted_ad_ids: list[str] = Field(default_factory=list)
    restricted_scope_ids: list[str] = Field(default_factory=list)
    asks_for_new_creative: bool = False
    asks_for_test_proposal: bool = False
    asks_for_completed_comparison: bool = False
    ambiguous_notes: list[str] = Field(default_factory=list)
    parsed_by: Literal["deterministic", "hybrid_llm"] = "deterministic"


class AllocationEntry(BaseModel):
    ad_variant_id: str
    scope: dict[str, str]
    allocation_usd: float


class CreativeRecommendationEntry(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonEntry(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefOutput(BaseModel):
    source_id: str
    detail: str


class CaseOutputRecord(BaseModel):
    case_id: str
    allocations_json: list[AllocationEntry] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[dict] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationEntry] = Field(default_factory=list)
    comparisons_json: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefOutput] = Field(default_factory=list)
    rationale: str

