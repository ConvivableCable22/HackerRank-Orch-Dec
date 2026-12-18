"""Campaign context, scope eligibility, ad catalog, and effective ad-limit retrieval."""

from __future__ import annotations

from data_loader import ReadOnlyDataStore
from schemas import AdCreative, CampaignBrief, CaseScope, EffectiveAdLimit


def get_campaign_context(
    store: ReadOnlyDataStore, campaign_id: str
) -> tuple[CampaignBrief, list[AdCreative], list[AdCreative]]:
    """Return the campaign brief, campaign ads, and peer ads for a campaign."""
    brief = store.get_campaign_brief(campaign_id)
    all_ads = store.get_ads_for_campaign(campaign_id)
    campaign_ads = [a for a in all_ads if a.ad_source == "campaign"]
    peer_ads = [a for a in all_ads if a.ad_source == "peer"]
    return brief, campaign_ads, peer_ads


def get_partitioned_scopes(
    store: ReadOnlyDataStore, case_id: str
) -> tuple[list[CaseScope], list[CaseScope]]:
    """Return (eligible_scopes, ineligible_scopes) for a case_id."""
    scopes = store.get_case_scopes(case_id)
    eligible = [s for s in scopes if s.eligible]
    ineligible = [s for s in scopes if not s.eligible]
    return eligible, ineligible


def compute_effective_spend_cap(
    scope: CaseScope,
    ad_limit: EffectiveAdLimit | None,
) -> float | None:
    """Compute the strictest spend cap (USD) from scope and effective ad_limit."""
    if not scope.eligible:
        return 0.0
    caps: list[float] = []
    if scope.max_spend_usd is not None:
        caps.append(float(scope.max_spend_usd))
    if ad_limit is not None and ad_limit.max_spend_usd is not None:
        caps.append(float(ad_limit.max_spend_usd))
    return min(caps) if caps else None
