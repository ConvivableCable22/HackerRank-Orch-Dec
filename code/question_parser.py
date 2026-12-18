"""Deterministic + optional LLM parser for business rules embedded in request questions."""

from __future__ import annotations

import re

from llm_client import LLMClient
from schemas import DiscreteBlockRule, MarketingRequest, QuestionRules, TestCostSpec

# Regex patterns for verifiable deterministic extraction
_PER_AD_VALUE_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+(?:qualifying\s+)?(?:unit|order|item)\s+)?for\s+(ad_\d+)"
    r"|(ad_\d+)\s*(?:is|at|:|=|earns?|pays?)\s*\$([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_AND_AD_VALUE_RE = re.compile(
    r"and\s+\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+\w+\s+)?for\s+(ad_\d+)",
    re.IGNORECASE,
)
_BLOCK_SIZE_RE = re.compile(
    r"(?:one\s+(?:more\s+)?)?\$([0-9]+(?:\.[0-9]+)?)\s*(?:media\s+)?block",
    re.IGNORECASE,
)
_EFFECTIVE_DATE_RE = re.compile(r"effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", re.IGNORECASE)


def parse_question_deterministic(request: MarketingRequest) -> QuestionRules:
    """Extract verifiable business rules from request.question using deterministic patterns."""
    q = request.question
    rules = QuestionRules(
        case_id=request.case_id,
        default_outcome_value_usd=request.outcome_value_usd,
        default_incentive_cost_usd=request.incentive_cost_usd,
        parsed_by="deterministic",
    )

    # 1. Per-ad outcome values (e.g., "$22 per qualifying unit for ad_09 and $25 for ad_11")
    for m in _PER_AD_VALUE_RE.finditer(q):
        if m.group(1) and m.group(2):
            rules.per_ad_outcome_value_usd[m.group(2)] = float(m.group(1))
        elif m.group(3) and m.group(4):
            rules.per_ad_outcome_value_usd[m.group(3)] = float(m.group(4))
    for m in _AND_AD_VALUE_RE.finditer(q):
        rules.per_ad_outcome_value_usd[m.group(2)] = float(m.group(1))

    # 2. Effective terms date check
    m_eff = _EFFECTIVE_DATE_RE.search(q)
    if m_eff:
        rules.effective_terms_date = m_eff.group(1)
        if rules.effective_terms_date > request.as_of:
            rules.ambiguous_notes.append(
                f"Terms effective_on {rules.effective_terms_date} > as_of {request.as_of}."
            )

    # 3. Discrete block booking rules
    no_partial = bool(
        re.search(
            r"no\s+partial\s+blocks?|at\s+most\s+one\s+complete\s+block|just\s+one\s+.*block|full-budget\s+alternatives",
            q,
            re.I,
        )
    )
    round_down = bool(
        re.search(
            r"round\s+the\s+projected\s+count\s+down|round\s+down\s+to\s+a\s+whole|rounding\s+down",
            q,
            re.I,
        )
    )
    m_blk = _BLOCK_SIZE_RE.search(q)
    if no_partial or m_blk or round_down:
        blk_size = float(m_blk.group(1)) if m_blk else None
        max_b = 1 if re.search(r"one\s+(?:more\s+)?.*block|at\s+most\s+one", q, re.I) else None
        rules.discrete_blocks = DiscreteBlockRule(
            applies=no_partial or round_down,
            block_size_usd=blk_size,
            no_partial_blocks=no_partial,
            max_blocks=max_b,
            round_projected_down=round_down,
        )

    # 4. Intent flags for creative & A/B test sections
    rules.asks_for_test_proposal = bool(
        re.search(r"propose\s+a|follow-?up\s+test|future\s+test|what\s+to\s+test\s+next|test\s+with\s+a\s+timestamp", q, re.I)
    )
    rules.asks_for_completed_comparison = bool(
        re.search(r"completed\s+.*comparison|a/b\s+test|comparison", q, re.I)
    )
    rules.asks_for_new_creative = bool(
        re.search(r"new\s+creative|creative\s+brief|opening-?shot|opening\s+scene|edit", q, re.I)
    )

    if request.objective == "net_value" and request.outcome_value_usd is None and not rules.per_ad_outcome_value_usd:
        rules.ambiguous_notes.append(
            "net_value objective has no CSV outcome_value_usd and no regex-matched per-ad values."
        )

    return rules


def parse_question(
    request: MarketingRequest,
    llm_client: LLMClient | None = None,
    use_llm: bool = False,
) -> QuestionRules:
    """Parse question rules deterministically, invoking LLM only when ambiguity remains."""
    rules = parse_question_deterministic(request)

    needs_llm = bool(
        rules.ambiguous_notes
        or (rules.discrete_blocks.applies and not rules.discrete_blocks.block_size_usd)
    )
    if use_llm and needs_llm and llm_client and llm_client.is_available:
        res = llm_client.chat_json(
            system_prompt=(
                "Extract structured business rules from the marketing request question. "
                "Return JSON with keys: per_ad_outcome_value_usd (dict[str,float]), "
                "default_outcome_value_usd (float|null), per_ad_incentive_cost_usd (dict[str,float]), "
                "block_size_usd (float|null), no_partial_blocks (bool), round_projected_down (bool), "
                "test_arm_cost_usd (float|null), test_one_time_fee_usd (float). "
                "Never invent numbers not present in the question."
            ),
            user_prompt=(
                f"Objective: {request.objective}\nBudget: {request.budget_usd}\n"
                f"as_of: {request.as_of}\nQuestion: {request.question}"
            ),
        )
        if isinstance(res, dict):
            if isinstance(res.get("per_ad_outcome_value_usd"), dict):
                for k, v in res["per_ad_outcome_value_usd"].items():
                    if isinstance(v, (int, float)):
                        rules.per_ad_outcome_value_usd.setdefault(str(k), float(v))
            if isinstance(res.get("default_outcome_value_usd"), (int, float)) and rules.default_outcome_value_usd is None:
                rules.default_outcome_value_usd = float(res["default_outcome_value_usd"])
            if isinstance(res.get("block_size_usd"), (int, float)) and rules.discrete_blocks.block_size_usd is None:
                rules.discrete_blocks.block_size_usd = float(res["block_size_usd"])
                rules.discrete_blocks.applies = True
            if res.get("no_partial_blocks"):
                rules.discrete_blocks.no_partial_blocks = True
                rules.discrete_blocks.applies = True
            if res.get("round_projected_down"):
                rules.discrete_blocks.round_projected_down = True
            if isinstance(res.get("test_arm_cost_usd"), (int, float)):
                fee = float(res.get("test_one_time_fee_usd") or 0.0)
                arm_c = float(res["test_arm_cost_usd"])
                rules.test_cost_spec = TestCostSpec(
                    arm_cost_usd=arm_c,
                    one_time_fee_usd=fee,
                    total_estimated_cost_usd=round(2 * arm_c + fee, 2),
                )
            rules.parsed_by = "hybrid_llm"

    return rules
