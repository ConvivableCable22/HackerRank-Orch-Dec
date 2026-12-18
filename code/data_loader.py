"""Read-only data loader for CSVs, campaign briefs, and all 8 SQLite databases."""

from __future__ import annotations

import csv
import re
import sqlite3
from contextlib import nullcontext
from pathlib import Path

from config import (
    CAMPAIGN_BRIEFS_DIR,
    DATASET_DIR,
    DB_PATHS,
    MARKETING_REQUESTS_CSV,
    SAMPLE_MARKETING_REQUESTS_CSV,
    setup_logging,
)
from schemas import (
    AdCreative,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    EffectiveAdLimit,
    MarketingRequest,
    MetricStatus,
)

logger = setup_logging()


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def is_on_or_before(date_str: str | None, as_of: str) -> bool:
    """Return True if date_str (YYYY-MM-DD) is present and <= as_of."""
    if not date_str:
        return False
    return date_str.strip() <= as_of.strip()


def classify_report_status(
    value: int | float | None,
    reported_on: str | None,
    settles_on: str | None,
    as_of: str,
    denominator: int | None = None,
) -> tuple[MetricStatus, str | None]:
    """Centralized temporal & completeness status classifier.

    Rules:
    - If reported_on > as_of: report is not yet visible at cutoff -> 'unavailable' (or excluded by query).
    - If settles_on is present and settles_on > as_of: report is 'pending' until settles_on.
    - If value is None: report is 'pending' (awaiting settlement/count).
    - If denominator is 0: 'unavailable' (zero denominator).
    - Otherwise: 'confirmed'.
    """
    if not reported_on or reported_on > as_of:
        return "unavailable", f"Not reported by as_of ({as_of}); reported_on={reported_on}."
    if settles_on and settles_on > as_of:
        return "pending", f"Settles on {settles_on}, after as_of ({as_of})."
    if value is None:
        reason = (
            f"Count is pending; settles on {settles_on}."
            if settles_on
            else "Count is null/pending at reporting cutoff."
        )
        return "pending", reason
    if denominator is not None and denominator == 0:
        return "unavailable", "Denominator is zero."
    return "confirmed", None


class ReadOnlyDataStore:
    """Provides parameterized, read-only access to all hackathon datasets."""

    def __init__(self, db_paths: dict[str, Path] | None = None) -> None:
        self.db_paths = db_paths or DB_PATHS
        self._brief_cache: dict[str, CampaignBrief] | None = None
        self._ads_by_campaign_cache: dict[str, list[AdCreative]] | None = None
        self._conns: dict[str, sqlite3.Connection] = {}

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _connect(self, db_key: str) -> nullcontext[sqlite3.Connection]:
        if db_key not in self.db_paths:
            raise KeyError(f"Unknown database key: {db_key}")
        conn = self._conns.get(db_key)
        if conn is None:
            path = self.db_paths[db_key]
            if not path.exists():
                raise FileNotFoundError(f"Database not found: {path}")
            uri = f"file:{path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            self._conns[db_key] = conn
        return nullcontext(conn)

    def verify_databases(self) -> dict[str, int]:
        """Verify all 8 SQLite databases are readable and return table row counts."""
        counts: dict[str, int] = {}
        for key in self.db_paths:
            with self._connect(key) as conn:
                tables = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                ]
                if not tables:
                    raise RuntimeError(f"No tables found in {key}")
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tables[0]}").fetchone()[0]
                counts[key] = int(cnt)
        return counts

    def load_requests(self, sample: bool = False) -> list[MarketingRequest]:
        """Load marketing requests from CSV."""
        csv_path = SAMPLE_MARKETING_REQUESTS_CSV if sample else MARKETING_REQUESTS_CSV
        if not csv_path.exists():
            raise FileNotFoundError(f"Requests CSV not found: {csv_path}")
        requests: list[MarketingRequest] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                requests.append(
                    MarketingRequest(
                        case_id=row["case_id"].strip(),
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=row["as_of"].strip(),
                        decision_deadline=row["decision_deadline"].strip(),
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"].strip(),  # type: ignore[arg-type]
                        success_event=row["success_event"].strip(),
                        outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=row["secondary_operator"].strip(),  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
                )
        return requests

    def load_all_campaign_briefs(self) -> dict[str, CampaignBrief]:
        """Load and index all 30 campaign briefs by campaign_id."""
        if self._brief_cache is not None:
            return self._brief_cache
        briefs: dict[str, CampaignBrief] = {}
        for md_path in sorted(CAMPAIGN_BRIEFS_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m_id = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
            if not m_id:
                raise ValueError(f"Missing Campaign ID in brief: {md_path}")
            cid = m_id.group(1).strip()
            first_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_path.stem
            briefs[cid] = CampaignBrief(
                campaign_id=cid,
                title=first_line,
                file_path=str(md_path),
                raw_markdown=text,
            )
        self._brief_cache = briefs
        return briefs

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        briefs = self.load_all_campaign_briefs()
        if campaign_id not in briefs:
            raise KeyError(f"Campaign brief not found for {campaign_id}")
        return briefs[campaign_id]

    def get_case_scopes(self, case_id: str) -> list[CaseScope]:
        with self._connect("case_scopes") as conn:
            rows = conn.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform,
                       channel, device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE case_id = ?
                ORDER BY scope_id
                """,
                (case_id,),
            ).fetchall()
        return [
            CaseScope(
                scope_id=r["scope_id"],
                case_id=r["case_id"],
                country=r["country"],
                region=r["region"],
                audience=r["audience"],
                platform=r["platform"],
                channel=r["channel"],
                device=r["device"],
                os=r["os"],
                language=r["language"],
                age_band=r["age_band"],
                eligible=bool(r["eligible"]),
                max_spend_usd=r["max_spend_usd"],
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_ad_creative(r: sqlite3.Row) -> AdCreative:
        raw_mp = r["media_path"] or ""
        parts = [p.strip() for p in raw_mp.splitlines() if p.strip()]
        resolved: list[str] = []
        missing: list[str] = []
        for p in parts:
            candidate = DATASET_DIR / p
            if candidate.exists():
                resolved.append(str(candidate))
            else:
                missing.append(p)
        return AdCreative(
            ad_id=r["ad_id"],
            campaign_id=r["campaign_id"],
            ad_copy=r["ad_copy"] or "",
            cta=r["cta"] or "",
            media_paths=parts,
            resolved_media_paths=resolved,
            missing_media_paths=missing,
            ad_source=r["ad_source"],
            brand=r["brand"] or "",
        )

    def get_all_ads(self) -> list[AdCreative]:
        with self._connect("ads") as conn:
            rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads ORDER BY ad_id"
            ).fetchall()
        return [self._row_to_ad_creative(r) for r in rows]

    def get_ads_for_campaign(self, campaign_id: str) -> list[AdCreative]:
        if self._ads_by_campaign_cache is None:
            by_camp: dict[str, list[AdCreative]] = {}
            for ad in self.get_all_ads():
                by_camp.setdefault(ad.campaign_id, []).append(ad)
            self._ads_by_campaign_cache = by_camp
        return self._ads_by_campaign_cache.get(campaign_id, [])

    def get_effective_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], EffectiveAdLimit]:
        """Return the latest valid ad_limit per (scope_id, ad_id) as of `as_of`."""
        if not scope_ids:
            return {}
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("ad_limits") as conn:
            rows = conn.execute(
                f"""
                SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                       effective_on, reported_on, reason
                FROM ad_limits
                WHERE scope_id IN ({placeholders})
                  AND reported_on <= ?
                  AND effective_on <= ?
                ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                """,
                (*scope_ids, as_of, as_of),
            ).fetchall()
        limits: dict[tuple[str, str], EffectiveAdLimit] = {}
        for r in rows:
            key = (r["scope_id"], r["ad_id"])
            if key not in limits:
                limits[key] = EffectiveAdLimit(
                    limit_id=r["limit_id"],
                    scope_id=r["scope_id"],
                    ad_id=r["ad_id"],
                    max_spend_usd=r["max_spend_usd"],
                    remaining_capacity=r["remaining_capacity"],
                    effective_on=r["effective_on"],
                    reported_on=r["reported_on"],
                    reason=r["reason"] or "",
                    source_id=r["limit_id"],
                )
        return limits

    def get_deliveries_for_scopes(
        self, scope_ids: list[str], as_of: str
    ) -> list[DeliveryRecord]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("delivery_report") as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, scope_id, ad_id, delivery_date,
                       impressions, clicks, interactions, video_starts, spend_usd
                FROM delivery_report
                WHERE scope_id IN ({placeholders})
                  AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def get_deliveries_by_ids(
        self, delivery_ids: list[str], as_of: str
    ) -> list[DeliveryRecord]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("delivery_report") as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, scope_id, ad_id, delivery_date,
                       impressions, clicks, interactions, video_starts, spend_usd
                FROM delivery_report
                WHERE delivery_id IN ({placeholders})
                  AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def get_latest_outcome_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> list[sqlite3.Row]:
        """Return the latest snapshot per (delivery_id, event) visible by as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("outcome_reports") as conn:
            rows = conn.execute(
                f"""
                SELECT report_id, delivery_id, event, stage, count,
                       reported_on, settles_on, measurement_definition
                FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        latest: dict[tuple[str, str], sqlite3.Row] = {}
        for r in rows:
            key = (r["delivery_id"], r["event"])
            if key not in latest:
                latest[key] = r
        return list(latest.values())

    def get_latest_secondary_reports(
        self, delivery_ids: list[str], metric: str, as_of: str
    ) -> list[sqlite3.Row]:
        """Return the latest snapshot per (delivery_id, metric) visible by as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("secondary_reports") as conn:
            rows = conn.execute(
                f"""
                SELECT report_id, delivery_id, metric, numerator, denominator,
                       window_days, reported_on, settles_on
                FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                  AND metric = ?
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, metric, as_of),
            ).fetchall()
        latest: dict[tuple[str, str], sqlite3.Row] = {}
        for r in rows:
            key = (r["delivery_id"], r["metric"])
            if key not in latest:
                latest[key] = r
        return list(latest.values())

    def get_ab_tests_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[sqlite3.Row]:
        """Return all ab_tests rows for any comparison touching these deliveries, visible by as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("ab_tests") as conn:
            comp_ids = [
                r[0]
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT comparison_id
                    FROM ab_tests
                    WHERE delivery_id IN ({placeholders})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
            if not comp_ids:
                return []
            c_placeholders = ",".join("?" for _ in comp_ids)
            return conn.execute(
                f"""
                SELECT comparison_id, arm_id, delivery_id, assignment_method,
                       changed_element, held_fixed, reported_on
                FROM ab_tests
                WHERE comparison_id IN ({c_placeholders})
                  AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                (*comp_ids, as_of),
            ).fetchall()

    def get_video_segments_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[sqlite3.Row]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("video_segment_metrics") as conn:
            return conn.execute(
                f"""
                SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                       playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms
                """,
                (*delivery_ids, as_of),
            ).fetchall()
