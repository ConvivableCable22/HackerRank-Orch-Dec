"""Centralized configuration, paths, database locations, and logging setup."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

# Repository & code directories
CODE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = CODE_DIR.parent
DATASET_DIR: Path = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"
CACHE_DIR: Path = CODE_DIR / "cache"
TRACES_DIR: Path = CODE_DIR / "traces"
EVALUATION_DIR: Path = CODE_DIR / "evaluation"

# Load .env if present (never log or expose secret values)
load_dotenv(REPO_ROOT / ".env")
load_dotenv(CODE_DIR / ".env")

# CSV files
MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV: Path = DATASET_DIR / "sample_output.csv"
OUTPUT_TEMPLATE_CSV: Path = DATASET_DIR / "output.csv"
FINAL_OUTPUT_CSV: Path = REPO_ROOT / "output.csv"

# SQLite database paths (read-only access enforced by data_loader)
DB_PATHS: dict[str, Path] = {
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

# Environment / API configuration (names only; values read at runtime)
OPENROUTER_API_KEY: str | None = os.environ.get("OPENROUTER_API_KEY")
ANTHROPIC_AUTH_TOKEN: str | None = os.environ.get("ANTHROPIC_AUTH_TOKEN")
ANTHROPIC_BASE_URL: str | None = os.environ.get("ANTHROPIC_BASE_URL")
GEMINI_API_KEY: str | None = os.environ.get("GEMINI_API_KEY")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for the deterministic data pipeline."""
    logger = logging.getLogger("orchestrate")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
