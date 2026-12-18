"""One-time creative & media indexer with local JSON caching and deterministic fallback."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from config import CACHE_DIR, setup_logging
from data_loader import ReadOnlyDataStore
from llm_client import LLMClient
from schemas import AdCreative, CreativeProfile

logger = setup_logging()


def _detect_language_from_copy(text: str) -> str:
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "ko"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    return "en"


def _deterministic_profile(ad: AdCreative) -> CreativeProfile:
    """Build a strictly grounded CreativeProfile without inventing visual attributes."""
    paths = [Path(p) for p in ad.resolved_media_paths]
    exts = {p.suffix.lower() for p in paths}
    if not paths:
        media_type = "text_only"
    elif ".mp4" in exts:
        media_type = "video"
    elif len(paths) > 1:
        media_type = "carousel"
    else:
        media_type = "image"

    dims: list[str] = []
    for p in paths:
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            try:
                with Image.open(p) as im:
                    dims.append(f"{im.width}x{im.height}")
            except Exception as exc:
                logger.warning("Failed to read image %s: %s", p, exc)

    lang = _detect_language_from_copy(ad.ad_copy)
    return CreativeProfile(
        ad_id=ad.ad_id,
        media_type=media_type,  # type: ignore[arg-type]
        file_count=len(paths),
        dimensions=dims,
        visual_theme=f"{media_type} creative ({len(paths)} asset(s))" if paths else "text-only ad",
        ocr_text="",
        messaging=ad.ad_copy,
        cta=ad.cta,
        language=lang,
        offer="",
        audience_cues=f"Brand={ad.brand}; source={ad.ad_source}",
        strengths_weaknesses="",
        indexed_by="deterministic_fallback",
    )


class MediaIndexer:
    """Indexes all 221 ads (88 media files) once and caches results to disk."""

    def __init__(self, cache_path: Path | None = None, llm_client: LLMClient | None = None) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_path = cache_path or (CACHE_DIR / "creative_cache.json")
        self.llm = llm_client
        self._cache: dict[str, CreativeProfile] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self._cache = {k: CreativeProfile(**v) for k, v in raw.items()}
            except Exception as exc:
                logger.warning("Failed to load creative cache (%s); starting fresh.", exc)
                self._cache = {}

    def _save_cache(self) -> None:
        data = {k: v.model_dump() for k, v in sorted(self._cache.items())}
        self.cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def index_ad(self, ad: AdCreative, use_vlm: bool = False) -> CreativeProfile:
        """Return cached CreativeProfile for ad_id, or index once."""
        if ad.ad_id in self._cache:
            return self._cache[ad.ad_id]

        profile = _deterministic_profile(ad)

        if use_vlm and self.llm and self.llm.is_available and profile.media_type in {"image", "carousel"}:
            img_paths = [Path(p) for p in ad.resolved_media_paths if Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if img_paths:
                res = self.llm.chat_json(
                    system_prompt=(
                        "You are a marketing creative analyst. Inspect the ad image(s) and copy. "
                        "Return JSON with keys: visual_theme, ocr_text, offer, audience_cues, strengths_weaknesses. "
                        "Never invent details not visible in the image or copy."
                    ),
                    user_prompt=f"Brand: {ad.brand}\nCopy: {ad.ad_copy}\nCTA: {ad.cta}",
                    image_paths=img_paths,
                )
                if isinstance(res, dict):
                    profile.visual_theme = str(res.get("visual_theme") or profile.visual_theme)
                    profile.ocr_text = str(res.get("ocr_text") or "")
                    profile.offer = str(res.get("offer") or "")
                    profile.audience_cues = str(res.get("audience_cues") or profile.audience_cues)
                    profile.strengths_weaknesses = str(res.get("strengths_weaknesses") or "")
                    profile.indexed_by = "vlm"

        self._cache[ad.ad_id] = profile
        return profile

    def index_all(self, store: ReadOnlyDataStore, use_vlm: bool = False) -> dict[str, CreativeProfile]:
        """Index all ads in ads.sqlite once and persist cache."""
        ads = store.get_all_ads()
        for ad in ads:
            self.index_ad(ad, use_vlm=use_vlm)
        self._save_cache()
        return self._cache
