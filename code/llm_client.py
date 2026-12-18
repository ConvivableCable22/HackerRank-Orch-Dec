"""Unified LLM/VLM client with OpenRouter & Anthropic support, retries, and token accounting."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import (
    ANTHROPIC_AUTH_TOKEN,
    ANTHROPIC_BASE_URL,
    OPENROUTER_API_KEY,
    TRACES_DIR,
    setup_logging,
)

logger = setup_logging()

# Approximate USD per 1M tokens for usage reporting
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "google/gemini-2.5-flash": (0.15, 0.60),
    "anthropic/claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


@dataclass
class UsageStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    per_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record(self, provider: str, model: str, inp: int, out: int) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        in_p, out_p = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
        cost = (inp * in_p + out * out_p) / 1_000_000.0
        self.estimated_cost_usd += cost
        key = f"{provider}:{model}"
        entry = self.per_model.setdefault(
            key, {"provider": provider, "model": model, "calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        entry["calls"] += 1
        entry["input_tokens"] += inp
        entry["output_tokens"] += out
        entry["cost_usd"] += cost


class LLMClient:
    """Resilient API client with automatic provider fallback and usage tracking."""

    def __init__(
        self,
        primary_model: str = "google/gemini-2.5-flash",
        fallback_model: str = "openai/gpt-4o-mini",
        timeout_sec: float = 45.0,
    ) -> None:
        self.openrouter_key = OPENROUTER_API_KEY or os.environ.get("OPENROUTER_API_KEY")
        self.anthropic_token = ANTHROPIC_AUTH_TOKEN or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        self.anthropic_base = (ANTHROPIC_BASE_URL or os.environ.get("ANTHROPIC_BASE_URL") or "").rstrip("/")
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout_sec = timeout_sec
        self.usage = UsageStats()

    @property
    def is_available(self) -> bool:
        return bool(self.openrouter_key or (self.anthropic_token and self.anthropic_base))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
    def _post_openrouter(self, model: str, messages: list[dict[str, Any]], json_mode: bool = True) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        u = data.get("usage", {})
        self.usage.record("openrouter", model, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))
        return data

    def chat_json(self, system_prompt: str, user_prompt: str, image_paths: list[Path] | None = None) -> dict[str, Any] | None:
        """Send a chat request expecting a JSON object response; returns None if offline or all providers fail."""
        if not self.openrouter_key:
            return None

        user_content: Any
        if image_paths:
            parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for p in image_paths[:4]:
                if p.exists() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else f"image/{p.suffix.lower().lstrip('.')}"
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            user_content = parts
        else:
            user_content = user_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        for model in (self.primary_model, self.fallback_model):
            try:
                data = self._post_openrouter(model, messages, json_mode=True)
                content = data["choices"][0]["message"]["content"]
                # Strip markdown fences if model wrapped JSON
                text = content.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                return json.loads(text)
            except Exception as exc:
                logger.warning("LLM call failed for %s: %s", model, exc)
        return None

    def save_usage_log(self, filename: str = "usage_summary.json") -> Path:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TRACES_DIR / filename
        out_path.write_text(
            json.dumps(
                {
                    "calls": self.usage.calls,
                    "input_tokens": self.usage.input_tokens,
                    "output_tokens": self.usage.output_tokens,
                    "total_tokens": self.usage.input_tokens + self.usage.output_tokens,
                    "estimated_cost_usd": round(self.usage.estimated_cost_usd, 4),
                    "per_model": list(self.usage.per_model.values()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_path
