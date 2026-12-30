from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from harness.adapters.base import LLMResponse


class GeminiAdapter:
    """Zero-dependency remote adapter for Google Gemini REST API."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key not found. Set GEMINI_API_KEY or pass api_key=..."
            )

        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ]
        }
        if system:
            payload["systemInstruction"] = {
                "parts": [{"text": system}],
            }

        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"Gemini HTTP {exc.code} for model '{self.model}': {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Gemini connection failed for model '{self.model}': {exc}"
            ) from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        body = json.loads(raw_body)

        text_parts: list[str] = []
        candidates = body.get("candidates", [])
        if candidates:
            content = candidates[0].get("content", {})
            for part in content.get("parts", []):
                if "text" in part:
                    text_parts.append(part["text"])

        usage = body.get("usageMetadata", {})
        tokens_in = int(usage.get("promptTokenCount", 0))
        tokens_out = int(usage.get("candidatesTokenCount", 0))
        cached_in = int(usage.get("cachedContentTokenCount", 0))

        return LLMResponse(
            text="".join(text_parts).strip(),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(total_ms, 2),
            total_ms=round(total_ms, 2),
            model=self.model,
            cached_input_tokens=cached_in,
        )