from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from harness.adapters.base import LLMResponse


class OpenAIAdapter:
    """Zero-dependency remote adapter for OpenAI-compatible Chat Completions APIs."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "OpenAI API key not found. Set OPENAI_API_KEY or pass api_key=..."
            )

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"OpenAI HTTP {exc.code} for model '{self.model}': {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"OpenAI connection failed for model '{self.model}': {exc}"
            ) from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        body = json.loads(raw_body)

        choices = body.get("choices", [])
        text = choices[0]["message"]["content"] if choices else ""

        usage = body.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        prompt_details = usage.get("prompt_tokens_details", {}) or {}
        cached_in = int(prompt_details.get("cached_tokens", 0))

        return LLMResponse(
            text=text.strip(),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(total_ms, 2),
            total_ms=round(total_ms, 2),
            model=self.model,
            cached_input_tokens=cached_in,
        )