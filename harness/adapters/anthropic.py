from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from harness.adapters.base import LLMResponse


class AnthropicAdapter:
    """Zero-dependency remote adapter for Anthropic Claude Messages API."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 1024,
        anthropic_version: str = "2023-06-01",
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.anthropic_version = anthropic_version
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY or pass api_key=..."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system

        url = f"{self.base_url}/messages"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.anthropic_version,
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
                f"Anthropic HTTP {exc.code} for model '{self.model}': {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Anthropic connection failed for model '{self.model}': {exc}"
            ) from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        body = json.loads(raw_body)

        text_parts = [
            block["text"]
            for block in body.get("content", [])
            if block.get("type") == "text" and "text" in block
        ]
        usage = body.get("usage", {})
        tokens_in = int(usage.get("input_tokens", 0))
        tokens_out = int(usage.get("output_tokens", 0))
        cached_in = int(usage.get("cache_read_input_tokens", 0))

        return LLMResponse(
            text="".join(text_parts).strip(),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(total_ms, 2),
            total_ms=round(total_ms, 2),
            model=self.model,
            cached_input_tokens=cached_in,
        )