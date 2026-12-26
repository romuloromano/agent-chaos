from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from harness.adapters.base import LLMResponse


class OllamaAdapter:
    """Zero-dependency local adapter for Ollama with real TTFT measurement."""

    def __init__(
        self,
        model: str = "llama3:latest",
        base_url: str = "http://localhost:11434",
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
        }
        if system:
            payload["system"] = system

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        tokens_in = 0
        tokens_out = 0

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    if not raw_line.strip():
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    piece = event.get("response", "")
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - start) * 1000.0
                        chunks.append(piece)
                    if event.get("done"):
                        tokens_in = int(event.get("prompt_eval_count", 0))
                        tokens_out = int(event.get("eval_count", 0))
                        break
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama connection failed at {self.base_url} for model '{self.model}': {exc}"
            ) from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text="".join(chunks).strip(),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(ttft_ms if ttft_ms is not None else total_ms, 2),
            total_ms=round(total_ms, 2),
            model=self.model,
        )