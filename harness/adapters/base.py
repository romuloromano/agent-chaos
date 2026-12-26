from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    ttft_ms: float
    total_ms: float
    model: str
    cached_input_tokens: int = 0


class LLMAdapter(Protocol):
    """Pluggable interface for local or remote LLM providers."""

    model: str

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        ...