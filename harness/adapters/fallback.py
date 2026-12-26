from __future__ import annotations

from dataclasses import dataclass

from harness.adapters.base import LLMAdapter, LLMResponse
from harness.chaos.faults import QuotaExceededFault


@dataclass
class FallbackResult:
    response: LLMResponse
    fallback_used: bool
    primary_error: str | None = None


class FallbackAdapter:
    """Wraps a primary and fallback LLMAdapter with optional 429 chaos injection."""

    def __init__(
        self,
        primary: LLMAdapter,
        fallback: LLMAdapter,
        inject_quota_error: bool = False,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.inject_quota_error = inject_quota_error

    def generate(self, prompt: str, system: str | None = None) -> FallbackResult:
        try:
            if self.inject_quota_error:
                raise QuotaExceededFault(provider=self.primary.model, retry_after_s=30)
            resp = self.primary.generate(prompt=prompt, system=system)
            return FallbackResult(response=resp, fallback_used=False)
        except (QuotaExceededFault, RuntimeError) as exc:
            resp = self.fallback.generate(prompt=prompt, system=system)
            return FallbackResult(
                response=resp,
                fallback_used=True,
                primary_error=str(exc),
            )