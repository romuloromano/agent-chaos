from __future__ import annotations

from dataclasses import dataclass, field

# Preços de referência aproximados por 1M de tokens (USD) para comparação FinOps.
# Modelos locais (Ollama) têm custo real de API igual a $0.00.
REFERENCE_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "ollama": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-sonnet": (3.00, 15.00),
}


@dataclass
class FinOpsReport:
    model: str
    tokens_in: int
    tokens_out: int
    total_tokens: int
    total_latency_ms: float
    estimated_cost_usd: float
    cloud_comparison_usd: dict[str, float] = field(default_factory=dict)
    budget_exceeded: bool = False
    alerts: list[str] = field(default_factory=list)


class FinOpsTracker:
    """Tracks token usage, latency, budget limits, and cloud cost comparisons."""

    def __init__(
        self,
        model: str = "ollama",
        max_tokens: int | None = 4000,
        max_cost_usd: float | None = 0.05,
        step_token_spike: int = 1500,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.step_token_spike = step_token_spike

    @staticmethod
    def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
        price_in, price_out = REFERENCE_PRICING_PER_1M.get(model, (0.0, 0.0))
        return (tokens_in / 1_000_000) * price_in + (tokens_out / 1_000_000) * price_out

    def analyze(
        self,
        tokens_in: int,
        tokens_out: int,
        total_latency_ms: float,
        step_tokens: list[int] | None = None,
    ) -> FinOpsReport:
        total_tokens = tokens_in + tokens_out
        estimated_cost = self.estimate_cost(self.model, tokens_in, tokens_out)

        cloud_comparison = {
            name: self.estimate_cost(name, tokens_in, tokens_out)
            for name in REFERENCE_PRICING_PER_1M
            if name != "ollama"
        }

        alerts: list[str] = []
        budget_exceeded = False

        if self.max_tokens is not None and total_tokens > self.max_tokens:
            budget_exceeded = True
            alerts.append(f"Token budget exceeded: {total_tokens} > {self.max_tokens}")

        if self.max_cost_usd is not None and estimated_cost > self.max_cost_usd:
            budget_exceeded = True
            alerts.append(
                f"Cost budget exceeded: ${estimated_cost:.6f} > ${self.max_cost_usd:.6f}"
            )

        if step_tokens:
            for idx, count in enumerate(step_tokens, start=1):
                if count > self.step_token_spike:
                    alerts.append(
                        f"Token spike on step {idx}: {count} tokens (> {self.step_token_spike})"
                    )

        return FinOpsReport(
            model=self.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            total_tokens=total_tokens,
            total_latency_ms=total_latency_ms,
            estimated_cost_usd=estimated_cost,
            cloud_comparison_usd=cloud_comparison,
            budget_exceeded=budget_exceeded,
            alerts=alerts,
        )