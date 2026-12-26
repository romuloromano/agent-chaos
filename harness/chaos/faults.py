from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class FaultRule:
    tool: str  # nome da tool ou "*" para todas
    fault_type: str  # "latency_spike" | "http_500" | "malformed_json" | "empty_rag"
    probability: float = 1.0  # 0.0 a 1.0
    params: dict[str, Any] | None = None


class ChaosInjector:
    """Middleware that wraps agent tools to inject deterministic or probabilistic faults."""

    def __init__(self, rules: list[FaultRule] | None = None, seed: int | None = 42) -> None:
        self.rules = rules or []
        self._rng = random.Random(seed)
        self.injected_events: list[dict[str, Any]] = []

    @classmethod
    def from_yaml(cls, path: str | Path) -> ChaosInjector:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        seed = data.get("seed", 42)
        rules = [
            FaultRule(
                tool=str(r["tool"]),
                fault_type=str(r["type"]),
                probability=float(r.get("probability", 1.0)),
                params=dict(r.get("params") or {}),
            )
            for r in data.get("faults", [])
        ]
        return cls(rules=rules, seed=seed)

    def wrap_tools(self, tools: dict[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
        """Wrap every tool in the dict with chaos fault injection."""
        return {name: self._wrap(name, fn) for name, fn in tools.items()}

    def _wrap(self, tool_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            for rule in self.rules:
                if rule.tool not in (tool_name, "*"):
                    continue
                if self._rng.random() <= rule.probability:
                    self.injected_events.append(
                        {"tool": tool_name, "fault": rule.fault_type, "params": rule.params}
                    )
                    return self._apply_fault(rule, tool_name, fn, *args, **kwargs)
            return fn(*args, **kwargs)

        return wrapped

    def _apply_fault(
        self,
        rule: FaultRule,
        tool_name: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        params = rule.params or {}

        if rule.fault_type == "latency_spike":
            delay = float(params.get("seconds", 2.0))
            time.sleep(delay)
            return fn(*args, **kwargs)

        if rule.fault_type == "http_500":
            raise RuntimeError(f"CHAOS HTTP 500: Upstream service for '{tool_name}' failed.")

        if rule.fault_type == "malformed_json":
            return '{"status": "ok", "data": [broken_json...'

        if rule.fault_type == "empty_rag":
            return {"results": [], "note": "CHAOS: knowledge base returned empty context"}

        raise ValueError(f"Unknown fault type: {rule.fault_type}")
    
class QuotaExceededFault(RuntimeError):
    """Simulates HTTP 429 / provider quota exhaustion to test fallback routing."""

    def __init__(self, provider: str = "primary", retry_after_s: int = 60) -> None:
        self.provider = provider
        self.retry_after_s = retry_after_s
        super().__init__(
            f"CHAOS HTTP 429: Quota exceeded for '{provider}' (retry after {retry_after_s}s)."
        )