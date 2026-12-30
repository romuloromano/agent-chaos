from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvalSuiteCase:
    id: str
    prompt: str
    expected: list[str] = field(default_factory=list)
    blocked: bool = False


@dataclass
class EvalSuite:
    name: str
    system_prompt: str
    cases: list[EvalSuiteCase]


def load_eval_suite(path: Path) -> EvalSuite:
    """Load an evaluation suite from a YAML file."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation suite not found: {path}")

    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"YAML suite '{path}' must define a non-empty 'cases' list.")

    cases: list[EvalSuiteCase] = []
    for idx, item in enumerate(raw_cases, start=1):
        if "id" not in item or "prompt" not in item:
            raise ValueError(f"Case #{idx} in '{path}' must include 'id' and 'prompt'.")
        cases.append(
            EvalSuiteCase(
                id=str(item["id"]),
                prompt=str(item["prompt"]).strip(),
                expected=[str(kw).lower() for kw in item.get("expected", [])],
                blocked=bool(item.get("blocked", False)),
            )
        )

    return EvalSuite(
        name=str(raw.get("name", path.stem)),
        system_prompt=str(
            raw.get("system_prompt", "Answer concisely using only the provided context.")
        ),
        cases=cases,
    )