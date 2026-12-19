from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass
class ValidationResult(Generic[T]):
    success: bool
    data: T | None = None
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    raw_output: str = ""


class OutputValidator:
    """Validates LLM outputs against a Pydantic schema with auto-retry feedback."""

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries

    @staticmethod
    def _extract_json(raw: str) -> str:
        """Strips optional markdown code fences around JSON output."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        return cleaned

    def validate_with_retry(
        self,
        schema: type[T],
        generate_fn: Callable[[str | None], str],
    ) -> ValidationResult[T]:
        """
        Calls `generate_fn(feedback_error)` up to `1 + max_retries` times.

        On the first call, `feedback_error` is None. On retries, it receives the exact
        JSON/Pydantic validation error so the LLM can self-correct.
        """
        errors: list[str] = []
        feedback: str | None = None
        raw = ""

        total_attempts = 1 + self.max_retries
        for attempt in range(1, total_attempts + 1):
            raw = generate_fn(feedback)
            candidate = self._extract_json(raw)

            try:
                payload = json.loads(candidate)
                parsed = schema.model_validate(payload)
                return ValidationResult(
                    success=True,
                    data=parsed,
                    attempts=attempt,
                    errors=errors,
                    raw_output=raw,
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                err_msg = f"Attempt {attempt} failed: {exc}"
                errors.append(err_msg)
                feedback = (
                    f"Your previous output failed validation:\n{exc}\n"
                    f"Please return ONLY valid JSON matching schema: "
                    f"{json.dumps(schema.model_json_schema())}"
                )

        return ValidationResult(
            success=False,
            data=None,
            attempts=total_attempts,
            errors=errors,
            raw_output=raw,
        )