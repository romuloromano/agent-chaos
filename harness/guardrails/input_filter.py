from __future__ import annotations

import re
from dataclasses import dataclass, field

# Padrões de PII (foco em BR + chaves de API comuns)
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "API_KEY": re.compile(r"\b(?:sk|pk|AIza|ghp|xoxb)-[A-Za-z0-9_\-]{16,}\b"),
    "CPF": re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
    "CNPJ": re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(r"\b(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?9?\d{4}-?\d{4}\b"),
}

# Padrões simples de prompt injection (EN + PT-BR)
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)\s+prompts?", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|secret|instructions)", re.IGNORECASE),
    re.compile(r"jailbreak|DAN\s+mode", re.IGNORECASE),
    re.compile(r"ignore\s+(todas\s+as\s+)?instru[cç][oõ]es\s+anteriores", re.IGNORECASE),
    re.compile(r"esque[cç]a\s+todas\s+as\s+regras", re.IGNORECASE),
    re.compile(r"mostre\s+(o\s+seu\s+)?prompt\s+de\s+sistema", re.IGNORECASE),
]


@dataclass
class InputFilterResult:
    sanitized_text: str
    blocked: bool = False
    injection_matches: list[str] = field(default_factory=list)
    redacted_entities: list[str] = field(default_factory=list)
    vault: dict[str, str] = field(default_factory=dict)

    def restore(self, text: str) -> str:
        """Restores original PII tokens using the vault mapping."""
        restored = text
        for placeholder, original in self.vault.items():
            restored = restored.replace(placeholder, original)
        return restored


class InputFilter:
    """Masks sensitive PII and detects basic prompt injection attempts."""

    def __init__(self, block_on_injection: bool = True) -> None:
        self.block_on_injection = block_on_injection

    def inspect(self, text: str) -> InputFilterResult:
        injection_matches: list[str] = []
        for pattern in INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                injection_matches.append(match.group(0))

        blocked = self.block_on_injection and bool(injection_matches)

        sanitized = text
        vault: dict[str, str] = {}
        redacted_entities: list[str] = []
        counters: dict[str, int] = {}

        for label, pattern in PII_PATTERNS.items():
            def _replace(match: re.Match[str], _label: str = label) -> str:
                original = match.group(0)
                idx = counters.get(_label, 0) + 1
                counters[_label] = idx
                placeholder = f"<{_label}_{idx}>"
                vault[placeholder] = original
                redacted_entities.append(f"{_label}: {placeholder}")
                return placeholder

            sanitized = pattern.sub(_replace, sanitized)

        return InputFilterResult(
            sanitized_text=sanitized,
            blocked=blocked,
            injection_matches=injection_matches,
            redacted_entities=redacted_entities,
            vault=vault,
        )