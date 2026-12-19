from __future__ import annotations

import re
from dataclasses import dataclass, field

WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Stopwords básicas (EN + PT-BR) para focar em termos de conteúdo
STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will",
    "with", "this", "they", "you", "your", "can", "not", "or",
    "o", "a", "os", "as", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "e", "ou", "que", "se", "por", "para", "com",
    "como", "mais", "mas", "foi", "sao", "ser", "esta", "este", "esse", "essa", "ao",
    "aos", "pelo", "pela", "seu", "sua", "seus", "suas", "pode", "nao", "sim", "ate",
}


def _content_terms(text: str) -> set[str]:
    return {
        t.lower()
        for t in WORD_RE.findall(text)
        if len(t) > 1 and t.lower() not in STOPWORDS
    }


@dataclass
class GroundingReport:
    grounded: bool
    grounding_score: float  # 0.0 a 1.0
    threshold: float
    supported_terms: int
    total_terms: int
    unsupported_sentences: list[str] = field(default_factory=list)


class HallucinationChecker:
    """Checks whether an agent's answer is grounded in the retrieved RAG chunks."""

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def check(self, answer: str, retrieved_contexts: list[str]) -> GroundingReport:
        context_terms: set[str] = set()
        for ctx in retrieved_contexts:
            context_terms.update(_content_terms(ctx))

        answer_terms = _content_terms(answer)
        if not answer_terms:
            return GroundingReport(
                grounded=False,
                grounding_score=0.0,
                threshold=self.threshold,
                supported_terms=0,
                total_terms=0,
                unsupported_sentences=[answer] if answer.strip() else [],
            )

        supported = answer_terms & context_terms
        score = len(supported) / len(answer_terms)

        unsupported_sentences: list[str] = []
        for sentence in SENTENCE_SPLIT_RE.split(answer.strip()):
            s_terms = _content_terms(sentence)
            if not s_terms:
                continue
            overlap = len(s_terms & context_terms) / len(s_terms)
            if overlap < self.threshold:
                unsupported_sentences.append(sentence)

        return GroundingReport(
            grounded=score >= self.threshold,
            grounding_score=round(score, 3),
            threshold=self.threshold,
            supported_terms=len(supported),
            total_terms=len(answer_terms),
            unsupported_sentences=unsupported_sentences,
        )