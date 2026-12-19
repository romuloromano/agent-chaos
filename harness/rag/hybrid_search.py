from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = f" {re.sub(r'\s+', ' ', text.lower().strip())} "
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned.strip() else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class DocumentChunk:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: DocumentChunk
    score: float
    bm25_score: float
    ngram_score: float


class HybridSearch:
    """Lightweight local hybrid search combining BM25 + char n-gram cosine via RRF."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._chunks: list[DocumentChunk] = []
        self._tokenized: list[list[str]] = []
        self._tf: list[Counter[str]] = []
        self._ngrams: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def index(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        self._tokenized = [_tokenize(c.text) for c in self._chunks]
        self._tf = [Counter(tokens) for tokens in self._tokenized]
        self._ngrams = [_char_ngrams(c.text) for c in self._chunks]

        df: Counter[str] = Counter()
        for tf in self._tf:
            for term in tf:
                df[term] += 1
        self._df = df

        total_len = sum(len(t) for t in self._tokenized)
        self._avgdl = total_len / len(self._tokenized) if self._tokenized else 0.0

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        n_docs = len(self._chunks)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        scores: list[float] = []
        for idx, tf in enumerate(self._tf):
            doc_len = len(self._tokenized[idx])
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / (self._avgdl or 1.0)))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if not self._chunks:
            return []

        q_tokens = _tokenize(query)
        q_ngrams = _char_ngrams(query)

        bm25 = self._bm25_scores(q_tokens)
        ngram = [_cosine_counter(q_ngrams, doc_ng) for doc_ng in self._ngrams]

        bm25_order = sorted(range(len(self._chunks)), key=lambda i: bm25[i], reverse=True)
        ngram_order = sorted(range(len(self._chunks)), key=lambda i: ngram[i], reverse=True)

        bm25_rank = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, start=1)}
        ngram_rank = {doc_idx: rank for rank, doc_idx in enumerate(ngram_order, start=1)}

        hits: list[SearchHit] = []
        for i, chunk in enumerate(self._chunks):
            rrf_score = (1.0 / (self.rrf_k + bm25_rank[i])) + (1.0 / (self.rrf_k + ngram_rank[i]))
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=rrf_score,
                    bm25_score=bm25[i],
                    ngram_score=ngram[i],
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]