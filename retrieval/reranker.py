"""Second-stage passage reranking with cross-encoder and documented fallback."""

import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Literal, Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from config.logging_config import get_logger
from retrieval.bm25 import tokenize_financial_text
from retrieval.hybrid import RetrievedPassage

logger = get_logger(__name__)

_YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
_STOPWORDS = {
    "what", "was", "were", "the", "in", "of", "and", "or", "to", "for", "a", "an",
    "between", "how", "much", "did", "by", "from", "is", "are", "with", "on", "at",
    "which", "company", "compare", "compared",
}


@dataclass
class RerankResult:
    """Output from reranker including top-N passages, latency, and active model."""

    passages: List[RetrievedPassage] = field(default_factory=list)
    latency_ms: float = 0.0
    model_name: str = ""
    used_fallback: bool = False


class BaseReranker(ABC):
    """Abstract second-stage reranker."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return active reranker model identifier."""

    @abstractmethod
    def rerank(
        self, query: str, passages: List[RetrievedPassage], top_n: int = 5
    ) -> RerankResult:
        """Evaluate relevance and return reordered top-N passages."""


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker(BaseReranker):
    """Neural cross-encoder reranker via sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self._model_name = model_name
        self._model = CrossEncoder(model_name, local_files_only=local_files_only)
        logger.info("Loaded CrossEncoder reranker: %s", model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(
        self, query: str, passages: List[RetrievedPassage], top_n: int = 5
    ) -> RerankResult:
        t0 = time.perf_counter()
        if not passages:
            return RerankResult(passages=[], latency_ms=0.0, model_name=self._model_name)

        pairs = [(query, p.chunk.text[:1800]) for p in passages]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)

        scored: List[RetrievedPassage] = []
        for p, raw in zip(passages, raw_scores):
            norm_score = _sigmoid(float(raw))
            copy_p = RetrievedPassage(
                chunk=p.chunk,
                score=norm_score,
                rank=p.rank,
                retrieval_mode=p.retrieval_mode,
                dense_score=p.dense_score,
                dense_rank=p.dense_rank,
                bm25_score=p.bm25_score,
                bm25_rank=p.bm25_rank,
                rrf_score=p.rrf_score,
                rerank_score=norm_score,
                sub_query=p.sub_query,
            )
            scored.append(copy_p)

        scored.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        top = scored[:top_n]
        for idx, item in enumerate(top, start=1):
            item.rank = idx
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RerankResult(
            passages=top,
            latency_ms=elapsed_ms,
            model_name=self._model_name,
            used_fallback=False,
        )


class FinancialEvidenceReranker(BaseReranker):
    """Deterministic multi-feature financial reranker fallback when neural weights are unavailable."""

    @property
    def model_name(self) -> str:
        return "financial-lexical-cross-fallback"

    def rerank(
        self, query: str, passages: List[RetrievedPassage], top_n: int = 5
    ) -> RerankResult:
        t0 = time.perf_counter()
        if not passages:
            return RerankResult(
                passages=[],
                latency_ms=0.0,
                model_name=self.model_name,
                used_fallback=True,
            )

        q_tokens = [t for t in tokenize_financial_text(query) if t not in _STOPWORDS]
        q_set = set(q_tokens)
        q_bigrams = {
            f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
        }
        q_years = set(_YEAR_RE.findall(query))
        expects_numeric = bool(
            re.search(
                r"\b(how much|what was|revenue|income|cash flow|eps|margin|percent|change|total|assets|debt)\b",
                query,
                re.I,
            )
        )

        scored: List[RetrievedPassage] = []
        for p in passages:
            p_text_lower = p.chunk.text.lower()
            p_tokens = tokenize_financial_text(p.chunk.text)
            p_set = set(p_tokens)
            p_bigrams = {
                f"{p_tokens[i]} {p_tokens[i + 1]}" for i in range(len(p_tokens) - 1)
            }

            unigram_cov = len(q_set & p_set) / max(len(q_set), 1)
            bigram_cov = len(q_bigrams & p_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0
            year_cov = (
                len(q_years & set(_YEAR_RE.findall(p.chunk.text))) / len(q_years)
                if q_years
                else 0.5
            )
            table_bonus = 0.12 if (expects_numeric and p.chunk.chunk_type == "table") else 0.0
            prior = min(p.score * 5.0, 1.0) if p.rrf_score is not None else min(max(p.score, 0.0), 1.0)

            combined = (
                0.42 * unigram_cov
                + 0.23 * bigram_cov
                + 0.20 * year_cov
                + 0.10 * prior
                + table_bonus
            )
            combined = min(max(combined, 0.0), 1.0)

            scored.append(
                RetrievedPassage(
                    chunk=p.chunk,
                    score=combined,
                    rank=p.rank,
                    retrieval_mode=p.retrieval_mode,
                    dense_score=p.dense_score,
                    dense_rank=p.dense_rank,
                    bm25_score=p.bm25_score,
                    bm25_rank=p.bm25_rank,
                    rrf_score=p.rrf_score,
                    rerank_score=combined,
                    sub_query=p.sub_query,
                )
            )

        scored.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        top = scored[:top_n]
        for idx, item in enumerate(top, start=1):
            item.rank = idx
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RerankResult(
            passages=top,
            latency_ms=elapsed_ms,
            model_name=self.model_name,
            used_fallback=True,
        )


def create_reranker(
    backend: Literal["auto", "cross_encoder", "lexical"] = "auto",
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> BaseReranker:
    """Create a reranker according to configuration with explicit offline fallback."""
    if backend == "lexical":
        return FinancialEvidenceReranker()

    if backend == "cross_encoder":
        return CrossEncoderReranker(model_name=model_name, local_files_only=False)

    try:
        return CrossEncoderReranker(model_name=model_name, local_files_only=True)
    except Exception:
        try:
            return CrossEncoderReranker(model_name=model_name, local_files_only=False)
        except Exception as exc:
            logger.warning(
                "CrossEncoder '%s' unavailable (%s); using FinancialEvidenceReranker fallback.",
                model_name,
                exc,
            )
            return FinancialEvidenceReranker()
