"""Hybrid retrieval combining dense and BM25 search via Reciprocal Rank Fusion."""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set

from ingestion.metadata import Chunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever, ScoredChunk

RetrievalMode = Literal["hybrid", "dense", "bm25"]


@dataclass
class RetrievedPassage:
    """Unified retrieved passage carrying component scores and provenance."""

    chunk: Chunk
    score: float
    rank: int
    retrieval_mode: str
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    sub_query: Optional[str] = None


@dataclass
class RetrievalResult:
    """Output of a retrieval pass including latency metrics."""

    passages: List[RetrievedPassage] = field(default_factory=list)
    latency_ms: float = 0.0
    mode: str = "hybrid"


def reciprocal_rank_fusion(
    dense_results: List[ScoredChunk],
    bm25_results: List[ScoredChunk],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int = 10,
) -> List[RetrievedPassage]:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion: sum w / (k + rank)."""
    fused: Dict[str, RetrievedPassage] = {}

    for item in dense_results:
        cid = item.chunk.chunk_id
        rrf_contrib = dense_weight / (rrf_k + item.rank)
        fused[cid] = RetrievedPassage(
            chunk=item.chunk,
            score=rrf_contrib,
            rank=0,
            retrieval_mode="hybrid",
            dense_score=item.score,
            dense_rank=item.rank,
            rrf_score=rrf_contrib,
        )

    for item in bm25_results:
        cid = item.chunk.chunk_id
        rrf_contrib = bm25_weight / (rrf_k + item.rank)
        if cid in fused:
            entry = fused[cid]
            entry.bm25_score = item.score
            entry.bm25_rank = item.rank
            entry.rrf_score = (entry.rrf_score or 0.0) + rrf_contrib
            entry.score = entry.rrf_score
        else:
            fused[cid] = RetrievedPassage(
                chunk=item.chunk,
                score=rrf_contrib,
                rank=0,
                retrieval_mode="hybrid",
                bm25_score=item.score,
                bm25_rank=item.rank,
                rrf_score=rrf_contrib,
            )

    ranked = sorted(fused.values(), key=lambda p: p.score, reverse=True)[:top_k]
    for idx, passage in enumerate(ranked, start=1):
        passage.rank = idx
    return ranked


class HybridRetriever:
    """Configurable retriever supporting dense-only, BM25-only, and RRF hybrid search."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        mode: RetrievalMode = "hybrid",
        document_ids: Optional[Set[str]] = None,
    ) -> RetrievalResult:
        """Retrieve top-k passages using dense, bm25, or hybrid RRF fusion."""
        t0 = time.perf_counter()

        if mode == "dense":
            dense_hits = self.dense.retrieve(
                query, top_k=top_k, document_ids=document_ids
            )
            passages = [
                RetrievedPassage(
                    chunk=h.chunk,
                    score=h.score,
                    rank=h.rank,
                    retrieval_mode="dense",
                    dense_score=h.score,
                    dense_rank=h.rank,
                )
                for h in dense_hits
            ]
        elif mode == "bm25":
            bm25_hits = self.bm25.retrieve(
                query, top_k=top_k, document_ids=document_ids
            )
            passages = [
                RetrievedPassage(
                    chunk=h.chunk,
                    score=h.score,
                    rank=h.rank,
                    retrieval_mode="bm25",
                    bm25_score=h.score,
                    bm25_rank=h.rank,
                )
                for h in bm25_hits
            ]
        else:
            candidate_k = max(top_k * 2, 15)
            dense_hits = self.dense.retrieve(
                query, top_k=candidate_k, document_ids=document_ids
            )
            bm25_hits = self.bm25.retrieve(
                query, top_k=candidate_k, document_ids=document_ids
            )
            passages = reciprocal_rank_fusion(
                dense_results=dense_hits,
                bm25_results=bm25_hits,
                rrf_k=self.rrf_k,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
                top_k=top_k,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(passages=passages, latency_ms=elapsed_ms, mode=mode)
