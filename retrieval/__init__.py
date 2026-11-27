"""Hybrid retrieval, embeddings, vector stores, and reranking package."""

from retrieval.bm25 import BM25Retriever, tokenize_financial_text
from retrieval.dense import DenseRetriever, FAISSVectorStore, ScoredChunk, VectorStore
from retrieval.embeddings import (
    BaseEmbedder,
    HashingTfidfEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from retrieval.hybrid import (
    HybridRetriever,
    RetrievalMode,
    RetrievalResult,
    RetrievedPassage,
    reciprocal_rank_fusion,
)
from retrieval.index_manager import DocumentRecord, IndexManager
from retrieval.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    FinancialEvidenceReranker,
    RerankResult,
    create_reranker,
)

__all__ = [
    "BM25Retriever",
    "BaseEmbedder",
    "BaseReranker",
    "CrossEncoderReranker",
    "DenseRetriever",
    "DocumentRecord",
    "FAISSVectorStore",
    "FinancialEvidenceReranker",
    "HashingTfidfEmbedder",
    "HybridRetriever",
    "IndexManager",
    "RerankResult",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievedPassage",
    "ScoredChunk",
    "SentenceTransformerEmbedder",
    "VectorStore",
    "create_embedder",
    "create_reranker",
    "reciprocal_rank_fusion",
    "tokenize_financial_text",
]
