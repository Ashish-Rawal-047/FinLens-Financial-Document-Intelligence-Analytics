"""Embedding generation backends with batching, caching, and offline fallback."""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Prevent HuggingFace transformers from eagerly importing TensorFlow
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from config.logging_config import get_logger

logger = get_logger(__name__)


class BaseEmbedder(ABC):
    """Abstract embedding interface."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return identifier of the active embedding model."""

    @abstractmethod
    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalized float32 query embedding of shape (D,)."""


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Dense semantic embedder powered by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._model = SentenceTransformer(
            model_name, local_files_only=local_files_only
        )
        self._dim = int(self._model.get_sentence_embedding_dimension())
        self._query_cache: Dict[str, np.ndarray] = {}
        logger.info("Loaded SentenceTransformer embedder %s (dim=%d)", model_name, self._dim)

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        emb = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if query in self._query_cache:
            return self._query_cache[query]
        emb = self._model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vec = np.asarray(emb[0], dtype=np.float32)
        if len(self._query_cache) < 512:
            self._query_cache[query] = vec
        return vec


class HashingTfidfEmbedder(BaseEmbedder):
    """Lightweight deterministic character/word hashed embedder for fast offline tests."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=dim,
            sublinear_tf=True,
            lowercase=True,
        )
        self._fitted = False

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return f"tfidf-hash-{self._dim}"

    def _hash_project(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            tokens = txt.lower().split()
            for tok in tokens:
                idx = hash(tok) % self._dim
                mat[row_idx, idx] += 1.0
            for i in range(len(tokens) - 1):
                bg = f"{tokens[i]}_{tokens[i + 1]}"
                idx = hash(bg) % self._dim
                mat[row_idx, idx] += 0.7
        return _l2_normalize(mat)

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return self._hash_project(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._hash_project([query])[0]


def create_embedder(
    backend: Literal["auto", "sentence_transformer", "tfidf"] = "auto",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> BaseEmbedder:
    """Create an embedder according to backend configuration with safe local cache check."""
    if backend == "tfidf":
        return HashingTfidfEmbedder()

    if backend == "sentence_transformer":
        return SentenceTransformerEmbedder(model_name=model_name, local_files_only=False)

    # auto: try locally cached model first, then online load, else documented tfidf fallback
    try:
        return SentenceTransformerEmbedder(model_name=model_name, local_files_only=True)
    except Exception:
        try:
            return SentenceTransformerEmbedder(model_name=model_name, local_files_only=False)
        except Exception as exc:
            logger.warning(
                "SentenceTransformer '%s' unavailable (%s); falling back to HashingTfidfEmbedder",
                model_name,
                exc,
            )
            return HashingTfidfEmbedder()
