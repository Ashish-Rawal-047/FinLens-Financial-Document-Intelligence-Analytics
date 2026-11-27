"""Dense vector retrieval with modular VectorStore interface and FAISS backend."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np

from config.logging_config import get_logger
from ingestion.metadata import Chunk
from retrieval.embeddings import BaseEmbedder

logger = get_logger(__name__)


@dataclass
class ScoredChunk:
    """Chunk paired with retrieval score and rank."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str


class VectorStore(ABC):
    """Modular vector index interface allowing FAISS or Qdrant backends."""

    @abstractmethod
    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks and their L2-normalized embeddings to the store."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        document_ids: Optional[Set[str]] = None,
    ) -> List[ScoredChunk]:
        """Search for top-k most similar chunks, optionally filtered by document IDs."""

    @abstractmethod
    def remove_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document and return count removed."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist index and metadata to disk."""

    @abstractmethod
    def load(self, directory: Path) -> bool:
        """Load index and metadata from disk."""

    @abstractmethod
    def clear(self) -> None:
        """Clear all indexed vectors."""


class FAISSVectorStore(VectorStore):
    """FAISS inner-product (cosine on normalized vectors) vector store."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: List[Chunk] = []
        self._chunk_id_set: Set[str] = set()

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks.")
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim {embeddings.shape[1]} != index dim {self.dimension}"
            )

        new_chunks: List[Chunk] = []
        new_vecs: List[np.ndarray] = []
        for chunk, vec in zip(chunks, embeddings):
            if chunk.chunk_id not in self._chunk_id_set:
                new_chunks.append(chunk)
                new_vecs.append(vec)
                self._chunk_id_set.add(chunk.chunk_id)

        if not new_chunks:
            return
        mat = np.vstack(new_vecs).astype(np.float32)
        self.index.add(mat)
        self.chunks.extend(new_chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        document_ids: Optional[Set[str]] = None,
    ) -> List[ScoredChunk]:
        if self.index.ntotal == 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        # Over-fetch when filtering by document_ids so we still satisfy top_k
        search_k = self.index.ntotal if document_ids else min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, search_k)

        results: List[ScoredChunk] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if document_ids and chunk.document_id not in document_ids:
                continue
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(score),
                    rank=rank,
                    retriever="dense",
                )
            )
            rank += 1
            if len(results) >= top_k:
                break
        return results

    def remove_document(self, document_id: str) -> int:
        kept_indices = [
            i for i, c in enumerate(self.chunks) if c.document_id != document_id
        ]
        removed = len(self.chunks) - len(kept_indices)
        if removed == 0:
            return 0

        if not kept_indices:
            self.clear()
            return removed

        vectors = np.vstack(
            [self.index.reconstruct(i) for i in kept_indices]
        ).astype(np.float32)
        self.chunks = [self.chunks[i] for i in kept_indices]
        self._chunk_id_set = {c.chunk_id for c in self.chunks}
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)
        return removed

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        # Use Python Path I/O + serialize_index to support non-ASCII paths on Windows
        raw_bytes = faiss.serialize_index(self.index).tobytes()
        (directory / "dense.faiss").write_bytes(raw_bytes)
        meta = {
            "dimension": self.dimension,
            "chunks": [c.model_dump() for c in self.chunks],
        }
        (directory / "dense_chunks.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    def load(self, directory: Path) -> bool:
        index_path = directory / "dense.faiss"
        chunks_path = directory / "dense_chunks.json"
        if not index_path.exists() or not chunks_path.exists():
            return False
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        if int(data.get("dimension", self.dimension)) != self.dimension:
            logger.warning("Dimension mismatch on FAISS load; skipping load.")
            return False
        buf = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
        self.index = faiss.deserialize_index(buf)
        self.chunks = [Chunk(**c) for c in data.get("chunks", [])]
        self._chunk_id_set = {c.chunk_id for c in self.chunks}
        return True

    def clear(self) -> None:
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = []
        self._chunk_id_set = set()


class QdrantVectorStoreAdapter(VectorStore):
    """Optional Qdrant adapter placeholder implementing the VectorStore contract."""

    def __init__(self, url: str, collection_name: str = "finlens_chunks") -> None:
        self.url = url
        self.collection_name = collection_name
        raise NotImplementedError(
            "QdrantVectorStoreAdapter requires 'qdrant-client' and a running Qdrant server."
        )

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        raise NotImplementedError

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        document_ids: Optional[Set[str]] = None,
    ) -> List[ScoredChunk]:
        raise NotImplementedError

    def remove_document(self, document_id: str) -> int:
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        raise NotImplementedError

    def load(self, directory: Path) -> bool:
        return False

    def clear(self) -> None:
        raise NotImplementedError


class DenseRetriever:
    """High-level dense retriever coordinating embedder and VectorStore."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        store: Optional[VectorStore] = None,
        batch_size: int = 32,
    ) -> None:
        self.embedder = embedder
        self.store = store or FAISSVectorStore(dimension=embedder.dimension)
        self.batch_size = batch_size

    def index_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts, batch_size=self.batch_size)
        self.store.add_chunks(chunks, embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        document_ids: Optional[Set[str]] = None,
    ) -> List[ScoredChunk]:
        q_emb = self.embedder.embed_query(query)
        return self.store.search(q_emb, top_k=top_k, document_ids=document_ids)
