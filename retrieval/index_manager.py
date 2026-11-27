"""Index and document lifecycle manager with strict document isolation."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

from config.logging_config import get_logger
from config.settings import Settings, get_settings
from ingestion.chunker import ChunkStrategy, FinancialChunker
from ingestion.metadata import Chunk, DocumentMetadata, ParsedDocument
from ingestion.parser import DocumentParser
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever, FAISSVectorStore
from retrieval.embeddings import BaseEmbedder, create_embedder
from retrieval.hybrid import HybridRetriever, RetrievalMode, RetrievalResult

logger = get_logger(__name__)


@dataclass
class DocumentRecord:
    """Summary metadata stored in the document registry."""

    metadata: DocumentMetadata
    chunk_count: int
    table_count: int
    section_count: int
    chunk_strategy: str
    ingestion_latency_ms: float


class IndexManager:
    """Coordinates document parsing, chunking, indexing, persistence, and retrieval."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[BaseEmbedder] = None,
        persist_dir: Optional[Path] = None,
        auto_load: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir else self.settings.processed_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        (self.persist_dir / "parsed").mkdir(parents=True, exist_ok=True)

        self.embedder = embedder or create_embedder(
            backend=self.settings.embedding_backend,
            model_name=self.settings.embedding_model,
        )
        self.vector_store = FAISSVectorStore(dimension=self.embedder.dimension)
        self.dense_retriever = DenseRetriever(
            embedder=self.embedder,
            store=self.vector_store,
            batch_size=self.settings.embedding_batch_size,
        )
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever,
            rrf_k=self.settings.rrf_k,
        )
        self.parser = DocumentParser()
        self.registry: Dict[str, DocumentRecord] = {}

        if auto_load:
            self.load()

    def ingest_file(
        self,
        file_path: str | Path,
        document_id: Optional[str] = None,
        company_name: Optional[str] = None,
        filing_type: Optional[str] = None,
        fiscal_year: Optional[str] = None,
        chunk_strategy: Optional[ChunkStrategy] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        save_after: bool = True,
    ) -> DocumentRecord:
        """Parse, chunk, and index a financial document into dense and BM25 indexes."""
        if len(self.registry) >= self.settings.max_indexed_documents and not document_id:
            raise RuntimeError(
                f"Maximum indexed document limit ({self.settings.max_indexed_documents}) reached."
            )

        t0 = time.perf_counter()
        parsed = self.parser.parse(
            file_path=file_path,
            document_id=document_id,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
        )
        doc_id = parsed.metadata.document_id

        # If re-ingesting same document ID, remove stale chunks first
        if doc_id in self.registry:
            self.remove_document(doc_id, save_after=False)

        strategy = chunk_strategy or self.settings.chunk_strategy
        chunker = FinancialChunker(
            strategy=strategy,
            chunk_size=chunk_size or self.settings.chunk_size,
            chunk_overlap=chunk_overlap or self.settings.chunk_overlap,
            max_table_size=self.settings.max_table_size,
            include_metadata=self.settings.include_metadata_in_chunk,
        )
        chunks = chunker.chunk_document(parsed)

        self.dense_retriever.index_chunks(chunks)
        self.bm25_retriever.index_chunks(chunks)

        parsed_path = self.persist_dir / "parsed" / f"{doc_id}.json"
        parsed_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        record = DocumentRecord(
            metadata=parsed.metadata,
            chunk_count=len(chunks),
            table_count=len(parsed.tables),
            section_count=len(parsed.sections),
            chunk_strategy=strategy,
            ingestion_latency_ms=elapsed_ms,
        )
        self.registry[doc_id] = record

        if save_after:
            self.save()

        logger.info(
            "Indexed document %s (%d chunks, %d tables) in %.1f ms",
            doc_id,
            len(chunks),
            len(parsed.tables),
            elapsed_ms,
        )
        return record

    def index_parsed_document(
        self,
        parsed: ParsedDocument,
        chunks: List[Chunk],
        strategy: str = "metadata_aware",
        save_after: bool = False,
    ) -> DocumentRecord:
        """Directly index a pre-parsed document and chunk list (used by experiments)."""
        doc_id = parsed.metadata.document_id
        if doc_id in self.registry:
            self.remove_document(doc_id, save_after=False)

        self.dense_retriever.index_chunks(chunks)
        self.bm25_retriever.index_chunks(chunks)
        record = DocumentRecord(
            metadata=parsed.metadata,
            chunk_count=len(chunks),
            table_count=len(parsed.tables),
            section_count=len(parsed.sections),
            chunk_strategy=strategy,
            ingestion_latency_ms=0.0,
        )
        self.registry[doc_id] = record
        if save_after:
            self.save()
        return record

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[RetrievalMode] = None,
        document_ids: Optional[List[str]] = None,
    ) -> RetrievalResult:
        """Retrieve passages, enforcing strict document isolation when document_ids is provided."""
        doc_filter: Optional[Set[str]] = set(document_ids) if document_ids else None
        return self.hybrid_retriever.retrieve(
            query=query,
            top_k=top_k or self.settings.retrieval_top_k,
            mode=mode or self.settings.retrieval_mode,
            document_ids=doc_filter,
        )

    def remove_document(self, document_id: str, save_after: bool = True) -> bool:
        """Remove a document from registry and all vector/BM25 indexes."""
        if document_id not in self.registry:
            return False
        self.vector_store.remove_document(document_id)
        self.bm25_retriever.remove_document(document_id)
        del self.registry[document_id]
        parsed_path = self.persist_dir / "parsed" / f"{document_id}.json"
        if parsed_path.exists():
            parsed_path.unlink()
        if save_after:
            self.save()
        return True

    def list_documents(self) -> List[DocumentRecord]:
        return list(self.registry.values())

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        return self.registry.get(document_id)

    def get_parsed_document(self, document_id: str) -> Optional[ParsedDocument]:
        path = self.persist_dir / "parsed" / f"{document_id}.json"
        if not path.exists():
            return None
        return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))

    def get_document_chunks(self, document_id: str) -> List[Chunk]:
        return [c for c in self.vector_store.chunks if c.document_id == document_id]

    def save(self) -> None:
        self.vector_store.save(self.persist_dir)
        self.bm25_retriever.save(self.persist_dir)
        reg_payload = {
            doc_id: {
                "metadata": rec.metadata.model_dump(),
                "chunk_count": rec.chunk_count,
                "table_count": rec.table_count,
                "section_count": rec.section_count,
                "chunk_strategy": rec.chunk_strategy,
                "ingestion_latency_ms": rec.ingestion_latency_ms,
            }
            for doc_id, rec in self.registry.items()
        }
        (self.persist_dir / "registry.json").write_text(
            json.dumps(reg_payload, indent=2), encoding="utf-8"
        )

    def load(self) -> bool:
        reg_path = self.persist_dir / "registry.json"
        if not reg_path.exists():
            return False
        dense_ok = self.vector_store.load(self.persist_dir)
        bm25_ok = self.bm25_retriever.load(self.persist_dir)
        if not (dense_ok and bm25_ok):
            return False
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        self.registry = {
            doc_id: DocumentRecord(
                metadata=DocumentMetadata(**item["metadata"]),
                chunk_count=int(item["chunk_count"]),
                table_count=int(item["table_count"]),
                section_count=int(item["section_count"]),
                chunk_strategy=str(item["chunk_strategy"]),
                ingestion_latency_ms=float(item.get("ingestion_latency_ms", 0.0)),
            )
            for doc_id, item in data.items()
        }
        return True

    def clear(self) -> None:
        self.vector_store.clear()
        self.bm25_retriever.clear()
        self.registry.clear()
