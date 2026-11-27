"""BM25 keyword retrieval tailored for exact financial terms, numbers, and filings."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

from rank_bm25 import BM25Okapi

from ingestion.metadata import Chunk
from retrieval.dense import ScoredChunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-./][a-zA-Z0-9]+)*%?")


def tokenize_financial_text(text: str) -> List[str]:
    """Tokenize preserving financial identifiers like '10-K', 'FY2024', '$391,035', '2.0%'."""
    if not text:
        return []
    # Normalize commas inside numbers so 391,035 becomes 391035 as a clean token
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return _TOKEN_RE.findall(normalized)


class BM25Retriever:
    """Keyword-based retriever using Okapi BM25 with document-level isolation."""

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self._chunk_id_set: Set[str] = set()
        self._corpus_tokens: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    def index_chunks(self, chunks: List[Chunk]) -> None:
        added = False
        for chunk in chunks:
            if chunk.chunk_id not in self._chunk_id_set:
                self._chunk_id_set.add(chunk.chunk_id)
                self.chunks.append(chunk)
                self._corpus_tokens.append(tokenize_financial_text(chunk.text))
                added = True
        if added and self._corpus_tokens:
            self._bm25 = BM25Okapi(self._corpus_tokens)

    def remove_document(self, document_id: str) -> int:
        kept = [
            (c, tok)
            for c, tok in zip(self.chunks, self._corpus_tokens)
            if c.document_id != document_id
        ]
        removed = len(self.chunks) - len(kept)
        if removed == 0:
            return 0
        self.chunks = [c for c, _ in kept]
        self._corpus_tokens = [tok for _, tok in kept]
        self._chunk_id_set = {c.chunk_id for c in self.chunks}
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None
        return removed

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        document_ids: Optional[Set[str]] = None,
    ) -> List[ScoredChunk]:
        if not self._bm25 or not self.chunks:
            return []
        q_tokens = tokenize_financial_text(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)

        candidates = []
        for idx, score in enumerate(scores):
            chunk = self.chunks[idx]
            if document_ids and chunk.document_id not in document_ids:
                continue
            candidates.append((float(score), chunk))

        candidates.sort(key=lambda item: item[0], reverse=True)
        results: List[ScoredChunk] = []
        for rank, (score, chunk) in enumerate(candidates[:top_k], start=1):
            if score <= 0 and results:
                break
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    retriever="bm25",
                )
            )
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [c.model_dump() for c in self.chunks]}
        (directory / "bm25_chunks.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def load(self, directory: Path) -> bool:
        path = directory / "bm25_chunks.json"
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.clear()
        chunks = [Chunk(**c) for c in data.get("chunks", [])]
        self.index_chunks(chunks)
        return True

    def clear(self) -> None:
        self.chunks = []
        self._chunk_id_set = set()
        self._corpus_tokens = []
        self._bm25 = None
