"""Table-aware, section-aware, and metadata-aware chunking strategies."""

import re
from typing import List, Literal, Optional

from ingestion.metadata import Chunk, FinancialTable, ParsedDocument

ChunkStrategy = Literal[
    "fixed", "recursive", "section_aware", "table_aware", "metadata_aware"
]


def _format_metadata_prefix(
    doc: ParsedDocument,
    section: str,
    page_number: int,
    table_title: Optional[str] = None,
) -> str:
    """Format compact provenance header prepended to metadata-aware chunks."""
    meta = doc.metadata
    parts = [
        f"Document: {meta.filename}",
        f"Company: {meta.company_name}",
        f"Filing: {meta.filing_type}",
    ]
    if meta.fiscal_year:
        parts.append(f"FY: {meta.fiscal_year}")
    parts.append(f"Section: {section}")
    parts.append(f"Page: {page_number}")
    if table_title:
        parts.append(f"Table: {table_title}")
    return "[" + " | ".join(parts) + "]"


def _fixed_split(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into fixed-size character windows with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - chunk_overlap)
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += step
    return [c for c in chunks if c]


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """Recursively split text along paragraph, sentence, line, and word boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    seps = separators or ["\n\n", "\n", ". ", "; ", " "]
    chosen_sep = seps[-1]
    remaining_seps = seps[1:] if len(seps) > 1 else []

    for idx, sep in enumerate(seps):
        if sep in text:
            chosen_sep = sep
            remaining_seps = seps[idx + 1 :]
            break

    pieces = text.split(chosen_sep)
    merged: List[str] = []
    current = ""

    for piece in pieces:
        piece_clean = piece.strip()
        if not piece_clean:
            continue
        candidate = (current + chosen_sep + piece_clean).strip() if current else piece_clean
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                merged.append(current)
            if len(piece_clean) > chunk_size and remaining_seps:
                merged.extend(
                    _recursive_split(piece_clean, chunk_size, chunk_overlap, remaining_seps)
                )
                current = ""
            elif len(piece_clean) > chunk_size:
                merged.extend(_fixed_split(piece_clean, chunk_size, chunk_overlap))
                current = ""
            else:
                current = piece_clean

    if current:
        merged.append(current)

    if chunk_overlap > 0 and len(merged) > 1:
        overlapped: List[str] = [merged[0]]
        for i in range(1, len(merged)):
            prev_tail = overlapped[-1][-chunk_overlap:].strip()
            combined = f"{prev_tail} {merged[i]}".strip() if prev_tail else merged[i]
            overlapped.append(combined)
        return overlapped
    return merged


def _split_large_table(table: FinancialTable, max_table_size: int) -> List[str]:
    """Split an oversized table by rows while repeating header and unit lines on every part."""
    full_text = table.structured_text.strip()
    if len(full_text) <= max_table_size:
        return [full_text]

    lines = full_text.splitlines()
    # Header lines: banner + Columns line
    header_lines = lines[:2] if len(lines) >= 2 else lines[:1]
    body_lines = lines[2:] if len(lines) >= 2 else []
    header_block = "\n".join(header_lines)

    if not body_lines:
        return [full_text]

    parts: List[str] = []
    current_lines: List[str] = list(header_lines)
    current_len = len(header_block)

    for ln in body_lines:
        if current_len + len(ln) + 1 > max_table_size and len(current_lines) > len(header_lines):
            parts.append("\n".join(current_lines))
            current_lines = list(header_lines) + [ln]
            current_len = len(header_block) + len(ln) + 1
        else:
            current_lines.append(ln)
            current_len += len(ln) + 1

    if len(current_lines) > len(header_lines):
        parts.append("\n".join(current_lines))
    return parts or [full_text]


class FinancialChunker:
    """Produces retrievable chunks with configurable chunking strategies."""

    def __init__(
        self,
        strategy: ChunkStrategy = "metadata_aware",
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        max_table_size: int = 2500,
        include_metadata: bool = True,
    ) -> None:
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_table_size = max_table_size
        self.include_metadata = include_metadata

    def chunk_document(self, doc: ParsedDocument) -> List[Chunk]:
        """Chunk a parsed financial document according to the configured strategy."""
        if self.strategy == "fixed":
            return self._chunk_fixed_or_recursive(doc, use_recursive=False)
        if self.strategy == "recursive":
            return self._chunk_fixed_or_recursive(doc, use_recursive=True)
        if self.strategy == "section_aware":
            return self._chunk_section_aware(doc)
        if self.strategy == "table_aware":
            return self._chunk_table_aware(doc, prepend_metadata=False)
        return self._chunk_table_aware(doc, prepend_metadata=self.include_metadata)

    def _make_chunk(
        self,
        doc: ParsedDocument,
        idx: int,
        raw_text: str,
        section: str,
        page_number: int,
        chunk_type: Literal["text", "table", "mixed"],
        table: Optional[FinancialTable] = None,
        prepend_metadata: bool = False,
    ) -> Chunk:
        meta = doc.metadata
        prefix = (
            _format_metadata_prefix(
                doc,
                section=section,
                page_number=page_number,
                table_title=table.title if table else None,
            )
            + "\n"
            if prepend_metadata
            else ""
        )
        final_text = f"{prefix}{raw_text}".strip()
        evidence_id = f"{meta.document_id}_p{page_number}_c{idx:04d}"
        location = f"{meta.company_name} {meta.filing_type}"
        if meta.fiscal_year:
            location += f" ({meta.fiscal_year})"
        location += f", {section}, Page {page_number}"
        if table:
            location += f", Table: {table.title}"

        return Chunk(
            chunk_id=f"{meta.document_id}_{self.strategy}_{idx:04d}",
            evidence_id=evidence_id,
            document_id=meta.document_id,
            company_name=meta.company_name,
            filing_type=meta.filing_type,
            fiscal_year=meta.fiscal_year,
            page_number=page_number,
            section=section,
            table_id=table.table_id if table else None,
            table_title=table.title if table else None,
            chunk_type=chunk_type,
            strategy=self.strategy,
            text=final_text,
            raw_text=raw_text,
            unit=table.unit if table else None,
            currency=table.currency if table else None,
            reporting_periods=(
                table.reporting_periods if table else meta.reporting_periods
            ),
            source_location=location,
            metadata={
                "filename": meta.filename,
                "table_cells": [c.model_dump() for c in table.cells] if table else [],
            },
        )

    def _chunk_fixed_or_recursive(
        self, doc: ParsedDocument, use_recursive: bool
    ) -> List[Chunk]:
        chunks: List[Chunk] = []
        idx = 0
        splitter = _recursive_split if use_recursive else _fixed_split

        # Combine page texts or section texts in order
        if doc.page_texts:
            for page_num, text in sorted(doc.page_texts.items()):
                for piece in splitter(text, self.chunk_size, self.chunk_overlap):
                    chunks.append(
                        self._make_chunk(
                            doc,
                            idx=idx,
                            raw_text=piece,
                            section="Full Document",
                            page_number=page_num,
                            chunk_type="text",
                            prepend_metadata=False,
                        )
                    )
                    idx += 1
        else:
            for piece in splitter(doc.raw_text, self.chunk_size, self.chunk_overlap):
                chunks.append(
                    self._make_chunk(
                        doc,
                        idx=idx,
                        raw_text=piece,
                        section="Full Document",
                        page_number=1,
                        chunk_type="text",
                        prepend_metadata=False,
                    )
                )
                idx += 1
        return chunks

    def _chunk_section_aware(self, doc: ParsedDocument) -> List[Chunk]:
        chunks: List[Chunk] = []
        idx = 0
        for sec in doc.sections:
            combined = sec.text
            if sec.tables:
                tbl_texts = "\n\n".join(t.structured_text for t in sec.tables)
                combined = f"{combined}\n\n{tbl_texts}".strip() if combined else tbl_texts
            for piece in _recursive_split(combined, self.chunk_size, self.chunk_overlap):
                chunks.append(
                    self._make_chunk(
                        doc,
                        idx=idx,
                        raw_text=piece,
                        section=sec.title,
                        page_number=sec.page_start,
                        chunk_type="mixed" if sec.tables else "text",
                        prepend_metadata=False,
                    )
                )
                idx += 1
        return chunks

    def _chunk_table_aware(
        self, doc: ParsedDocument, prepend_metadata: bool
    ) -> List[Chunk]:
        chunks: List[Chunk] = []
        idx = 0
        seen_tables = set()

        for sec in doc.sections:
            if sec.text.strip():
                for piece in _recursive_split(
                    sec.text, self.chunk_size, self.chunk_overlap
                ):
                    chunks.append(
                        self._make_chunk(
                            doc,
                            idx=idx,
                            raw_text=piece,
                            section=sec.title,
                            page_number=sec.page_start,
                            chunk_type="text",
                            prepend_metadata=prepend_metadata,
                        )
                    )
                    idx += 1

            for table in sec.tables:
                seen_tables.add(table.table_id)
                for table_part in _split_large_table(table, self.max_table_size):
                    chunks.append(
                        self._make_chunk(
                            doc,
                            idx=idx,
                            raw_text=table_part,
                            section=table.section or sec.title,
                            page_number=table.page_number,
                            chunk_type="table",
                            table=table,
                            prepend_metadata=prepend_metadata,
                        )
                    )
                    idx += 1

        # Catch any standalone tables not attached to a section
        for table in doc.tables:
            if table.table_id not in seen_tables:
                for table_part in _split_large_table(table, self.max_table_size):
                    chunks.append(
                        self._make_chunk(
                            doc,
                            idx=idx,
                            raw_text=table_part,
                            section=table.section,
                            page_number=table.page_number,
                            chunk_type="table",
                            table=table,
                            prepend_metadata=prepend_metadata,
                        )
                    )
                    idx += 1

        return chunks
