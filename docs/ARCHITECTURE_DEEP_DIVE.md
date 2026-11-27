# FinLens — Technical Architecture Deep Dive

> Engineering reference covering parsing, table-aware chunking, hybrid retrieval, neural reranking, query decomposition, numeric verification, confidence-aware abstention, and evaluation methodology.

---

## 1. How Financial Document Parsing Works

Financial filings (SEC Forms 10-K, 10-Q, annual reports) mix narrative prose, nested HTML/PDF layout tables, multi-row headers, unit banners (`(In millions, except per-share data)`), and footnote annotations.

FinLens implements a unified `DocumentParser` (`ingestion/parser.py`) dispatching to format-specific extractors:

- **PDF Extraction (`ingestion/pdf_parser.py`)**: Uses `pdfplumber` for line-based and text-aligned table bounding box detection, combined with `PyMuPDF` (`pymupdf`) for fast fallback text extraction. Crucially, prose extraction filters out characters falling inside detected table bounding boxes (`page.filter(...)`) so tabular numbers are not duplicated as flattened unstructured text. Section headings (`PART I`, `ITEM 7`, `Consolidated Statements of Operations`, `Note X`) are tracked across page boundaries.
- **HTML / SEC EDGAR Extraction (`ingestion/html_parser.py` & `data/acquire_data.py`)**: Expands HTML `colspan` and `rowspan` attributes into a dense 2D grid, coalesces SEC inline-XBRL split currency (`<td>$</td><td>198,083</td>`) and percentage (`<td>11</td><td>%</td>`) columns, and skips layout wrapper tables.
- **Structured Table Representation (`ingestion/table_extractor.py`)**: Detects table-wide unit and currency banners, binds every cell to its `(row_label, col_header, reporting_period, unit, currency)`, parses parenthesized negatives like `$(1,234)` into `-1234.0`, tracks row-group subheaders (e.g., `Earnings per share - Basic`), and emits an explicit line-per-row structured text format:
  ```text
  [Table: CONSOLIDATED STATEMENTS OF OPERATIONS | Section: Item 8 | Page: 6 | Unit: million | Currency: USD]
  Columns: Metric | Years Ended September 26, 2026 | September 27, 2025 | September 28, 2024
  Total net sales: Years Ended September 26, 2026: $478,834 million | September 27, 2025: $416,161 million | September 28, 2024: $391,035 million
  ```

---

## 2. Why Table-Aware Chunking Is Necessary

Naive fixed-size or recursive character splitting frequently slices a financial table mid-row, severing numerical cells from their column headers (reporting years) and unit banners (`in millions` vs `in thousands`). When an LLM receives an orphaned row such as `Operating income | 123,216 | 114,301`, it cannot determine which column is 2024 vs 2023 or whether the figure is in millions or thousands.

`FinancialChunker` (`ingestion/chunker.py`) implements five strategies (`fixed`, `recursive`, `section_aware`, `table_aware`, `metadata_aware`):
- **Table integrity**: Tables are kept atomic up to `max_table_size`. If an oversized table must be split, `_split_large_table()` partitions it only along row boundaries and repeats the `[Table: ... | Unit: ...]` banner and `Columns: ...` header on every sub-chunk.
- **Metadata injection**: `metadata_aware` prepends `[Document: ... | Company: ... | Filing: ... | FY: ... | Section: ... | Page: ... | Table: ...]` and preserves cell-level structured metadata (`table_cells`) and stable `evidence_id`s (`{doc_id}_p{page}_c{idx}`).

---

## 3. How Dense Retrieval Works

Dense retrieval (`retrieval/dense.py`, `retrieval/embeddings.py`) encodes both document chunks and user queries into L2-normalized dense embeddings (default: `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, batched encoding with query caching; deterministic `HashingTfidfEmbedder` available for offline/unit-test environments).

Vectors are indexed in a modular `VectorStore` interface backed by `FAISSVectorStore` (`faiss.IndexFlatIP`, exact inner-product search equivalent to cosine similarity on unit-norm vectors). Every search accepts a `document_ids` set to enforce strict document isolation at retrieval time. A `QdrantVectorStoreAdapter` contract is also defined for drop-in distributed vector backend replacement.

---

## 4. How BM25 Works

Dense embeddings often compress exact numerical identifiers, ticker symbols, and accounting phrases into smooth semantic neighborhoods—for instance, confusing `2024` with `2025` or `operating income` with `net income`.

`BM25Retriever` (`retrieval/bm25.py`) uses `BM25Okapi` over a financial-aware tokenizer (`tokenize_financial_text`) that strips internal thousand-separators (`391,035` → `391035`) and preserves hyphens and percentage signs (`10-k`, `fy2024`, `6.4%`). This enables exact lexical matching on accounting line items, fiscal years, and filing codes.

---

## 5. How Hybrid Retrieval and Reciprocal Rank Fusion (RRF) Work

`HybridRetriever` (`retrieval/hybrid.py`) executes dense and BM25 retrieval in parallel (over-fetching `max(2 * top_k, 15)` candidates from each) and merges their rankings via **Reciprocal Rank Fusion (RRF)**:

$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{w_r}{k + \text{rank}_r(d)}$$

with configurable smoothing constant $k = 60$. RRF requires no score calibration between unnormalized BM25 logits and cosine similarities, naturally promotes passages appearing near the top of both lexical and semantic rankings, and supports runtime selection of `dense`, `bm25`, or `hybrid` modes.

---

## 6. How Reranking Improves Evidence Selection

First-stage bi-encoder and BM25 retrievers score query and passage independently. `CrossEncoderReranker` (`retrieval/reranker.py`) jointly encodes `(query, passage)` pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`, capturing fine-grained token-level interactions between the requested metric, company, and reporting year, and converts raw logits via sigmoid normalization. When neural cross-encoder weights are unavailable offline, `FinancialEvidenceReranker` provides an explicit, deterministic multi-feature fallback combining unigram/bigram overlap, reporting-year alignment, table preference for numerical questions, and prior RRF score.

---

## 7. How Query Decomposition Supports Multi-Hop Questions

Complex financial questions—such as *"What was the percentage change in operating income between 2025 and 2026?"* or *"Which segment contributed the largest increase in revenue?"*—require gathering facts across distinct years, tables, or line items before performing arithmetic.

`QueryDecomposer` (`generation/query_decomposer.py`) performs:
1. **Complexity Detection**: Checks for multiple reporting years, YoY/percentage-change/margin/segment-ranking cues, or multi-metric conjunctions. Simple single-fact queries bypass decomposition to avoid unnecessary latency.
2. **Sub-Question Generation**: Produces targeted retrieval sub-queries (e.g., `"operating income 2025"`, `"operating income 2026"`).
3. **Deduplicated Aggregation**: Retrieves per sub-query, boosts passages corroborated by multiple sub-queries, and falls back gracefully to ordinary retrieval if decomposition yields no results.

---

## 8. How Numeric Claim Extraction Works

`NumericClaimExtractor` (`verification/numeric_extractor.py`) parses generated answers into structured `NumericClaim` objects capturing currency prefixes (`$`, `US$`, `USD`, `€`, `£`), scales (`thousand`/`K`, `million`/`M`, `billion`/`B`, `trillion`/`T`), percentages (`%`, `percent`, `bps`), multipliers (`1.45x`), per-share amounts, and negative conventions (`-$45M`, `$(321)`).

Critically, `_is_non_claim_number()` excludes non-quantity numbers: reporting years (`2024`, `FY2025`), page references (`Page 32`), SEC form identifiers (`10-K`, `10-Q`), Item/Note numbers (`Item 7`, `Note 4`), dates (`September 28, 2024`), and `[evidence_id]` citation tags. Each claim is annotated with its closest `metric_hint`, `reporting_period`, and `is_calculated` flag.

---

## 9. How Financial Units Are Normalized

`normalize_quantity()` (`verification/grounding.py`) maps every extracted value and unit into a canonical `NormalizedQuantity` with `(base_value, unit_category, currency, scale_name)`:
- Currency quantities are scaled to base units (`thousand` $\times 10^3$, `million` $\times 10^6$, `billion` $\times 10^9$, `trillion` $\times 10^{12}$), making `$391.0 billion`, `USD 391,000 million`, and `391,000,000,000 USD` mathematically equivalent.
- Percentages, basis points (`bps / 100`), ratios (`x`), per-share values (`EPS`), and share counts occupy distinct `unit_category` namespaces.
- `quantities_match()` enforces strict unit and currency compatibility before numeric comparison—refusing to equate percentages with dollars or USD with EUR, and flagging unscaled factor-of-$10^3$/$10^6$ mismatches as unit inconsistencies.

---

## 10. How Numerical Claims Are Verified

`NumericVerifier` (`verification/claim_verifier.py`) combines two layers:
1. **Evidence Grounding (`ground_claim`)**: Extracts `EvidenceFact` tuples from both structured `table_cells` metadata and chunk prose. A claim is `VERIFIED` only when **normalized value**, **unit category & currency**, **metric alignment** (e.g., `revenue` cannot match `operating income`), and **reporting period** (e.g., `2023` cannot verify `2024`) all agree. If the same metric and period exist in evidence with a materially different value, the claim is marked `CONTRADICTED`.
2. **Deterministic Python Arithmetic Verification**: For derived claims (`percentage change`, `absolute change`), FinLens locates the underlying verified operands in evidence, recomputes `((new - old) / old) * 100` or `new - old` in Python, and flags arithmetic errors as `CONTRADICTED` even when the input numbers were real.

---

## 11. How Confidence-Aware Abstention Works

`ConfidenceScorer` (`verification/confidence.py`) computes a 7-signal `ConfidenceBreakdown` rather than trusting LLM self-reported confidence:
- `retrieval_relevance` (bi-encoder / RRF relevance)
- `reranker_score` (cross-encoder relevance)
- `evidence_coverage` (question keyword overlap in retrieved passages)
- `verification_score` (highest weight, `0.35`, from claim verification)
- `source_consistency` (penalizes contradictions, unit ambiguity, unsupported claims)
- `period_alignment` (penalizes missing requested fiscal years)
- `model_uncertainty_penalty` (penalty when LLM flags insufficient evidence)

`AbstentionGate` (`verification/abstention.py`) combines hard safety gates (any `CONTRADICTED` claim, unit/period inconsistency, zero verified claims when unverified claims exist, missing requested reporting period) with a calibrated `confidence_threshold` (default `0.62`, validated via `evaluation/calibration.py`).

---

## 12. How Hallucination Rate Is Measured

In `evaluation/metrics.py`, **Hallucination Rate** is defined specifically as the proportion of **answered** responses containing at least one numerical claim classified by the grounding verifier as `UNSUPPORTED` or `CONTRADICTED` relative to the retrieved evidence. This separates genuine unsupported fabrications or arithmetic errors from retrieval misses or justified abstentions.

---

## 13. How Ablation Studies Are Conducted

`evaluation/ablation.py` isolates each component's contribution on the verified 60-question SEC EDGAR 10-K dataset:
1. **Experiment 1 (Chunk Size & Strategy)**: Compares `metadata_aware` at `(250/40)`, `(500/80)`, `(900/120)` against `fixed (500/80)` on retrieval recall, numeric accuracy, hallucination rate, and latency.
2. **Experiment 2 (Retriever Ablation)**: Evaluates `Dense`, `BM25`, `Hybrid (RRF)`, and `Hybrid + CrossEncoder Reranker`.
3. **Experiment 3 (Verifier & Abstention Ablation)**: Compares `Hybrid RAG`, `RAG + Numeric Verifier`, and `RAG + Numeric Verifier + Abstention` to quantify hallucination reduction vs coverage.
4. **Experiment 4 (Query Decomposition Ablation)**: Evaluates `RAG` with vs without `QueryDecomposer` exclusively on the 19 multi-hop financial questions.

---

## 14. System Limitations

1. **LLM Provider Dependency**: Without an external API key (`openai`, `openrouter`, or local `ollama`), FinLens runs with `local_fallback` (`finlens-extractive-fallback-v1`), an extractive deterministic synthesizer rather than a generative neural LLM; end-to-end generative hallucination patterns may differ when paired with frontier or smaller open-weight LLMs.
2. **Complex Multi-Table Calculations**: Current deterministic arithmetic verification focuses on YoY percentage changes, absolute deltas, and segment comparisons; complex multi-statement accounting ratios (e.g., ROIC or adjusted EBITDA reconciliations) require explicit formula rules.
3. **Scanned / Image-Only PDFs**: `pdfplumber` and `PyMuPDF` extract native PDF text and vector/text tables; scanned image PDFs without an OCR text layer require integrating OCR (e.g., Tesseract or PaddleOCR) as a future extension.
4. **Single-Turn Corpus Scope**: Cross-filing corporate restructuring adjustments (e.g., restatements across different filing dates) are not automatically reconciled unless explicitly present in the indexed tables.

