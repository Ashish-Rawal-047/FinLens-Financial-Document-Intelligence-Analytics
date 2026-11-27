# FinLens — Financial Document Intelligence & Analytics

> A reliability-oriented financial RAG platform implementing **Retrieve → Generate → Verify → Decide** to extract, cross-examine, and verify numerical claims from SEC filings and financial reports.

---

## Overview

**FinLens** is an end-to-end financial document intelligence platform built to answer complex questions over SEC Form 10-K/10-Q filings, annual reports, and financial statements while actively preventing and measuring numerical hallucinations.

Conventional RAG chatbots optimize for fluent text generation (`Retrieve → Generate`). FinLens prioritizes **measurable answer reliability** (`Retrieve → Generate → Verify → Decide`): it preserves tabular structure during ingestion, combines semantic and lexical search with cross-encoder reranking, decomposes multi-hop financial queries, deterministically verifies extracted numbers, units, reporting periods, and Python-recomputed arithmetic against retrieved source tables, and abstains when evidence is insufficient or contradictory.

---

## Key Features

- **Financial Document Ingestion (`ingestion/`)**: Parses PDF (`pdfplumber`, `PyMuPDF`), HTML/SEC EDGAR inline-XBRL (`BeautifulSoup`, `lxml`), and plain text filings while tracking document IDs, company names, filing types, fiscal years, page numbers, and section headers.
- **Table-Aware Extraction & Chunking (`ingestion/table_extractor.py`, `ingestion/chunker.py`)**: Expands `colspan`/`rowspan`, coalesces split currency/percentage columns, parses parenthesized negatives (`$(321)` → `-321.0`), binds every value to its row label, reporting period, and unit banner, and supports five configurable chunking strategies (`fixed`, `recursive`, `section_aware`, `table_aware`, `metadata_aware`).
- **Hybrid Retrieval & Cross-Encoder Reranking (`retrieval/`)**: Combines `FAISSVectorStore` (`all-MiniLM-L6-v2` dense embeddings) with financial-aware `BM25Retriever` (`rank-bm25`) via **Reciprocal Rank Fusion (RRF)**, followed by second-stage `CrossEncoder` reranking (`ms-marco-MiniLM-L-6-v2`, with a documented deterministic fallback when offline) and strict per-document isolation.
- **Query Decomposition (`generation/query_decomposer.py`)**: Detects multi-year comparisons, percentage changes, and segment-level comparisons, decomposing complex queries into targeted sub-queries while leaving simple lookups untouched.
- **Provider-Independent LLM Generation (`generation/`)**: Supports OpenAI, OpenRouter, Ollama, and OpenAI-compatible APIs via environment variables, plus a deterministic `local_fallback` extractive synthesizer for reproducible offline testing without paid API keys.
- **Numeric Grounding & Verification Engine (`verification/`)**:
  - Extracts currency, scale (`thousand`/`million`/`billion`/`trillion`), percentage, ratio (`x`), and per-share claims while filtering out reporting years, page numbers, and form codes (`10-K`).
  - Normalizes quantities into canonical units (`$391.0 billion` == `USD 391,000 million`).
  - Checks value, unit/currency compatibility, metric alignment, and reporting-period alignment.
  - Independently recomputes percentage changes (`((new - old) / old) × 100`) and absolute deltas in Python.
- **Confidence-Aware Abstention (`verification/confidence.py`, `verification/abstention.py`)**: Combines retrieval relevance, reranker score, keyword coverage, numeric verification score, source consistency, period alignment, and uncertainty penalties against a configurable threshold.
- **Evaluation, Baselines, Ablations & Error Analysis (`evaluation/`)**: Implements 9 metrics, 3 baselines (`LLM Only`, `Standard RAG`, `Proposed FinLens`), 4 ablation experiments, calibration curves (ECE & Brier score), and structured failure taxonomy (`retrieval_failure`, `generation_hallucination`, `table_parsing_failure`, `abstention_error`).
- **Production FastAPI Backend & Streamlit Dashboard (`api/`, `dashboard/`)**: Full REST API with Pydantic schemas, document upload/isolation, LRU caching, request IDs, latency/token telemetry, and an 11-section Streamlit dashboard.

---

## System Architecture

```text
Question
   │
   ▼
Query Complexity Check & Decomposition (when multi-hop)
   │
   ▼
Hybrid Retrieval (FAISS Dense + Financial BM25 + RRF)
   │
   ▼
Cross-Encoder Re-Ranking (ms-marco-MiniLM-L-6-v2)
   │
   ▼
Structured LLM Generation (with [evidence_id] citations)
   │
   ▼
Numeric Claim Extraction → Unit Normalization → Evidence Grounding → Python Arithmetic Check
   │
   ▼
Multi-Signal Confidence Gate
   ├── Confident & Verified ──▶ Answer + Citations + Verification Report
   └── Insufficient / Contradicted ──▶ Explicit Abstention + Reason
```

For an in-depth engineering explanation of every subsystem, see [Architecture Deep Dive](docs/ARCHITECTURE_DEEP_DIVE.md).

---

## Project Structure

```text
FinLens-Financial-Document-Intelligence-Analytics/
├── api/                  # FastAPI service (main.py, schemas, dependencies, routes)
├── config/               # Centralized Pydantic settings & structured logging
├── dashboard/            # Optional Streamlit analytics & QA dashboard
├── data/
│   ├── acquire_data.py   # Reproducible SEC EDGAR 10-K fetcher & PDF/HTML extractor
│   ├── evaluation/       # Verified 60-question benchmark dataset & builder
│   ├── raw/              # Sample report & downloaded SEC filings
│   └── processed/        # Persisted FAISS, BM25, and parsed document registry
├── docs/                 # Deep-dive technical documentation
├── evaluation/           # Metrics, baselines, benchmark, ablations, calibration, error analysis
├── experiments/          # Saved outputs for chunk_size, retrieval, verifier, query_decomposition
├── generation/           # LLM client, prompts, query decomposer, structured generator
├── ingestion/            # PDF/HTML parsers, table extractor, 5 chunking strategies, metadata
├── reports/              # Benchmark/ablation JSON/CSV/Markdown reports & Matplotlib figures
├── retrieval/            # Embeddings, FAISS/VectorStore, BM25, RRF hybrid, CrossEncoder reranker
├── tests/                # 22 deterministic unit & API integration tests
├── verification/         # Numeric extractor, unit normalizer, grounding, Python arithmetic, abstention
├── .env.example
├── main.py               # CLI workflow entrypoint
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/Ashish-Rawal-047/FinLens-Financial-Document-Intelligence-Analytics.git
cd FinLens-Financial-Document-Intelligence-Analytics

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to configure your LLM provider (`openai`, `openrouter`, `ollama`, or `local_fallback` for offline evaluation) and retrieval/confidence parameters.

---

## Execution Instructions

### 1. Acquire Official SEC EDGAR 10-K Filings & Build Evaluation Dataset

```bash
python main.py --task acquire
```

Downloads the latest Form 10-K filings for Apple Inc. (`AAPL`), Microsoft Corporation (`MSFT`), and NVIDIA Corporation (`NVDA`) from SEC EDGAR, extracts aligned financial tables into clean HTML and PDF files, and builds the 60-question source-verified dataset at `data/evaluation/finlens_eval_dataset.json`.

### 2. CLI Commands

```bash
# Ingest a financial PDF or HTML document
python main.py --task ingest --file data/raw/sample_financial_report.html --company "Acme Financial Corp" --filing-type 10-K --fiscal-year 2024

# Query the indexed documents with verification & abstention
python main.py --task query --question "What was Apple's total net sales in 2024?"

# Run the 3-baseline benchmark (outputs to reports/)
python main.py --task benchmark

# Run all 4 ablation experiments (outputs to experiments/ and reports/figures/)
python main.py --task experiments
```

### 3. FastAPI Production Service

```bash
uvicorn api.main:app --reload
```

- Interactive Swagger UI: `http://localhost:8000/docs`
- Endpoints:
  - `GET /health` — Service health, model backends, index stats
  - `POST /documents/upload` — Upload & index PDF/HTML/TXT with size/type validation
  - `GET /documents` & `GET /documents/{document_id}` — List documents and inspect extracted tables/sections
  - `POST /retrieve` — Hybrid/Dense/BM25 retrieval with optional cross-encoder reranking
  - `POST /query` — End-to-end Retrieve → Generate → Verify → Decide pipeline
  - `POST /verify` — Standalone numerical claim verification against evidence
  - `POST /evaluate` & `GET /metrics` — Trigger evaluation runs and read runtime telemetry

#### API Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Apple total net sales in 2024?", "retrieval_mode": "hybrid"}'
```

### 4. Streamlit Dashboard (Optional)

```bash
streamlit run dashboard/app.py
```

### 5. Automated Tests

```bash
python -m pytest -v
```

---

## Benchmark & Experimental Results

Evaluated on the **60-question source-verified SEC EDGAR 2026 Form 10-K dataset** (`AAPL`, `MSFT`, `NVDA` — 48 answerable questions across direct lookups, table lookups, YoY comparisons, percentage calculations, and segment comparisons; 12 unanswerable/ambiguous questions) using `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `local_fallback` extractive synthesis (`finlens-extractive-fallback-v1`):

### Baseline Comparison (`reports/benchmark_results.json`)

| System | Retrieval Recall | Coverage | Numeric Accuracy (All) | Answered Numeric Accuracy | Exact Match | Hallucination Rate | Abstention Recall | Mean E2E Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: LLM Only** | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.08 |
| **Baseline 2: Standard RAG** | 0.7917 | 1.0000 | 0.6042 | 0.6042 | 0.4583 | 0.1833 | 0.0000 | 39.14 |
| **Proposed: FinLens** | **1.0000** | 0.6667 | **0.7292** | **0.8974** | **0.6250** | **0.0500** | **0.9167** | 127.01 |

- **Confidence Calibration**: ECE = `0.1435`, Brier Score = `0.1596`, Recommended Threshold = `0.65`.
- **Error Analysis (`reports/error_analysis.json`)**: Standard RAG had `37` total failures (`10` retrieval failures, `27` generation hallucinations); FinLens reduced failures to `16` (`0` retrieval failures, `7` generation hallucinations, `9` conservative abstention errors).

### Ablation Highlights (`reports/ablation_results.json`)

1. **Experiment 1 — Chunk Size & Strategy**: `metadata_aware (900/120)` achieved `1.0000` retrieval recall and `0.7292` numeric accuracy (`0.9167` abstention recall), outperforming `fixed (500/80)` (`0.8958` retrieval recall, `0.6667` numeric accuracy, `0.6667` abstention recall).
2. **Experiment 2 — Retriever Ablation**: Retrieval recall progressed monotonically across `Dense` (`0.7917`) → `BM25` (`0.8542`) → `Hybrid RRF` (`0.9167`) → `Hybrid + CrossEncoder Reranker` (`0.9792`), lifting overall numeric accuracy from `0.5208` to `0.7292`.
3. **Experiment 3 — Numeric Verifier & Abstention**: Adding verification and confidence-aware abstention to Hybrid RAG cut the hallucination rate from `0.1833` to `0.0500` while raising abstention recall from `0.0000` to `0.9167`.
4. **Experiment 4 — Query Decomposition (19 Multi-Hop Questions)**: Adding `QueryDecomposer` raised multi-hop retrieval recall from `0.9444` to `1.0000`, improved answered numeric accuracy from `0.6364` to `0.7778`, and reduced multi-hop hallucination rate from `0.2727` to `0.2222`.

### Visualizations

- [Baseline Comparison](reports/figures/baseline_comparison.png)
- [Confidence Calibration & Threshold Trade-off](reports/figures/confidence_calibration.png)
- [Experiment 1: Chunk Size & Strategy](reports/figures/exp1_chunk_size.png)
- [Experiment 2: Retriever Ablation](reports/figures/exp2_retriever_ablation.png)
- [Experiment 3: Verifier & Abstention](reports/figures/exp3_verifier_ablation.png)
- [Experiment 4: Query Decomposition](reports/figures/exp4_query_decomposition.png)

---

## Limitations & Future Improvements

- **Offline Generative Evaluation**: Benchmarks above were measured with the deterministic `local_fallback` synthesizer; configuring `FINLENS_LLM_PROVIDER=openai` (or `openrouter` / `ollama`) with an API key enables neural LLM benchmarking under identical verification and abstention gates.
- **OCR for Scanned PDFs**: Current PDF ingestion targets text-native filings (`pdfplumber`/`PyMuPDF`); scanned image PDFs require adding an OCR pre-processing stage.
- **Additional Accounting Formulas**: Future extensions include automated balance-sheet identity checks (`Assets = Liabilities + Equity`), multi-company cross-filing normalization, and distributed Qdrant indexing.

---

## Author

**Ashish Rawal**  
Built as an end-to-end engineering exploration of **reliability-oriented RAG, information retrieval, numerical grounding, and financial NLP**.
