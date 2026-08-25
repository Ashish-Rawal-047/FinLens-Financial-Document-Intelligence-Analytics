# FinLens — Financial Document Intelligence & Analytics

> A reliable RAG-based system for querying, analyzing, and validating information from long-context financial documents.

## Overview

**FinLens** is a financial document intelligence platform designed to answer questions over documents such as SEC filings, annual reports, and financial statements while reducing numerical hallucinations.

Unlike a standard RAG chatbot, FinLens focuses on **measuring and improving answer reliability**. The system retrieves relevant evidence, generates an answer, verifies numerical claims against the source documents, and can abstain when the retrieved evidence is insufficient.

The project combines **information retrieval, NLP/LLMs, data analytics, and evaluation** into a single end-to-end pipeline.

## Key Features

* 📄 **Financial Document Processing**

  * Parse SEC filings and financial reports
  * Handle long-context documents
  * Table-aware document chunking

* 🔎 **Hybrid Retrieval**

  * Dense vector retrieval for semantic similarity
  * BM25 for keyword and exact-term matching
  * Configurable retrieval pipeline

* 🧠 **Query Decomposition**

  * Break complex multi-hop questions into smaller retrieval queries
  * Improve retrieval for questions requiring multiple pieces of evidence

* 🎯 **Re-ranking**

  * Re-rank retrieved passages based on query relevance
  * Improve the quality of context provided to the LLM

* 🛡️ **Numeric Grounding**

  * Identify numerical claims in generated answers
  * Verify numbers against retrieved source spans
  * Detect unsupported or inconsistent financial figures

* 🚫 **Confidence-Aware Abstention**

  * Estimate whether an answer has sufficient supporting evidence
  * Abstain when confidence is too low rather than generating an unreliable answer

* 📊 **Hallucination Evaluation**

  * Numeric accuracy
  * Exact-match / tolerance-based accuracy
  * Hallucination rate
  * Abstention precision and recall
  * Retrieval and generation error analysis

* ⚡ **Production-Oriented API**

  * FastAPI inference service
  * Latency logging
  * Token/cost tracking
  * Support for caching and batching

---

## System Architecture

```text
                ┌─────────────────────┐
                │ Financial Documents │
                │ 10-K / Reports      │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Document Parser     │
                │ + Table Extraction  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Table-Aware         │
                │ Chunking            │
                └──────────┬──────────┘
                           │
                           ▼
             ┌────────────────────────────┐
             │      Hybrid Retrieval      │
             │                            │
             │ Dense Retrieval + BM25     │
             └────────────┬───────────────┘
                          │
                          ▼
                ┌─────────────────────┐
                │     Re-Ranker       │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Query Decomposition │
                │   (when required)   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │    LLM Generation   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Numeric Grounding   │
                │     Verifier        │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Confidence Gate    │
                └───────┬─────┬───────┘
                        │     │
                  Confident   Low
                        │     │
                        ▼     ▼
                     Answer  Abstain
```

## Problem Statement

Financial documents contain large amounts of numerical and structured information.

A conventional RAG system can retrieve relevant text and produce fluent answers, but it may still generate incorrect numbers due to:

* Retrieval failures
* Incorrect table interpretation
* Context truncation
* LLM arithmetic errors
* Confusion between similar financial metrics
* Unsupported numerical claims
* Multi-hop reasoning failures

For financial applications, a plausible-looking but incorrect number can be significantly more problematic than an explicit refusal to answer.

FinLens therefore treats **answer reliability as a measurable engineering objective** rather than simply optimizing for fluent responses.

---

## Example Questions

FinLens is designed to handle questions such as:

```text
What was Apple's total revenue in 2024 compared with 2023?
```

```text
What percentage did operating income change between 2023 and 2024?
```

```text
Which segment contributed the largest increase in revenue,
and by how much?
```

```text
What was the company's free cash flow in 2024,
and how did it compare with 2023?
```

For complex questions, the system can decompose the query into multiple retrieval steps before generating the final answer.

---

## Evaluation Framework

The core objective of FinLens is not simply:

> "Can the model answer the question?"

Instead, the project evaluates:

> **"Can the system answer correctly, provide evidence for the answer, and recognize when it should not answer?"**

### Metrics

| Metric                     | Purpose                                                       |
| -------------------------- | ------------------------------------------------------------- |
| Numeric Accuracy           | Measures correctness of numerical answers                     |
| Exact Match                | Measures exact answer agreement                               |
| Numeric Tolerance Accuracy | Handles acceptable numerical differences                      |
| Hallucination Rate         | Measures unsupported generated claims                         |
| Abstention Precision       | Measures whether abstentions are justified                    |
| Abstention Recall          | Measures how many unreliable questions are correctly rejected |
| Retrieval Recall           | Measures whether required evidence was retrieved              |
| Latency                    | Measures inference performance                                |
| Token/Cost Usage           | Measures LLM inference efficiency                             |

---

## Experimental Design

### 1. Chunk Size Experiment

Evaluate multiple chunk sizes to determine how document segmentation affects retrieval and answer quality.

```text
Small chunks
     │
     ├── Better precision
     └── Less context

Large chunks
     │
     ├── More context
     └── Potentially lower retrieval precision
```

Compare:

* Retrieval performance
* Numeric accuracy
* Hallucination rate
* Latency

### 2. Retriever Ablation

Compare:

```text
Dense Retrieval
      ↓
Hybrid Retrieval
      ↓
Hybrid + Re-Ranker
```

Measure the impact of each component on retrieval and downstream answer quality.

### 3. Hallucination Verifier Ablation

Compare:

```text
RAG
vs.
RAG + Numeric Verifier
vs.
RAG + Numeric Verifier + Abstention
```

The goal is to quantify how much the verifier reduces unsupported numerical claims.

### 4. Query Decomposition Ablation

Compare performance on multi-hop questions:

```text
Standard RAG
vs.
RAG + Query Decomposition
```

This helps determine whether decomposition improves retrieval for questions requiring evidence from multiple sections or tables.

---

## Error Analysis

Every failed answer is categorized into one of three primary failure modes.

### Retrieval Failure

The required evidence was not retrieved.

```text
Question
   ↓
Relevant information exists
   ↓
Retriever fails
   ↓
LLM receives insufficient context
```

### Generation Hallucination

The correct evidence was retrieved, but the LLM generated an unsupported or incorrect claim.

```text
Question
   ↓
Correct evidence retrieved
   ↓
LLM generates incorrect number
   ↓
Verifier detects mismatch
```

### Table Parsing Failure

The information exists in a table, but the parser incorrectly extracts or represents it.

```text
Financial Table
      ↓
Incorrect extraction
      ↓
Incorrect context
      ↓
Incorrect answer
```

This separation allows the system to distinguish **retrieval problems from generation problems**, which is critical when improving RAG systems.

---

## Dataset

The evaluation dataset is built from publicly available financial documents such as:

* SEC EDGAR filings
* Annual reports
* Public financial statements

A manually labeled evaluation set of approximately **50–100 questions** is created with:

* Ground-truth answers
* Expected numerical values
* Source document
* Supporting evidence spans
* Question type
* Difficulty
* Multi-hop requirement

Example annotation:

```json
{
  "question": "What was revenue in 2024?",
  "ground_truth": 391035,
  "unit": "million USD",
  "document": "company_10k_2024",
  "source_section": "Consolidated Statements of Operations"
}
```

---

## Technology Stack

### Core

* Python
* FastAPI
* LLM APIs / open-source LLMs
* NumPy
* Pandas

### Retrieval

* BM25
* Vector embeddings
* FAISS / Qdrant
* Hybrid retrieval
* Neural re-ranking

### Document Processing

* PDF parsing
* HTML parsing
* Table extraction
* Metadata-aware chunking

### Evaluation

* Custom evaluation harness
* Exact-match evaluation
* Numeric tolerance evaluation
* Hallucination detection
* Retrieval metrics
* Ablation studies

---

## Project Structure

```text
FinLens-Financial-Document-Intelligence-Analytics/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── ingestion/
│   ├── parser.py
│   ├── table_extractor.py
│   └── chunker.py
│
├── retrieval/
│   ├── dense.py
│   ├── bm25.py
│   ├── hybrid.py
│   └── reranker.py
│
├── generation/
│   ├── query_decomposer.py
│   └── generator.py
│
├── verification/
│   ├── numeric_extractor.py
│   ├── grounding.py
│   └── abstention.py
│
├── evaluation/
│   ├── metrics.py
│   ├── benchmark.py
│   ├── ablation.py
│   └── error_analysis.py
│
├── api/
│   └── main.py
│
├── experiments/
│   ├── chunk_size/
│   ├── retrieval/
│   └── verifier/
│
├── notebooks/
│
├── tests/
│
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/FinLens-Financial-Document-Intelligence-Analytics.git

cd FinLens-Financial-Document-Intelligence-Analytics
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment file:

```bash
cp .env.example .env
```

Add the required API keys and configuration values.

---

## Running the System

Start the FastAPI server:

```bash
uvicorn api.main:app --reload
```

The API will be available locally at:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

---

## Example Pipeline

```python
question = """
What was the percentage change in operating income
between 2023 and 2024?
"""

# 1. Decompose question if necessary
sub_queries = decompose_query(question)

# 2. Retrieve evidence
documents = hybrid_retriever.retrieve(sub_queries)

# 3. Re-rank evidence
context = reranker.rank(documents)

# 4. Generate answer
answer = generator.generate(question, context)

# 5. Verify numerical claims
verification = numeric_verifier.verify(answer, context)

# 6. Decide whether to answer
if verification.confidence < THRESHOLD:
    return abstain()

return answer
```

---

## Baselines

FinLens is evaluated against two baselines.

### LLM-Only

```text
Question → LLM → Answer
```

No retrieval or external evidence.

### Standard RAG

```text
Question
   ↓
Embedding Retrieval
   ↓
Context
   ↓
LLM
   ↓
Answer
```

### FinLens

```text
Question
   ↓
Query Decomposition
   ↓
Hybrid Retrieval
   ↓
Re-Ranking
   ↓
LLM
   ↓
Numeric Verification
   ↓
Confidence Gate
   ↓
Answer / Abstain
```

This allows the contribution of each component to be measured independently.

---

## Key Research Questions

The project investigates:

1. Does hybrid retrieval outperform dense-only retrieval on financial documents?
2. How much does re-ranking improve numerical QA?
3. Does query decomposition improve multi-hop financial questions?
4. How much can numeric grounding reduce hallucination rates?
5. Can confidence-aware abstention improve reliability without rejecting too many correct answers?
6. When a system produces an incorrect number, was the failure caused by retrieval, parsing, or generation?
7. What trade-offs exist between accuracy, hallucination rate, latency, and inference cost?

---

## Future Improvements

Potential extensions include:

* Citation-aware answer generation
* Automated financial table understanding
* Cross-document reasoning
* Multi-company comparison
* Temporal financial reasoning
* Knowledge graph integration
* More sophisticated confidence calibration
* Streaming retrieval
* Response caching
* Batch inference
* Distributed vector search
* Evaluation on larger financial QA benchmarks

---

## Why FinLens?

Most RAG projects focus on:

> **Retrieve → Generate**

FinLens focuses on:

> **Retrieve → Generate → Verify → Decide**

The central idea is to make financial document QA **measurable, auditable, and reliability-aware**, rather than evaluating a RAG system solely by whether its answers sound convincing.

---

## Author

**Ashish Rawal**

Built as a project exploring **LLMs, information retrieval, financial data analytics, and reliable AI systems**.
