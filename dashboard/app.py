"""Streamlit interactive dashboard backed strictly by real FinLens backend services."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_settings
from data.evaluation.build_dataset import load_dataset
from evaluation.ablation import run_all_experiments
from evaluation.baselines import build_finlens_system
from evaluation.benchmark import ensure_evaluation_corpus_indexed, run_benchmark
from retrieval.index_manager import IndexManager
from retrieval.reranker import create_reranker

st.set_page_config(
    page_title="FinLens — Financial Document Intelligence",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_backend():
    settings = get_settings()
    idx_mgr = IndexManager(settings=settings)
    ensure_evaluation_corpus_indexed(idx_mgr)
    reranker = create_reranker(
        backend=settings.reranker_backend, model_name=settings.reranker_model
    )
    pipeline = build_finlens_system(idx_mgr, settings=settings, reranker=reranker)
    return settings, idx_mgr, reranker, pipeline


settings, idx_mgr, reranker, pipeline = load_backend()

if "query_history" not in st.session_state:
    st.session_state["query_history"] = []
if "last_trace" not in st.session_state:
    st.session_state["last_trace"] = None

st.title("FinLens — Financial Document Intelligence & Analytics")
st.caption("Retrieve → Generate → Verify → Decide | Reliability-Oriented Financial RAG")

section = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Document Library",
        "3. Upload Document",
        "4. Ask Questions",
        "5. Retrieved Evidence",
        "6. Numerical Verification",
        "7. Confidence & Abstention",
        "8. Evaluation Metrics",
        "9. Ablation Experiments",
        "10. Error Analysis",
        "11. Latency & Cost",
    ],
)

if section == "1. Overview":
    docs = idx_mgr.list_documents()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Documents", len(docs))
    c2.metric("Indexed Chunks", len(idx_mgr.vector_store.chunks))
    c3.metric("Embedding Model", idx_mgr.embedder.model_name.split("/")[-1])
    c4.metric("Reranker Model", reranker.model_name.split("/")[-1])
    st.markdown(
        """
        **FinLens** prioritizes numerical reliability over fluent guesswork:
        1. **Table-Aware Ingestion**: Preserves row-column-unit-period bindings from PDF and SEC HTML filings.
        2. **Hybrid Retrieval + Cross-Encoder Reranking**: Combines dense semantic vectors (FAISS) with exact financial keyword search (BM25) via Reciprocal Rank Fusion.
        3. **Query Decomposition**: Splits multi-year, segment-comparison, and percentage-change queries into targeted sub-queries.
        4. **Numeric Grounding & Python Arithmetic Verification**: Normalizes units/currencies and validates every claim and calculation against retrieved tables.
        5. **Confidence-Aware Abstention**: Rejects answering when evidence is missing, contradictory, or ambiguous.
        """
    )

elif section == "2. Document Library":
    docs = idx_mgr.list_documents()
    if not docs:
        st.info("No documents indexed yet. Upload a document or run `python main.py --task acquire`.")
    else:
        rows = [
            {
                "document_id": d.metadata.document_id,
                "filename": d.metadata.filename,
                "company": d.metadata.company_name,
                "filing": d.metadata.filing_type,
                "fiscal_year": d.metadata.fiscal_year,
                "pages": d.metadata.total_pages,
                "tables": d.table_count,
                "chunks": d.chunk_count,
            }
            for d in docs
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        selected = st.selectbox("Inspect extracted tables for document", [d.metadata.document_id for d in docs])
        parsed = idx_mgr.get_parsed_document(selected)
        if parsed:
            st.write(f"Sections: {len(parsed.sections)} | Tables: {len(parsed.tables)}")
            for t in parsed.tables[:5]:
                with st.expander(f"{t.title} (Page {t.page_number}, Unit: {t.unit})"):
                    st.code(t.structured_text)

elif section == "3. Upload Document":
    uploaded = st.file_uploader("Upload PDF, HTML, or TXT financial report", type=["pdf", "html", "htm", "txt"])
    col1, col2, col3 = st.columns(3)
    company = col1.text_input("Company Name (optional)")
    filing = col2.text_input("Filing Type (optional, e.g., 10-K)")
    fy = col3.text_input("Fiscal Year (optional, e.g., 2026)")
    if uploaded and st.button("Ingest & Index Document"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = Path(tmp.name)
        rec = idx_mgr.ingest_file(
            tmp_path,
            company_name=company or None,
            filing_type=filing or None,
            fiscal_year=fy or None,
        )
        st.success(f"Indexed {rec.metadata.document_id} ({rec.chunk_count} chunks, {rec.table_count} tables)")

elif section == "4. Ask Questions":
    docs = idx_mgr.list_documents()
    doc_options = {f"{d.metadata.company_name} ({d.metadata.document_id})": d.metadata.document_id for d in docs}
    selected_labels = st.multiselect("Restrict to documents (optional)", list(doc_options.keys()))
    selected_ids = [doc_options[lbl] for lbl in selected_labels] or None

    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Retrieval Mode", ["hybrid", "dense", "bm25"])
    top_n = c2.slider("Rerank Top-N", 1, 10, 5)
    threshold = c3.slider("Confidence Threshold", 0.2, 0.95, float(settings.confidence_threshold), 0.02)

    question = st.text_input(
        "Ask a financial question",
        placeholder="e.g., What was the percentage change in Apple's operating income between 2025 and 2026?",
    )
    if st.button("Run FinLens Pipeline") and question.strip():
        trace = pipeline.answer(
            question=question.strip(),
            document_ids=selected_ids,
            top_n=top_n,
            retrieval_mode=mode,  # type: ignore[arg-type]
            confidence_threshold=threshold,
        )
        st.session_state["last_trace"] = trace
        st.session_state["query_history"].append(
            {
                "question": question.strip(),
                "status": trace.decision.status,
                "confidence": trace.decision.confidence,
                "latency_ms": round(trace.end_to_end_latency_ms, 2),
                "tokens": trace.generated.total_tokens,
                "cost_usd": trace.generated.estimated_cost_usd,
            }
        )

    trace = st.session_state.get("last_trace")
    if trace:
        dec = trace.decision
        if dec.status == "answered":
            st.success(f"**Answer (Confidence: {dec.confidence:.2f} | Verification: {dec.verification_status})**")
            st.write(dec.answer)
        else:
            st.warning(f"**Abstained (Confidence: {dec.confidence:.2f})** — {dec.reason}")
        if dec.sub_queries and len(dec.sub_queries) > 1:
            st.info(f"Decomposed sub-queries: {dec.sub_queries}")

elif section == "5. Retrieved Evidence":
    trace = st.session_state.get("last_trace")
    if not trace:
        st.info("Run a query in '4. Ask Questions' first to inspect retrieved evidence.")
    else:
        for i, p in enumerate(trace.passages, start=1):
            with st.expander(
                f"#{i} {p.chunk.evidence_id} | {p.chunk.source_location} | Rerank={p.rerank_score or p.score:.3f}"
            ):
                st.code(p.chunk.text)

elif section == "6. Numerical Verification":
    trace = st.session_state.get("last_trace")
    if not trace:
        st.info("Run a query in '4. Ask Questions' first.")
    else:
        vr = trace.decision.verification_report
        st.write(f"Overall Status: **{vr.overall_status}** | Verification Score: **{vr.overall_verification_score:.2f}**")
        if vr.claim_results:
            rows = [
                {
                    "raw_claim": r.claim.raw_text,
                    "metric": r.claim.metric_hint,
                    "period": r.claim.reporting_period,
                    "status": r.status.value,
                    "unit_ok": r.unit_consistent,
                    "period_ok": r.period_consistent,
                    "explanation": r.explanation,
                }
                for r in vr.claim_results
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if vr.calculation_checks:
            st.subheader("Deterministic Python Arithmetic Checks")
            st.dataframe(pd.DataFrame([c.model_dump() for c in vr.calculation_checks]), use_container_width=True)

elif section == "7. Confidence & Abstention":
    trace = st.session_state.get("last_trace")
    if trace:
        st.json(trace.decision.confidence_breakdown.model_dump())
    cal_path = settings.reports_dir / "calibration_report.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        st.metric("Calibration ECE", cal["expected_calibration_error"])
        st.metric("Recommended Threshold", cal["recommended_threshold"])
        fig_p = settings.reports_dir / "figures" / "confidence_calibration.png"
        if fig_p.exists():
            st.image(str(fig_p))

elif section == "8. Evaluation Metrics":
    if st.button("Run Benchmark Now"):
        with st.spinner("Running 3-baseline benchmark..."):
            run_benchmark(settings=settings, examples=load_dataset(), index_manager=idx_mgr, reranker=reranker)
    bench_path = settings.reports_dir / "benchmark_results.json"
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(data["summaries"]), use_container_width=True)
        fig_p = settings.reports_dir / "figures" / "baseline_comparison.png"
        if fig_p.exists():
            st.image(str(fig_p))
    else:
        st.info("No benchmark results yet. Click 'Run Benchmark Now' or run `python main.py --task benchmark`.")

elif section == "9. Ablation Experiments":
    if st.button("Run All 4 Ablation Experiments"):
        with st.spinner("Running ablation suite..."):
            run_all_experiments(settings=settings, index_manager=idx_mgr)
    abl_path = settings.reports_dir / "ablation_results.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text(encoding="utf-8"))
        for name, rows in abl.items():
            st.subheader(name.replace("_", " ").title())
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        for img in ("exp1_chunk_size.png", "exp2_retriever_ablation.png", "exp3_verifier_ablation.png", "exp4_query_decomposition.png"):
            p = settings.reports_dir / "figures" / img
            if p.exists():
                st.image(str(p))
    else:
        st.info("No ablation results yet. Click above or run `python main.py --task experiments`.")

elif section == "10. Error Analysis":
    err_path = settings.reports_dir / "error_analysis.json"
    if err_path.exists():
        err = json.loads(err_path.read_text(encoding="utf-8"))
        st.write(f"Total Examples: {err['total_examples']} | Total Failures: {err['total_failures']}")
        st.json({"primary_counts": err["primary_counts"], "sub_category_counts": err["sub_category_counts"]})
        if err["cases"]:
            st.dataframe(pd.DataFrame(err["cases"]), use_container_width=True)
    else:
        st.info("Run benchmark first to generate error analysis.")

elif section == "11. Latency & Cost":
    hist = st.session_state.get("query_history", [])
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)
    bench_path = settings.reports_dir / "benchmark_results.json"
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        cols = [
            "system_name",
            "mean_retrieval_latency_ms",
            "mean_rerank_latency_ms",
            "mean_generation_latency_ms",
            "mean_verification_latency_ms",
            "mean_end_to_end_latency_ms",
            "total_tokens",
            "total_estimated_cost_usd",
        ]
        st.dataframe(pd.DataFrame(data["summaries"])[cols], use_container_width=True)

