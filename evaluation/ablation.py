"""Four reproducible ablation experiments for FinLens."""

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config.logging_config import get_logger
from config.settings import Settings, get_settings
from evaluation.baselines import FinLensSystem
from evaluation.benchmark import ensure_evaluation_corpus_indexed, evaluate_system_on_dataset
from evaluation.metrics import EvalExample, EvaluationSummary
from ingestion.chunker import FinancialChunker
from ingestion.metadata import ParsedDocument
from retrieval.embeddings import BaseEmbedder, create_embedder
from retrieval.index_manager import IndexManager
from retrieval.reranker import BaseReranker, create_reranker

logger = get_logger(__name__)


def run_chunk_size_experiment(
    parsed_docs: List[ParsedDocument],
    examples: List[EvalExample],
    embedder: BaseEmbedder,
    reranker: BaseReranker,
    settings: Settings,
) -> List[dict]:
    """Experiment 1: Compare chunk sizes and overlaps on retrieval, numeric accuracy, hallucination, and latency."""
    configs = [
        {"chunk_size": 250, "chunk_overlap": 40, "strategy": "metadata_aware"},
        {"chunk_size": 500, "chunk_overlap": 80, "strategy": "metadata_aware"},
        {"chunk_size": 900, "chunk_overlap": 120, "strategy": "metadata_aware"},
        {"chunk_size": 500, "chunk_overlap": 80, "strategy": "fixed"},
    ]
    results = []
    # Use a representative subset if dataset is large? 60 examples runs in seconds, so run full dataset!
    for cfg in configs:
        with tempfile.TemporaryDirectory() as tmpdir:
            idx_mgr = IndexManager(
                settings=settings,
                embedder=embedder,
                persist_dir=Path(tmpdir),
                auto_load=False,
            )
            chunker = FinancialChunker(
                strategy=cfg["strategy"],
                chunk_size=cfg["chunk_size"],
                chunk_overlap=cfg["chunk_overlap"],
                max_table_size=settings.max_table_size,
                include_metadata=True,
            )
            total_chunks = 0
            total_chars = 0
            for doc in parsed_docs:
                chunks = chunker.chunk_document(doc)
                total_chunks += len(chunks)
                total_chars += sum(len(c.text) for c in chunks)
                idx_mgr.index_parsed_document(doc, chunks, strategy=cfg["strategy"], save_after=False)

            sys_obj = FinLensSystem(
                index_manager=idx_mgr,
                settings=settings,
                reranker=reranker,
                retrieval_mode="hybrid",
                use_reranker=True,
                use_decomposition=True,
                use_verifier=True,
                use_abstention=True,
                system_name=f"{cfg['strategy']}_sz{cfg['chunk_size']}_ov{cfg['chunk_overlap']}",
            )
            summary, _ = evaluate_system_on_dataset(sys_obj, examples)
            row = summary.model_dump()
            row["chunk_size"] = cfg["chunk_size"]
            row["chunk_overlap"] = cfg["chunk_overlap"]
            row["chunk_strategy"] = cfg["strategy"]
            row["total_chunks"] = total_chunks
            row["mean_chunk_chars"] = round(total_chars / max(total_chunks, 1), 1)
            results.append(row)

    out_dir = settings.experiments_dir / "chunk_size"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(out_dir / "results.csv", index=False)

    # Plot Chunk Size experiment
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = [f"{r['chunk_strategy']}\n({r['chunk_size']}/{r['chunk_overlap']})" for r in results]
    x = range(len(labels))
    w = 0.25
    ax.bar([i - w for i in x], [r["retrieval_recall"] for r in results], width=w, label="Retrieval Recall")
    ax.bar(x, [r["numeric_accuracy"] for r in results], width=w, label="Numeric Accuracy")
    ax.bar([i + w for i in x], [r["hallucination_rate"] for r in results], width=w, label="Hallucination Rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Experiment 1: Chunk Size & Strategy Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig_path = settings.reports_dir / "figures" / "exp1_chunk_size.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    return results


def run_retriever_ablation(
    idx_mgr: IndexManager,
    examples: List[EvalExample],
    reranker: BaseReranker,
    settings: Settings,
) -> List[dict]:
    """Experiment 2: Compare Dense vs BM25 vs Hybrid vs Hybrid + Reranker."""
    variants = [
        ("Dense Retrieval", "dense", False),
        ("BM25 Retrieval", "bm25", False),
        ("Hybrid Retrieval (RRF)", "hybrid", False),
        ("Hybrid + CrossEncoder Reranker", "hybrid", True),
    ]
    results = []
    for name, mode, use_rer in variants:
        sys_obj = FinLensSystem(
            index_manager=idx_mgr,
            settings=settings,
            reranker=reranker if use_rer else None,
            retrieval_mode=mode,  # type: ignore[arg-type]
            use_reranker=use_rer,
            use_decomposition=False,
            use_verifier=True,
            use_abstention=True,
            system_name=name,
        )
        summary, _ = evaluate_system_on_dataset(sys_obj, examples)
        results.append(summary.model_dump())

    out_dir = settings.experiments_dir / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(out_dir / "results.csv", index=False)

    df = pd.DataFrame(results).set_index("system_name")[
        ["retrieval_recall", "numeric_accuracy", "answered_numeric_accuracy"]
    ]
    ax = df.plot(kind="bar", figsize=(9.5, 4.2), rot=12, colormap="viridis")
    ax.set_title("Experiment 2: Retriever Ablation")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(settings.reports_dir / "figures" / "exp2_retriever_ablation.png", dpi=150)
    plt.close()
    return results


def run_verifier_ablation(
    idx_mgr: IndexManager,
    examples: List[EvalExample],
    reranker: BaseReranker,
    settings: Settings,
) -> List[dict]:
    """Experiment 3: Compare RAG vs RAG + Numeric Verifier vs RAG + Verifier + Abstention."""
    variants = [
        ("Standard Hybrid RAG", False, False),
        ("RAG + Numeric Verifier", True, False),
        ("RAG + Verifier + Abstention", True, True),
    ]
    results = []
    for name, use_ver, use_abs in variants:
        sys_obj = FinLensSystem(
            index_manager=idx_mgr,
            settings=settings,
            reranker=reranker,
            retrieval_mode="hybrid",
            use_reranker=True,
            use_decomposition=True,
            use_verifier=use_ver,
            use_abstention=use_abs,
            system_name=name,
        )
        summary, preds = evaluate_system_on_dataset(sys_obj, examples)
        row = summary.model_dump()
        row["unsupported_claims_total"] = sum(p.unsupported_claims_count for p in preds)
        row["contradicted_claims_total"] = sum(p.contradicted_claims_count for p in preds)
        results.append(row)

    out_dir = settings.experiments_dir / "verifier"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(out_dir / "results.csv", index=False)

    df = pd.DataFrame(results).set_index("system_name")[
        ["answered_numeric_accuracy", "hallucination_rate", "answer_coverage", "abstention_recall"]
    ]
    ax = df.plot(kind="bar", figsize=(9.5, 4.2), rot=10, colormap="Paired")
    ax.set_title("Experiment 3: Numeric Verifier & Abstention Ablation")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(settings.reports_dir / "figures" / "exp3_verifier_ablation.png", dpi=150)
    plt.close()
    return results


def run_decomposition_ablation(
    idx_mgr: IndexManager,
    examples: List[EvalExample],
    reranker: BaseReranker,
    settings: Settings,
) -> List[dict]:
    """Experiment 4: Standard RAG vs RAG + Query Decomposition on multi-hop questions."""
    multi_hop_examples = [e for e in examples if e.multi_hop]
    variants = [
        ("RAG (No Decomposition)", False),
        ("RAG + Query Decomposition", True),
    ]
    results = []
    for name, use_dec in variants:
        sys_obj = FinLensSystem(
            index_manager=idx_mgr,
            settings=settings,
            reranker=reranker,
            retrieval_mode="hybrid",
            use_reranker=True,
            use_decomposition=use_dec,
            use_verifier=True,
            use_abstention=True,
            system_name=name,
        )
        summary, _ = evaluate_system_on_dataset(sys_obj, multi_hop_examples)
        results.append(summary.model_dump())

    out_dir = settings.experiments_dir / "query_decomposition"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(out_dir / "results.csv", index=False)

    df = pd.DataFrame(results).set_index("system_name")[
        ["retrieval_recall", "numeric_accuracy", "numeric_tolerance_accuracy"]
    ]
    ax = df.plot(kind="bar", figsize=(8.2, 4.0), rot=0, colormap="Accent")
    ax.set_title("Experiment 4: Query Decomposition Ablation (Multi-Hop Questions)")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(settings.reports_dir / "figures" / "exp4_query_decomposition.png", dpi=150)
    plt.close()
    return results


def run_all_experiments(
    settings: Optional[Settings] = None,
    index_manager: Optional[IndexManager] = None,
) -> Dict[str, List[dict]]:
    """Run all four FinLens ablation experiments and save artifacts + plots."""
    from data.evaluation.build_dataset import load_dataset

    s = settings or get_settings()
    idx_mgr = index_manager or IndexManager(settings=s)
    ensure_evaluation_corpus_indexed(idx_mgr)
    examples = load_dataset()
    reranker = create_reranker(backend=s.reranker_backend, model_name=s.reranker_model)

    parsed_docs = [
        doc
        for rec in idx_mgr.list_documents()
        if (doc := idx_mgr.get_parsed_document(rec.metadata.document_id)) is not None
    ]

    logger.info("Running Experiment 1: Chunk Size...")
    exp1 = run_chunk_size_experiment(parsed_docs, examples, idx_mgr.embedder, reranker, s)

    logger.info("Running Experiment 2: Retriever Ablation...")
    exp2 = run_retriever_ablation(idx_mgr, examples, reranker, s)

    logger.info("Running Experiment 3: Verifier & Abstention Ablation...")
    exp3 = run_verifier_ablation(idx_mgr, examples, reranker, s)

    logger.info("Running Experiment 4: Query Decomposition Ablation...")
    exp4 = run_decomposition_ablation(idx_mgr, examples, reranker, s)

    summary_payload = {
        "chunk_size": exp1,
        "retriever_ablation": exp2,
        "verifier_ablation": exp3,
        "query_decomposition": exp4,
    }
    (s.reports_dir / "ablation_results.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload
