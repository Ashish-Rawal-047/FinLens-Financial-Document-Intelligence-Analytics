"""CLI entrypoint for FinLens Financial Document Intelligence & Analytics."""

import argparse
import json
from pathlib import Path
from typing import List, Optional

from config.logging_config import setup_logging
from config.settings import get_settings
from data.acquire_data import main as acquire_sec_data
from data.evaluation.build_dataset import load_dataset, save_dataset
from evaluation.ablation import run_all_experiments
from evaluation.baselines import build_finlens_system
from evaluation.benchmark import ensure_evaluation_corpus_indexed, run_benchmark
from retrieval.index_manager import IndexManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finlens",
        description="FinLens — Reliability-Oriented Financial Document Intelligence CLI",
    )
    parser.add_argument(
        "--task",
        required=True,
        choices=["acquire", "ingest", "query", "benchmark", "evaluate", "experiments"],
        help="Workflow task to execute.",
    )
    parser.add_argument("--file", type=str, help="Path to PDF/HTML/TXT file for ingestion.")
    parser.add_argument("--company", type=str, help="Optional company name override.")
    parser.add_argument("--filing-type", type=str, help="Optional filing type (e.g. 10-K).")
    parser.add_argument("--fiscal-year", type=str, help="Optional fiscal year (e.g. 2026).")
    parser.add_argument("--question", type=str, help="Financial question for --task query.")
    parser.add_argument(
        "--doc-ids",
        nargs="*",
        help="Optional list of document IDs to isolate retrieval.",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "bm25"],
        default=None,
        help="Retrieval mode override.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence threshold override (0.0 - 1.0).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    settings = get_settings()
    setup_logging(level=settings.log_level)
    args = build_parser().parse_args(argv)

    if args.task == "acquire":
        acquire_sec_data()
        save_dataset()
        return 0

    idx_mgr = IndexManager(settings=settings)

    if args.task == "ingest":
        if not args.file:
            raise SystemExit("--file is required for --task ingest")
        rec = idx_mgr.ingest_file(
            file_path=Path(args.file),
            company_name=args.company,
            filing_type=args.filing_type,
            fiscal_year=args.fiscal_year,
        )
        print(
            json.dumps(
                {
                    "status": "ingested",
                    "document_id": rec.metadata.document_id,
                    "company_name": rec.metadata.company_name,
                    "filing_type": rec.metadata.filing_type,
                    "fiscal_year": rec.metadata.fiscal_year,
                    "chunks": rec.chunk_count,
                    "tables": rec.table_count,
                    "sections": rec.section_count,
                    "latency_ms": round(rec.ingestion_latency_ms, 2),
                },
                indent=2,
            )
        )
        return 0

    if args.task == "query":
        if not args.question:
            raise SystemExit("--question is required for --task query")
        if not idx_mgr.list_documents():
            ensure_evaluation_corpus_indexed(idx_mgr)
        system = build_finlens_system(idx_mgr, settings=settings)
        trace = system.answer(
            question=args.question,
            document_ids=args.doc_ids,
            retrieval_mode=args.mode,
            confidence_threshold=args.threshold,
        )
        dec = trace.decision
        print(
            json.dumps(
                {
                    "status": dec.status,
                    "answer": dec.answer,
                    "reason": dec.reason,
                    "confidence": dec.confidence,
                    "verification_status": dec.verification_status,
                    "sub_queries": dec.sub_queries,
                    "citations": [c.model_dump() for c in dec.citations[:3]],
                    "verification_report": {
                        "total_claims": dec.verification_report.total_claims,
                        "verified_claims": dec.verification_report.verified_claims,
                        "unsupported_claims": dec.verification_report.unsupported_claims,
                        "contradicted_claims": dec.verification_report.contradicted_claims,
                        "overall_score": dec.verification_report.overall_verification_score,
                    },
                    "latency_ms": round(trace.end_to_end_latency_ms, 2),
                },
                indent=2,
            )
        )
        return 0

    if args.task in {"benchmark", "evaluate"}:
        save_dataset()
        examples = load_dataset()
        res = run_benchmark(settings=settings, examples=examples, index_manager=idx_mgr)
        print(json.dumps(res, indent=2))
        return 0

    if args.task == "experiments":
        save_dataset()
        res = run_all_experiments(settings=settings, index_manager=idx_mgr)
        print(json.dumps({"status": "completed", "experiments": list(res.keys())}, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
