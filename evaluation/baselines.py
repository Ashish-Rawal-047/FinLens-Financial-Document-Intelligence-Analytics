"""Baseline and proposed FinLens pipeline implementations for fair comparison."""

import time
from dataclasses import dataclass
from typing import List, Optional

from config.settings import Settings, get_settings
from generation.generator import AnswerGenerator, GeneratedAnswer
from generation.llm_client import LLMClient
from generation.query_decomposer import QueryDecomposer
from retrieval.hybrid import RetrievalMode, RetrievedPassage
from retrieval.index_manager import IndexManager
from retrieval.reranker import BaseReranker, create_reranker
from verification.abstention import AbstentionGate, FinLensDecision
from verification.claim_verifier import NumericVerifier


@dataclass
class PipelineTrace:
    """Full end-to-end execution trace for API responses, evaluation, and error analysis."""

    decision: FinLensDecision
    passages: List[RetrievedPassage]
    generated: GeneratedAnswer
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    verification_latency_ms: float
    end_to_end_latency_ms: float
    used_decomposition: bool
    reranker_model: str


class FinLensSystem:
    """
    Configurable QA system supporting:
    - Baseline 1: LLM Only (no retrieval, no verifier, no abstention)
    - Baseline 2: Standard RAG (dense retrieval + LLM, no verifier, no abstention)
    - Proposed FinLens (query decomposition + hybrid retrieval + reranking + verifier + abstention)
    - Intermediate ablation variants
    """

    def __init__(
        self,
        index_manager: Optional[IndexManager] = None,
        settings: Optional[Settings] = None,
        llm_client: Optional[LLMClient] = None,
        reranker: Optional[BaseReranker] = None,
        retrieval_mode: RetrievalMode = "hybrid",
        use_reranker: bool = True,
        use_decomposition: bool = True,
        use_verifier: bool = True,
        use_abstention: bool = True,
        llm_only: bool = False,
        confidence_threshold: Optional[float] = None,
        system_name: str = "FinLens",
    ) -> None:
        self.settings = settings or get_settings()
        self.system_name = system_name
        self.index_manager = index_manager
        self.llm_client = llm_client or LLMClient(self.settings)
        self.generator = AnswerGenerator(self.llm_client)
        self.decomposer = QueryDecomposer(self.llm_client)
        self.reranker = (
            reranker
            if reranker is not None
            else (
                create_reranker(
                    backend=self.settings.reranker_backend,
                    model_name=self.settings.reranker_model,
                )
                if use_reranker
                else None
            )
        )
        self.verifier = NumericVerifier(rel_tolerance=self.settings.numeric_tolerance)
        self.gate = AbstentionGate(
            confidence_threshold=(
                confidence_threshold
                if confidence_threshold is not None
                else self.settings.confidence_threshold
            )
        )
        self.retrieval_mode = retrieval_mode
        self.use_reranker = use_reranker
        self.use_decomposition = use_decomposition
        self.use_verifier = use_verifier
        self.use_abstention = use_abstention
        self.llm_only = llm_only

    def answer(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
        retrieval_mode: Optional[RetrievalMode] = None,
        confidence_threshold: Optional[float] = None,
    ) -> PipelineTrace:
        t_start = time.perf_counter()
        k = top_k or self.settings.retrieval_top_k
        n = top_n or self.settings.rerank_top_n
        mode = retrieval_mode or self.retrieval_mode

        passages: List[RetrievedPassage] = []
        sub_queries: List[str] = [question]
        used_decomp = False
        ret_ms = 0.0
        rer_ms = 0.0
        rer_model = "none"

        if not self.llm_only:
            if self.index_manager is None:
                raise RuntimeError("IndexManager is required for retrieval-based systems.")

            if self.use_decomposition:
                plan, passages, ret_ms = self.decomposer.retrieve_with_decomposition(
                    query=question,
                    index_manager=self.index_manager,
                    top_k=k,
                    mode=mode,
                    document_ids=document_ids,
                )
                sub_queries = plan.sub_questions or [question]
                used_decomp = plan.is_complex
            else:
                res = self.index_manager.retrieve(
                    query=question,
                    top_k=k,
                    mode=mode,
                    document_ids=document_ids,
                )
                passages = res.passages
                ret_ms = res.latency_ms

            if self.use_reranker and self.reranker is not None and passages:
                rer_res = self.reranker.rerank(question, passages, top_n=n)
                passages = rer_res.passages
                rer_ms = rer_res.latency_ms
                rer_model = rer_res.model_name
            else:
                passages = passages[:n]

        # Generation
        generated = self.generator.generate(
            question=question,
            passages=passages,
            llm_only=self.llm_only,
        )
        gen_ms = generated.latency_ms

        # Verification (always computed for metrics/error analysis even when gate disabled)
        verification = self.verifier.verify(
            answer_text=generated.answer,
            passages=passages,
            generated_answer=generated,
        )
        ver_ms = verification.latency_ms

        if self.use_abstention and self.use_verifier:
            decision = self.gate.decide(
                question=question,
                generated=generated,
                passages=passages,
                verification=verification,
                sub_queries=sub_queries,
                threshold_override=confidence_threshold,
            )
        else:
            # Baselines without abstention always emit the generated answer
            breakdown = self.gate.scorer.score(
                question=question,
                passages=passages,
                verification=verification,
                generated_answer=generated,
            )
            from verification.abstention import build_citations

            decision = FinLensDecision(
                status="answered",
                answer=generated.answer,
                reason=None,
                confidence=breakdown.final_confidence,
                confidence_breakdown=breakdown,
                verification_status=(
                    verification.overall_status.lower()
                    if self.use_verifier
                    else "unverified"
                ),
                verification_report=verification,
                citations=build_citations(passages, cited_ids=generated.evidence_ids),
                sub_queries=sub_queries,
            )

        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        return PipelineTrace(
            decision=decision,
            passages=passages,
            generated=generated,
            retrieval_latency_ms=ret_ms,
            rerank_latency_ms=rer_ms,
            generation_latency_ms=gen_ms,
            verification_latency_ms=ver_ms,
            end_to_end_latency_ms=e2e_ms,
            used_decomposition=used_decomp,
            reranker_model=rer_model,
        )


def build_baseline_llm_only(settings: Optional[Settings] = None) -> FinLensSystem:
    return FinLensSystem(
        index_manager=None,
        settings=settings,
        use_reranker=False,
        use_decomposition=False,
        use_verifier=False,
        use_abstention=False,
        llm_only=True,
        system_name="Baseline 1: LLM Only",
    )


def build_baseline_standard_rag(
    index_manager: IndexManager, settings: Optional[Settings] = None
) -> FinLensSystem:
    return FinLensSystem(
        index_manager=index_manager,
        settings=settings,
        retrieval_mode="dense",
        use_reranker=False,
        use_decomposition=False,
        use_verifier=False,
        use_abstention=False,
        llm_only=False,
        system_name="Baseline 2: Standard RAG",
    )


def build_finlens_system(
    index_manager: IndexManager,
    settings: Optional[Settings] = None,
    reranker: Optional[BaseReranker] = None,
) -> FinLensSystem:
    s = settings or get_settings()
    return FinLensSystem(
        index_manager=index_manager,
        settings=s,
        reranker=reranker,
        retrieval_mode=s.retrieval_mode,
        use_reranker=True,
        use_decomposition=s.enable_query_decomposition,
        use_verifier=True,
        use_abstention=True,
        llm_only=False,
        system_name="Proposed: FinLens",
    )

