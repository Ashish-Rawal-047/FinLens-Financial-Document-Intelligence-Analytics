"""Tests for dense, BM25, hybrid RRF, reranking, and document isolation."""

from retrieval.bm25 import tokenize_financial_text
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.index_manager import IndexManager
from retrieval.reranker import FinancialEvidenceReranker


def test_financial_tokenization_preserves_key_identifiers():
    tokens = tokenize_financial_text("Form 10-K FY2024 net sales $391,035 million +6.4%")
    assert "10-k" in tokens
    assert "fy2024" in tokens
    assert "391035" in tokens
    assert "6.4%" in tokens


def test_dense_bm25_and_hybrid_retrieval(indexed_manager: IndexManager):
    for mode in ("dense", "bm25", "hybrid"):
        res = indexed_manager.retrieve("What was Acme net sales in 2024?", top_k=5, mode=mode)
        assert len(res.passages) > 0
        assert res.mode == mode
        assert res.latency_ms >= 0.0
        assert any("391,035" in p.chunk.text for p in res.passages)


def test_reciprocal_rank_fusion_combines_ranks(indexed_manager: IndexManager):
    dense_hits = indexed_manager.dense_retriever.retrieve("operating income 2024", top_k=5)
    bm25_hits = indexed_manager.bm25_retriever.retrieve("operating income 2024", top_k=5)
    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, rrf_k=60, top_k=5)

    assert len(fused) > 0
    assert fused[0].rank == 1
    assert fused[0].rrf_score is not None
    assert all(fused[i].score >= fused[i + 1].score for i in range(len(fused) - 1))


def test_document_isolation_enforced(indexed_manager: IndexManager):
    docs = indexed_manager.list_documents()
    acme_id = next(d.metadata.document_id for d in docs if "Acme" in d.metadata.company_name)
    beta_id = next(d.metadata.document_id for d in docs if "Beta" in d.metadata.company_name)

    res_acme = indexed_manager.retrieve("total revenue net sales", top_k=10, document_ids=[acme_id])
    assert len(res_acme.passages) > 0
    assert all(p.chunk.document_id == acme_id for p in res_acme.passages)

    res_beta = indexed_manager.retrieve("total revenue net sales", top_k=10, document_ids=[beta_id])
    assert len(res_beta.passages) > 0
    assert all(p.chunk.document_id == beta_id for p in res_beta.passages)


def test_reranker_reorders_and_scores(indexed_manager: IndexManager, lexical_reranker: FinancialEvidenceReranker):
    res = indexed_manager.retrieve("Greater China net sales 2024", top_k=6, mode="hybrid")
    reranked = lexical_reranker.rerank("Greater China net sales 2024", res.passages, top_n=3)

    assert len(reranked.passages) <= 3
    assert reranked.passages[0].rerank_score is not None
    assert "66,952" in reranked.passages[0].chunk.text
