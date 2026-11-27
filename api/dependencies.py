"""Service container, caching, and runtime telemetry dependencies for FastAPI."""

from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from config.settings import Settings, get_settings
from evaluation.baselines import FinLensSystem
from generation.llm_client import LLMClient
from retrieval.index_manager import IndexManager
from retrieval.reranker import BaseReranker, create_reranker
from verification.claim_verifier import NumericVerifier


class FinLensService:
    """Thread-safe container managing FinLens indexes, pipeline, cache, and metrics."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.index_manager = IndexManager(settings=self.settings)
        self.reranker: BaseReranker = create_reranker(
            backend=self.settings.reranker_backend,
            model_name=self.settings.reranker_model,
        )
        self.llm_client = LLMClient(settings=self.settings)
        self.verifier = NumericVerifier(rel_tolerance=self.settings.numeric_tolerance)
        self.pipeline = FinLensSystem(
            index_manager=self.index_manager,
            settings=self.settings,
            llm_client=self.llm_client,
            reranker=self.reranker,
        )
        self._lock = Lock()
        self._cache: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()

        # Runtime telemetry
        self.total_queries = 0
        self.answered_queries = 0
        self.abstained_queries = 0
        self.cache_hits = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.has_known_cost = False
        self.latencies_ms: List[float] = []

    def cache_key(
        self,
        question: str,
        document_ids: Optional[List[str]],
        mode: str,
        top_k: int,
        top_n: int,
        threshold: Optional[float],
        use_decomposition: bool,
    ) -> Tuple[Any, ...]:
        """Document-isolated cache key preventing cross-document cache leakage."""
        doc_key = tuple(sorted(document_ids)) if document_ids else ("__ALL__",)
        return (
            question.strip(),
            doc_key,
            mode,
            top_k,
            top_n,
            threshold,
            use_decomposition,
        )

    def get_cached(self, key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        if not self.settings.cache_enabled:
            return None
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                self.total_queries += 1
            return val

    def put_cached(self, key: Tuple[Any, ...], value: Dict[str, Any]) -> None:
        if not self.settings.cache_enabled:
            return
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.settings.cache_max_entries:
                self._cache.popitem(last=False)

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def record_query_metrics(
        self,
        status: str,
        latency_ms: float,
        tokens: int,
        cost: Optional[float],
    ) -> None:
        with self._lock:
            self.total_queries += 1
            if status == "answered":
                self.answered_queries += 1
            else:
                self.abstained_queries += 1
            self.total_tokens += tokens
            if cost is not None:
                self.total_cost_usd += cost
                self.has_known_cost = True
            self.latencies_ms.append(latency_ms)


_service: Optional[FinLensService] = None


def get_service() -> FinLensService:
    global _service
    if _service is None:
        _service = FinLensService()
    return _service


def reset_service(settings: Optional[Settings] = None) -> FinLensService:
    global _service
    _service = FinLensService(settings=settings)
    return _service

