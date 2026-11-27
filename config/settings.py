"""Centralized configuration for FinLens."""

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="FINLENS_",
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Project paths
    base_dir: Path = Field(default=BASE_DIR)
    data_dir: Path = Field(default=BASE_DIR / "data")
    raw_dir: Path = Field(default=BASE_DIR / "data" / "raw")
    processed_dir: Path = Field(default=BASE_DIR / "data" / "processed")
    evaluation_dir: Path = Field(default=BASE_DIR / "data" / "evaluation")
    reports_dir: Path = Field(default=BASE_DIR / "reports")
    artifacts_dir: Path = Field(default=BASE_DIR / "artifacts")
    experiments_dir: Path = Field(default=BASE_DIR / "experiments")

    # LLM settings
    llm_provider: Literal["openai", "openrouter", "ollama", "local_fallback"] = "local_fallback"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout: float = 60.0
    llm_max_retries: int = 3

    # Embedding & Reranker settings
    embedding_backend: Literal["auto", "sentence_transformer", "tfidf"] = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    reranker_backend: Literal["auto", "cross_encoder", "lexical"] = "auto"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Vector DB settings
    vector_backend: Literal["faiss", "qdrant"] = "faiss"
    qdrant_url: Optional[str] = None

    # Chunking settings
    chunk_strategy: Literal[
        "table_aware", "metadata_aware", "section_aware", "recursive", "fixed"
    ] = "metadata_aware"
    chunk_size: int = 600
    chunk_overlap: int = 80
    max_table_size: int = 2500
    include_metadata_in_chunk: bool = True

    # Retrieval settings
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    retrieval_top_k: int = 15
    rerank_top_n: int = 5
    rrf_k: int = 60

    # Query decomposition, Verification & Abstention
    enable_query_decomposition: bool = True
    confidence_threshold: float = 0.62
    numeric_tolerance: float = 0.015

    # API, Caching & Logging
    max_upload_size_mb: int = 25
    cache_enabled: bool = True
    cache_max_entries: int = 256
    max_indexed_documents: int = 100
    log_level: str = "INFO"

    def ensure_directories(self) -> None:
        """Create required project directories if they do not exist."""
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.evaluation_dir,
            self.reports_dir,
            self.reports_dir / "figures",
            self.artifacts_dir,
            self.experiments_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings


def reset_settings() -> Settings:
    """Reload settings (primarily for tests)."""
    global _settings
    _settings = Settings()
    _settings.ensure_directories()
    return _settings

