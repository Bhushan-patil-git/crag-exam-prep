"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Annotated, List

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for the CRAG Exam Preparation backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    cors_origins: Annotated[List[str], NoDecode] = ["http://localhost:3000"]
    enabled_subjects: Annotated[List[str], NoDecode] = ["DBMS"]

    # Google Gemini API
    gemini_api_key: str = ""
    router_model: str = "gemini-3.5-flash-lite"
    generator_model: str = "gemini-3.8-flash"

    # Qdrant Cloud
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "exam_rag_corpus"
    qdrant_custom_collection_name: str = "custom_workspaces"

    # CPU-friendly Embeddings & Reranker (512 MB RAM safe)
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    reranker_model: str = "ms-marco-TinyBERT-L-2-v2"

    # Retrieval & CRAG Tuning
    hybrid_prefetch_limit: int = 20
    rerank_top_k: int = 5
    custom_session_ttl_hours: int = 24

    # Guardrails & Upload Caps
    daily_rate_limit: int = 15
    max_upload_size_mb: int = 10
    max_upload_pages: int = 120

    @field_validator("cors_origins", "enabled_subjects", mode="before")
    @classmethod
    def split_comma_separated(cls, value: object) -> List[str]:
        """Parse comma-separated env strings into trimmed lists."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, list):
            return value
        return []


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
