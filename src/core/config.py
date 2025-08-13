# File: src/core/config.py
from __future__ import annotations
from pathlib import Path
from typing import Optional

# Pydantic v2 imports
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, computed_field

class Settings(BaseSettings):
    """
    Central configuration using Pydantic v2 settings.
    Reads from environment and .env file. Provides
    backward-compatible aliases without name conflicts.
    """

    # ---- Storage ----
    SQLITE_DB_PATH: str = Field(default="data/db/legal_assistant.db")
    CHROMA_PERSIST_DIR: str = Field(default="data/vector")
    CHROMA_COLLECTION: str = Field(default="legal_chunks")

    # ---- Embeddings ----
    EMBED_LOCAL_MODEL: str = Field(default="intfloat/multilingual-e5-base")
    EMBED_NORMALIZE: bool = Field(default=True)
    USE_E5_PREFIX: bool = Field(default=True)

    # ---- Retrieval / RAG ----
    HYBRID_SEARCH: bool = Field(default=True)
    USE_RERANKER: bool = Field(default=True)
    TOP_K_VEC: int = Field(default=8)         # <-- Field (do NOT shadow this name)
    TOP_K_KEYWORD: int = Field(default=12)    # <-- Field (do NOT shadow this name)
    MAX_CONTEXT_CHARS: int = Field(default=8000)

    # ---- LLM ----
    LLM_PROVIDER: str = Field(default="ollama")  # or "google_gemini"
    OLLAMA_MODEL: str = Field(default="qwen2.5:7b")
    GOOGLE_API_KEY: Optional[str] = None

    # New
    PER_DOC_LIMIT: int = Field(default=1)
    SNIPPET_MAX_CHARS: int = Field(default=160)

    # ---- Derived helpers (Path) ----
    @computed_field
    @property
    def DB_PATH(self) -> Path:
        """Resolved absolute path to SQLite DB file."""
        return Path(self.SQLITE_DB_PATH).resolve()

    @computed_field
    @property
    def VECTOR_DIR(self) -> Path:
        """Resolved absolute path to Chroma persist directory."""
        return Path(self.CHROMA_PERSIST_DIR).resolve()

    # ---- Backward-compatible aliases (names differ from base fields) ----
    @computed_field
    @property
    def RETRIEVE_TOPK_VEC(self) -> int:
        """Alias kept for backward compatibility with older code."""
        return self.TOP_K_VEC

    @computed_field
    @property
    def RETRIEVE_TOPK_KEYWORD(self) -> int:
        """Alias kept for backward compatibility with older code."""
        return self.TOP_K_KEYWORD

    # ---- Settings config ----
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

# Singleton
settings = Settings()
