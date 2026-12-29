"""
All settings live here, in ONE place.

The modular app's values come from environment variables or the .env file
in the project root. Its modules all do:

    from app.config import get_settings
    settings = get_settings()
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # the project folder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "DocuMind"

    # ---- Model providers ----
    # SecretStr hides the key when printed or logged: it shows '**********'.
    groq_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-20b"
    temperature: float = 0.0
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # ---- Vector store (Chroma, saved on disk) ----
    chroma_path: str = "storage/chroma"  # relative to the project folder
    collection_name: str = "documind"

    # ---- Ingestion ----
    # How documents are cut into chunks: "fixed", "recursive" or "markdown" (by section).
    chunk_strategy: Literal["fixed", "recursive", "markdown"] = "markdown"
    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared by neighbouring chunks

    # ---- Retrieval ----
    top_k: int = 4  # chunks retrieved per question


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere (cached)."""
    return Settings()
