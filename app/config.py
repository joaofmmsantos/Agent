"""Runtime configuration, all overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Where everything lives. The SQLite database and the original uploads sit
    # side by side so a deployment can be moved by copying one directory.
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RAG_DATA_DIR", Path.cwd() / "data")
        ).expanduser()
    )

    # Embeddings
    embedding_provider: str = os.environ.get("RAG_EMBEDDING_PROVIDER", "local")
    embedding_model: str = os.environ.get("RAG_EMBEDDING_MODEL", "")
    embedding_dim: int = _env_int("RAG_EMBEDDING_DIM", 768)

    # Chunking, measured in characters (cheap and provider independent).
    chunk_size: int = _env_int("RAG_CHUNK_SIZE", 1400)
    chunk_overlap: int = _env_int("RAG_CHUNK_OVERLAP", 200)

    # Search
    default_top_k: int = _env_int("RAG_TOP_K", 10)
    candidate_pool: int = _env_int("RAG_CANDIDATE_POOL", 60)
    # Cosine floor for vector hits. Unset means "use the provider's own value";
    # set it to 0 to keep every nearest neighbour regardless of similarity.
    min_vector_score: float | None = (
        float(os.environ["RAG_MIN_VECTOR_SCORE"])
        if os.environ.get("RAG_MIN_VECTOR_SCORE")
        else None
    )

    # Uploads
    max_upload_mb: int = _env_int("RAG_MAX_UPLOAD_MB", 64)

    # Answer synthesis with Claude. Optional: without a key the app still does
    # retrieval, it just does not write a prose answer.
    answer_model: str = os.environ.get("RAG_ANSWER_MODEL", "claude-opus-5")
    answer_effort: str = os.environ.get("RAG_ANSWER_EFFORT", "medium")
    answer_max_tokens: int = _env_int("RAG_ANSWER_MAX_TOKENS", 4000)
    answer_enabled: bool = _env_bool("RAG_ANSWER_ENABLED", True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
