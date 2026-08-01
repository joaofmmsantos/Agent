"""Embedding provider registry."""

from __future__ import annotations

import threading

from ..config import settings
from .base import Embedder, EmbeddingError
from .local import LocalHashingEmbedder

_lock = threading.Lock()
_cached: Embedder | None = None

PROVIDERS = ("local", "sentence-transformers", "openai", "voyage")


def _build(provider: str, model: str, dim: int) -> Embedder:
    provider = provider.strip().lower()
    if provider in {"local", "hashing", ""}:
        return LocalHashingEmbedder(dim=dim)

    # Imported lazily so a missing optional dependency never breaks startup.
    from . import remote

    if provider in {"sentence-transformers", "st", "sbert"}:
        return remote.SentenceTransformerEmbedder(model)
    if provider == "openai":
        return remote.OpenAIEmbedder(model)
    if provider == "voyage":
        return remote.VoyageEmbedder(model)

    raise EmbeddingError(
        f"unknown embedding provider '{provider}' (known: {', '.join(PROVIDERS)})"
    )


def get_embedder() -> Embedder:
    global _cached
    if _cached is None:
        with _lock:
            if _cached is None:
                _cached = _build(
                    settings.embedding_provider,
                    settings.embedding_model,
                    settings.embedding_dim,
                )
    return _cached


def reset_embedder() -> None:
    """Used by tests and by a provider switch at runtime."""
    global _cached
    with _lock:
        _cached = None


__all__ = [
    "Embedder",
    "EmbeddingError",
    "LocalHashingEmbedder",
    "PROVIDERS",
    "get_embedder",
    "reset_embedder",
]
