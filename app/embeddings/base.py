"""Embedding provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Embedder(ABC):
    """A provider turns text into a list of L2-normalized float vectors.

    Normalizing at the provider means the search layer can treat a dot product
    as cosine similarity and skip per-query normalization.
    """

    name: str = "base"
    dim: int = 0

    # Cosine similarity below which a vector hit is treated as noise rather than
    # a weak match. Vector search always returns *something* — without a floor,
    # a typo or a nonsense query comes back with the least-unrelated passages in
    # the library instead of an honest "no matches". The right value depends on
    # how a given model spaces unrelated text, so each provider sets its own;
    # 0.0 (keep everything) is the safe default for models we have not measured.
    min_similarity: float = 0.0

    @property
    def signature(self) -> str:
        """Identifies the vector space. Changing it invalidates stored vectors."""
        return f"{self.name}:{self.dim}"

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class EmbeddingError(RuntimeError):
    pass
