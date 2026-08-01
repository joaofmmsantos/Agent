"""Optional embedding providers that call out to a model.

None of these are required to run the app; they are opt-in upgrades over the
local hashing embedder when semantic (paraphrase) recall matters.
"""

from __future__ import annotations

import math
import os

from .base import Embedder, EmbeddingError


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm > 0 else vector


class SentenceTransformerEmbedder(Embedder):
    """Local neural embeddings. `pip install sentence-transformers`."""

    def __init__(self, model: str = "") -> None:
        model = model or "sentence-transformers/all-MiniLM-L6-v2"
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "provider 'sentence-transformers' needs: "
                "pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model)
        self.name = f"st:{model}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return [list(map(float, v)) for v in vectors]


class OpenAIEmbedder(Embedder):
    """`pip install openai`, set OPENAI_API_KEY."""

    def __init__(self, model: str = "") -> None:
        model = model or "text-embedding-3-small"
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise EmbeddingError("provider 'openai' needs: pip install openai") from exc
        if not os.environ.get("OPENAI_API_KEY"):
            raise EmbeddingError("provider 'openai' needs OPENAI_API_KEY to be set")
        self._client = OpenAI()
        self._model = model
        self.name = f"openai:{model}"
        self.dim = 1536 if "small" in model else 3072

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            response = self._client.embeddings.create(model=self._model, input=batch)
            out.extend(_normalize(list(item.embedding)) for item in response.data)
        return out


class VoyageEmbedder(Embedder):
    """Anthropic's recommended embedding partner. `pip install voyageai`,
    set VOYAGE_API_KEY."""

    def __init__(self, model: str = "") -> None:
        model = model or "voyage-3"
        try:
            import voyageai
        except ImportError as exc:
            raise EmbeddingError("provider 'voyage' needs: pip install voyageai") from exc
        if not os.environ.get("VOYAGE_API_KEY"):
            raise EmbeddingError("provider 'voyage' needs VOYAGE_API_KEY to be set")
        self._client = voyageai.Client()
        self._model = model
        self.name = f"voyage:{model}"
        self.dim = 1024

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 96):
            batch = texts[start : start + 96]
            result = self._client.embed(batch, model=self._model, input_type=input_type)
            out.extend(_normalize(list(v)) for v in result.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]
