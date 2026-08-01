"""Dependency-free hashing embedder — the default so the app runs offline.

This is a signed hashing vectorizer over word unigrams, word bigrams, and
character 4-grams, with sublinear term frequency and L2 normalization. It is not
a neural embedder: it captures lexical and sub-word overlap, not paraphrase. In
this system it is deliberately paired with BM25 through reciprocal-rank fusion,
so it contributes fuzzy/morphological recall while BM25 handles exact terms.

Switch `RAG_EMBEDDING_PROVIDER` to `sentence-transformers`, `openai`, or
`voyage` when semantic recall matters more than zero setup.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from .base import Embedder

_WORD = re.compile(r"[0-9a-zA-Z_À-ɏͰ-ϿЀ-ӿ]+")
_CHAR_NGRAM = 4
_MAX_CHARS = 20000


def _hash(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    index = value % dim
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return index, sign


class LocalHashingEmbedder(Embedder):
    name = "local-hashing-v1"

    # Measured on a mixed 150-document corpus: unrelated text tops out around
    # 0.10, genuine matches sit at 0.30 and above. 0.15 splits them without
    # clipping weak-but-real hits.
    min_similarity = 0.15

    def __init__(self, dim: int = 768) -> None:
        self.dim = max(64, dim)

    def _features(self, text: str) -> Counter[str]:
        text = text[:_MAX_CHARS].lower()
        words = _WORD.findall(text)
        features: Counter[str] = Counter()

        for word in words:
            features[f"w:{word}"] += 1
            if len(word) > _CHAR_NGRAM:
                padded = f"^{word}$"
                for i in range(len(padded) - _CHAR_NGRAM + 1):
                    features[f"c:{padded[i : i + _CHAR_NGRAM]}"] += 1

        for a, b in zip(words, words[1:]):
            features[f"b:{a}_{b}"] += 1

        return features

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token, count in self._features(text).items():
            index, sign = _hash(token, self.dim)
            # Sublinear TF keeps a repeated word from dominating the vector.
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector
