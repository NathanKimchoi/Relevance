"""Embedders turn text into unit-length vectors.

HashingEmbedder is a deterministic stand-in that needs no model and no network: words and
word pairs are hashed into a fixed number of dimensions. It matches shared vocabulary only,
not meaning. Replace it with a real model (the paper's best was Qwen3-Embedding-8B) by
adding a class with the same `dim` and `embed`, then choosing it in IndexBuilder/LocalIndex.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Literal

_STOP = {"a", "an", "the", "of", "is", "are", "be", "and", "or", "to", "in", "for", "with",
         "that", "this", "any", "every", "each", "let", "then", "if", "on", "at", "by", "as"}


def _features(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]


def normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


class HashingEmbedder:
    """Implements interfaces.Embedder. Deterministic across runs and machines."""

    kind_name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in _features(text):
            digest = hashlib.md5(feature.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return normalise(vector)

    def embed(
        self, texts: Sequence[str], kind: Literal["query", "document"] = "document"
    ) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]
