"""Vector store with the same two-step search the Theorem Search paper uses:

1. Shortlist by Hamming distance between 1-bit-per-dimension codes (cheap).
2. Re-rank the shortlist by exact cosine similarity on the full vectors.

In memory and pure Python: fine for tens of thousands of statements. For millions, add a
pgvector-backed class with the same `add`/`search` methods (HNSW index on the bit codes,
as in the paper) and choose it when building the LocalIndex.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def to_bits(vector: Sequence[float]) -> int:
    """Binary quantisation: bit i is set when component i is positive."""
    bits = 0
    for i, x in enumerate(vector):
        if x > 0:
            bits |= 1 << i
    return bits


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Vectors are unit length, so the dot product is the cosine similarity."""
    return sum(x * y for x, y in zip(a, b, strict=True))


class InMemoryVectorStore:
    """Implements interfaces.VectorStore."""

    def __init__(self, shortlist_factor: int = 8, min_shortlist: int = 50) -> None:
        self.ids: list[str] = []
        self.vectors: list[list[float]] = []
        self.bits: list[int] = []
        self.shortlist_factor = shortlist_factor
        self.min_shortlist = min_shortlist

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        for id_, vector in zip(ids, vectors, strict=True):
            self.ids.append(id_)
            self.vectors.append(list(vector))
            self.bits.append(to_bits(vector))

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        if not self.ids or k <= 0:
            return []
        query_bits = to_bits(vector)
        size = max(k * self.shortlist_factor, self.min_shortlist)
        def hamming(i: int) -> int:
            return (query_bits ^ self.bits[i]).bit_count()

        shortlist = sorted(range(len(self.ids)), key=hamming)[:size]
        scored = [(self.ids[i], cosine(vector, self.vectors[i])) for i in shortlist]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def to_dict(self) -> dict[str, Any]:
        return {"ids": self.ids, "vectors": [[round(x, 6) for x in v] for v in self.vectors]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InMemoryVectorStore:
        store = cls()
        store.add(data["ids"], data["vectors"])
        return store
