"""Search retriever: run every generated query through a TheoremIndex."""

from __future__ import annotations

from checker.interfaces import TheoremIndex
from checker.models import Conjecture, RetrievalResult


class SearchRetriever:
    """Implements interfaces.Retriever. One failing query doesn't stop the others."""

    name = "search"

    def __init__(self, index: TheoremIndex, n_results: int = 10) -> None:
        self.index = index
        self.n_results = n_results

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> RetrievalResult:
        result = RetrievalResult()
        succeeded = 0
        for query in queries:
            try:
                result.candidates.extend(self.index.search(query, n_results=self.n_results))
                succeeded += 1
            except Exception as exc:
                result.errors.append(f"{self.index.name} search failed for {query[:60]!r}: {exc}")
        result.failed = succeeded == 0 and bool(queries)
        result.notes.append(
            f"Searched {self.index.name} with {succeeded} of {len(queries)} queries; "
            f"{len(result.candidates)} results before de-duplication."
        )
        return result
