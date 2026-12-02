"""Search retriever: run every generated query through a TheoremIndex."""

from __future__ import annotations

from checker.interfaces import TheoremIndex
from checker.models import Conjecture, RetrievalResult


class SearchRetriever:
    """Implements interfaces.Retriever."""

    name = "search"

    def __init__(self, index: TheoremIndex, n_results: int = 10) -> None:
        self.index = index
        self.n_results = n_results

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> RetrievalResult:
        result = RetrievalResult()
        for query in queries:
            result.candidates.extend(self.index.search(query, n_results=self.n_results))
        result.notes.append(
            f"Searched {self.index.name} with {len(queries)} queries; "
            f"{len(result.candidates)} results before de-duplication."
        )
        return result
