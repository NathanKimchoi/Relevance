"""Every swappable part of the system, in one file.

Read this file first. Each Protocol below is a contract: any class with these methods
can be plugged in, and nothing else in the code needs to change. `wiring.py` is the only
place that decides which implementation is used.

    Query side (runs for each conjecture)           Index side (builds our own index later)
    -------------------------------------           ---------------------------------------
    QueryGenerator  conjecture -> search queries    PaperSource      -> LaTeX papers
    TheoremIndex    query -> candidate theorems     TheoremExtractor paper -> statements
    CitationSource  paper -> papers citing it       SloganWriter     statement -> plain English
    Retriever       conjecture -> candidates        Embedder         text -> vector
    CandidateExpander  candidates -> more candidates VectorStore      vectors -> nearest ids
    Judge           (conjecture, theorem) -> label

Today, TheoremIndex is the Theorem Search API (sources/theorem_search.py). The index side
already has first working versions (index/), and `index.local_index.LocalIndex` is a
TheoremIndex too, so moving off the API is a change in wiring.py, not in the pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal, Protocol, runtime_checkable

from checker.index.models import SourcePaper, Statement
from checker.models import (
    Candidate,
    Conjecture,
    PaperRef,
    RetrievalResult,
    Verdict,
    Work,
)

# ------------------------------------------------------------------ plumbing


class HttpClient(Protocol):
    """JSON over HTTP. The live one caches and retries; tests pass a fake."""

    def get_json(self, url: str, params: dict | None = None) -> dict: ...

    def post_json(self, url: str, body: dict) -> dict: ...


class LLMClient(Protocol):
    """One text completion. Providers (Anthropic, OpenAI, a fake) are interchangeable."""

    model: str

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str: ...


class JsonLLMClient(LLMClient, Protocol):
    """Optional: a client that can force its answer to be one valid JSON object (Ollama's
    JSON mode). The judge uses it when available; other clients just use complete()."""

    def complete_json(self, system: str, prompt: str, max_tokens: int = 1024) -> str: ...


# ------------------------------------------------------------------ query side


class QueryGenerator(Protocol):
    def generate(self, conjecture: Conjecture) -> list[str]:
        """Search queries for the conjecture. The statement itself should come first."""
        ...


@runtime_checkable
class TheoremIndex(Protocol):
    """Anything that can search theorem statements and list a paper's statements.

    Implementations: sources.theorem_search.TheoremSearchIndex (the API),
    index.local_index.LocalIndex (our own index).
    """

    name: str

    def search(self, query: str, n_results: int = 10) -> list[Candidate]: ...

    def find_papers(self, title: str, limit: int = 3) -> list[PaperRef]: ...

    def statements_of(self, paper_id: str, retrieved_by: str) -> list[Candidate]: ...


class CitationSource(Protocol):
    """Finds a paper and the papers that cite it. Implementation: sources.openalex."""

    def find_work(self, source: str) -> Work | None:
        """`source` is a DOI, an arXiv ID or a title. None if not found."""
        ...

    def citing_works(
        self, work: Work, limit: int, order: Literal["most_cited", "newest"]
    ) -> tuple[list[Work], int]:
        """Up to `limit` citing works in the given order, and the total number."""
        ...


class Retriever(Protocol):
    """One way of finding candidates. The pipeline runs every retriever and merges."""

    name: str

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> RetrievalResult: ...


class StatementGraph(Protocol):
    """Theorem dependency links: what a statement uses, and what uses it.

    Implementation: sources.theorem_search.TheoremSearchIndex (GET /graph/statement/{id}).
    """

    def neighbours(self, statement_id: str, retrieved_by: str) -> list[Candidate]: ...


class CandidateExpander(Protocol):
    """Adds candidates related to ones already found (e.g. via the dependency graph).

    Runs after the retrievers, before the gate. Optional; see retrieval/dependencies.py.
    """

    name: str

    def expand(self, conjecture: Conjecture, found: list[Candidate]) -> RetrievalResult: ...


class Judge(Protocol):
    """Decides how one candidate theorem relates to the conjecture.

    Must raise checker.judge.judge.JudgeError for unusable output, so the pipeline can
    count and skip it.
    """

    def judge(self, conjecture: Conjecture, candidate: Candidate) -> Verdict: ...


# ------------------------------------------------------------------ index side


class PaperSource(Protocol):
    def papers(self) -> Iterable[SourcePaper]: ...


class TheoremExtractor(Protocol):
    def extract(self, paper: SourcePaper) -> list[Statement]: ...


class SloganWriter(Protocol):
    def write(self, statement: Statement, context: str) -> str:
        """A short plain-English summary of the statement, for embedding."""
        ...


class Embedder(Protocol):
    dim: int

    def embed(
        self, texts: Sequence[str], kind: Literal["query", "document"]
    ) -> list[list[float]]:
        """Unit-length vectors. `kind` lets models embed queries and documents differently."""
        ...


class VectorStore(Protocol):
    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None: ...

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """The k nearest ids with cosine similarity, best first."""
        ...
