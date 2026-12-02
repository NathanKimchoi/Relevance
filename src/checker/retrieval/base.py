"""The interface every retrieval source implements.

Keeping sources behind this interface means the Theorem Search API can later be
replaced by our own index without touching the pipeline.
"""

from __future__ import annotations

from typing import Protocol

from checker.models import Candidate, Conjecture


class Retriever(Protocol):
    name: str

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> list[Candidate]:
        """Return candidate theorems for a conjecture.

        `queries` are search strings already generated from the conjecture. Sources that
        don't use text queries (like the citation tracker) may ignore them.
        """
        ...


class HttpClient(Protocol):
    """The small slice of an HTTP client that sources need. Lets tests inject fakes."""

    def get_json(self, url: str, params: dict | None = None) -> dict: ...

    def post_json(self, url: str, body: dict) -> dict: ...
