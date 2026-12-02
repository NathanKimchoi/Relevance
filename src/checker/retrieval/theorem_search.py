"""Client for the Theorem Search API (theoremsearch.com, UW Math AI Lab).

Documented at https://www.theoremsearch.com/docs:
  POST /search  {query, n_results, year_range, ...} -> {"theorems": [...]}
  GET  /paper-search?q=...&limit=...               -> {"papers": [...]}
  GET  /graph/paper/{paper_id}                      -> {"paper", "statements", "dependencies"}

The docs don't state rate limits or terms of use; confirm with the authors before
running at scale.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

from checker.models import Candidate, Conjecture, Paper
from checker.retrieval.base import HttpClient


def _paper_from_api(data: dict[str, Any] | None) -> Paper | None:
    if not data:
        return None
    return Paper(
        title=data.get("title") or "",
        id=data.get("paper_id") or data.get("id") or data.get("external_id"),
        year=data.get("year"),
        link=data.get("link"),
        source=data.get("source"),
        primary_category=data.get("primary_category"),
        citations=data.get("citations"),
        journal_published=data.get("journal_published"),
    )


def candidate_from_api(item: dict[str, Any], retrieved_by: str) -> Candidate:
    body = item.get("body") or item.get("text") or item.get("content") or ""
    fallback_id = "sha1:" + hashlib.sha1(body.encode()).hexdigest()[:16]
    theorem_id = str(
        item.get("theorem_id") or item.get("statement_id") or item.get("id") or fallback_id
    )
    return Candidate(
        theorem_id=theorem_id,
        body=body,
        name=item.get("name"),
        slogan=item.get("slogan"),
        theorem_type=item.get("theorem_type") or item.get("type"),
        link=item.get("link"),
        paper=_paper_from_api(item.get("paper")),
        score=float(item.get("score") or item.get("similarity") or 0.0),
        retrieved_by=[retrieved_by],
    )


class TheoremSearchClient:
    def __init__(self, http: HttpClient, base_url: str | None = None) -> None:
        self.http = http
        self.base_url = (
            base_url or os.environ.get("THEOREM_SEARCH_URL", "https://api.theoremsearch.com")
        ).rstrip("/")

    def search(
        self,
        query: str,
        n_results: int = 10,
        year_range: tuple[int, int] | None = None,
    ) -> list[Candidate]:
        body: dict[str, Any] = {"query": query, "n_results": n_results}
        if year_range:
            body["year_range"] = list(year_range)
        data = self.http.post_json(f"{self.base_url}/search", body)
        return [candidate_from_api(t, f"search:{query}") for t in data.get("theorems", [])]

    def find_paper(self, title: str, limit: int = 3) -> list[dict[str, Any]]:
        data = self.http.get_json(f"{self.base_url}/paper-search", {"q": title, "limit": limit})
        return list(data.get("papers", []))

    def paper_statements(self, paper_id: str, retrieved_by: str) -> list[Candidate]:
        data = self.http.get_json(f"{self.base_url}/graph/paper/{paper_id}")
        paper = data.get("paper") or {}
        out = []
        for s in data.get("statements", []):
            item = dict(s)
            item.setdefault("paper", paper)
            out.append(candidate_from_api(item, retrieved_by))
        return out


class TheoremSearchRetriever:
    """Runs every generated query through Theorem Search."""

    name = "theorem_search"

    def __init__(self, client: TheoremSearchClient, n_results: int = 10) -> None:
        self.client = client
        self.n_results = n_results

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> list[Candidate]:
        results: list[Candidate] = []
        for q in queries:
            results.extend(self.client.search(q, n_results=self.n_results))
        return results
