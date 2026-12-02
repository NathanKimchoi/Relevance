"""Client for the Theorem Search API (theoremsearch.com, UW Math AI Lab).

Endpoints used (see https://www.theoremsearch.com/docs):
  GET  /graph/embedding?query=...&n_results=...&formality=informal -> {"results": [...]}
  POST /search  {query, n_results, year_range, ...}                -> {"theorems": [...]}
  GET  /paper-search?q=...&limit=...                               -> {"papers": [...]}
  GET  /graph/paper/{paper_id}                    -> {"paper", "statements", "dependencies"}

The two search endpoints use different field layouts, checked against the live API on
2026-12-01 (recorded samples in tests/fixtures/):
  - /search nests paper metadata under "paper" and uses theorem_id, theorem_type, link.
  - /graph/* is flat: statement_id, kind, url, title, year, citation_count, external_id.
`candidate_from_api` accepts both.

The docs don't state rate limits or terms of use; confirm with the authors before
running at scale.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from checker.models import Candidate, Conjecture, Paper
from checker.retrieval.base import HttpClient


def _year_from(data: dict[str, Any]) -> int | None:
    if isinstance(data.get("year"), int):
        return data["year"]
    for key in ("published_at", "updated_at", "last_updated"):
        m = re.match(r"(\d{4})", str(data.get(key) or ""))
        if m:
            return int(m.group(1))
    return None


def paper_from_api(data: dict[str, Any] | None) -> Paper | None:
    """Paper metadata from either the nested (/search) or flat (/graph) layout."""
    if not data or not (data.get("title") or data.get("paper_id")):
        return None
    categories = data.get("categories") or []
    return Paper(
        title=re.sub(r"\s+", " ", data.get("title") or "").strip(),
        id=data.get("paper_id") or data.get("external_id"),
        year=_year_from(data),
        link=data.get("link") or data.get("url"),
        source=data.get("source"),
        primary_category=data.get("primary_category") or (categories[0] if categories else None),
        citations=data.get("citations", data.get("citation_count")),
        journal_published=data.get("journal_published"),
    )


def candidate_from_api(
    item: dict[str, Any], retrieved_by: str, paper: dict[str, Any] | None = None
) -> Candidate:
    """Build a Candidate from a theorem record in either API layout.

    `paper` supplies paper metadata when the record doesn't carry it (statements listed
    by /graph/paper/{id}).
    """
    body = item.get("body") or item.get("text") or item.get("content") or ""
    fallback_id = "sha1:" + hashlib.sha1(body.encode()).hexdigest()[:16]
    theorem_id = str(
        item.get("theorem_id") or item.get("statement_id") or item.get("id") or fallback_id
    )
    paper_data = item.get("paper") or (item if item.get("title") else None) or paper
    p = paper_from_api(paper_data)
    return Candidate(
        theorem_id=theorem_id,
        body=body,
        name=item.get("name"),
        slogan=item.get("slogan"),
        theorem_type=item.get("theorem_type") or item.get("kind") or item.get("type"),
        link=item.get("link") or item.get("url") or (p.link if p else None),
        paper=p,
        score=float(item.get("score") or item.get("similarity") or 0.0),
        retrieved_by=[retrieved_by],
    )


class TheoremSearchClient:
    """mode="graph" uses GET /graph/embedding (verified live); "search" uses POST /search."""

    def __init__(
        self, http: HttpClient, base_url: str | None = None, mode: str | None = None
    ) -> None:
        self.http = http
        self.base_url = (
            base_url or os.environ.get("THEOREM_SEARCH_URL", "https://api.theoremsearch.com")
        ).rstrip("/")
        self.mode = (mode or os.environ.get("THEOREM_SEARCH_MODE", "graph")).lower()
        if self.mode not in ("graph", "search"):
            raise ValueError(f"THEOREM_SEARCH_MODE must be 'graph' or 'search', not {self.mode}")

    def search(
        self,
        query: str,
        n_results: int = 10,
        year_range: tuple[int, int] | None = None,
    ) -> list[Candidate]:
        tag = f"search:{query}"
        if self.mode == "graph":
            params: dict[str, Any] = {
                "query": query,
                "n_results": n_results,
                "formality": "informal",
            }
            if year_range:
                params["year_min"], params["year_max"] = year_range
            data = self.http.get_json(f"{self.base_url}/graph/embedding", params)
            return [candidate_from_api(r, tag) for r in data.get("results", [])]
        body: dict[str, Any] = {"query": query, "n_results": n_results}
        if year_range:
            body["year_range"] = list(year_range)
        data = self.http.post_json(f"{self.base_url}/search", body)
        return [candidate_from_api(t, tag) for t in data.get("theorems", [])]

    def find_paper(self, title: str, limit: int = 3) -> list[dict[str, Any]]:
        data = self.http.get_json(f"{self.base_url}/paper-search", {"q": title, "limit": limit})
        return list(data.get("papers", []))

    def paper_statements(self, paper_id: str, retrieved_by: str) -> list[Candidate]:
        data = self.http.get_json(f"{self.base_url}/graph/paper/{paper_id}")
        paper = data.get("paper") or {}
        statements = data.get("statements") or []
        return [
            candidate_from_api(s, retrieved_by, paper=paper)
            for s in statements
            if (s.get("formality") or "informal") == "informal"
        ]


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
