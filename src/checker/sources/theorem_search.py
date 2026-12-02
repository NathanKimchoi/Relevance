"""Theorem Search API (theoremsearch.com, UW Math AI Lab) as a TheoremIndex.

Endpoints (see https://www.theoremsearch.com/docs):
  GET  /graph/embedding?query&n_results&formality -> {"results": [...]}   mode "graph"
  POST /search {query, n_results, ...}            -> {"theorems": [...]}  mode "search"
  GET  /paper-search?q&limit                      -> {"papers": [...]}
  GET  /graph/paper/{paper_id}                    -> {"paper", "statements", "dependencies"}

The endpoints use two field layouts (checked live on 2026-12-01, samples in tests/fixtures):
  - /search nests paper metadata under "paper": theorem_id, theorem_type, link.
  - /graph/* is flat: statement_id, kind, url, title, year, citation_count, external_id.
`candidate_from_record` accepts both.

The docs state no rate limits or terms of use; confirm with the authors before scaling up.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from checker.interfaces import HttpClient
from checker.models import Candidate, Paper, PaperRef
from checker.text import arxiv_id_from_link, collapse_whitespace, strip_arxiv_version

DEFAULT_URL = "https://api.theoremsearch.com"


# ------------------------------------------------------------------ parsing


def _year(record: dict[str, Any]) -> int | None:
    if isinstance(record.get("year"), int):
        return record["year"]
    for key in ("published_at", "updated_at", "last_updated"):  # /graph/paper has no year
        m = re.match(r"(\d{4})", str(record.get(key) or ""))
        if m:
            return int(m.group(1))
    return None


def paper_from_record(record: dict[str, Any] | None) -> Paper | None:
    """Paper metadata from either layout. None if there's nothing usable."""
    if not record or not (record.get("title") or record.get("paper_id")):
        return None
    categories = record.get("categories") or []
    return Paper(
        title=collapse_whitespace(record.get("title") or ""),
        id=record.get("paper_id") or record.get("external_id"),
        year=_year(record),
        link=record.get("link") or record.get("url"),
        source=record.get("source"),
        primary_category=record.get("primary_category") or (categories[0] if categories else None),
        citations=record.get("citations", record.get("citation_count")),
        journal_published=record.get("journal_published"),
        arxiv_id=_arxiv_id(record),
    )


def _arxiv_id(record: dict[str, Any]) -> str | None:
    """arXiv ID from external_id (when the source is arXiv) or an arxiv.org link."""
    if str(record.get("source") or "").lower() == "arxiv" and record.get("external_id"):
        return strip_arxiv_version(str(record["external_id"]))
    return arxiv_id_from_link(record.get("url") or record.get("link"))


def candidate_from_record(
    record: dict[str, Any], retrieved_by: str, paper: dict[str, Any] | None = None
) -> Candidate | None:
    """A Candidate from a theorem record in either layout; None if it has no text.

    `paper` supplies paper metadata for records that don't carry it (statements listed by
    /graph/paper/{id}).
    """
    body = (record.get("body") or record.get("text") or record.get("content") or "").strip()
    if not body:
        return None
    theorem_id = str(
        record.get("theorem_id")
        or record.get("statement_id")
        or record.get("id")
        or "sha1:" + hashlib.sha1(body.encode()).hexdigest()[:16]
    )
    paper_record = record.get("paper") or (record if record.get("title") else None) or paper
    p = paper_from_record(paper_record)
    return Candidate(
        theorem_id=theorem_id,
        body=body,
        name=record.get("name"),
        slogan=record.get("slogan"),
        theorem_type=record.get("theorem_type") or record.get("kind") or record.get("type"),
        link=record.get("link") or record.get("url") or (p.link if p else None),
        paper=p,
        score=float(record.get("score") or record.get("similarity") or 0.0),
        retrieved_by=[retrieved_by],
    )


def _candidates(records: list[dict[str, Any]], tag: str, paper: dict | None = None):
    out = [candidate_from_record(r, tag, paper) for r in records]
    return [c for c in out if c is not None]


# ------------------------------------------------------------------ the index


class TheoremSearchIndex:
    """Implements interfaces.TheoremIndex and interfaces.StatementGraph (Theorem Search API).

    mode="graph" uses GET /graph/embedding (verified live); "search" uses POST /search.
    """

    name = "theorem_search"

    def __init__(self, http: HttpClient, base_url: str | None = None, mode: str = "graph"):
        if mode not in ("graph", "search"):
            raise ValueError(f"mode must be 'graph' or 'search', not {mode!r}")
        self.http = http
        self.base_url = (base_url or os.environ.get("THEOREM_SEARCH_URL") or DEFAULT_URL).rstrip(
            "/"
        )
        self.mode = mode

    def search(self, query: str, n_results: int = 10) -> list[Candidate]:
        tag = f"search:{query}"
        if self.mode == "graph":
            params = {"query": query, "n_results": n_results, "formality": "informal"}
            data = self.http.get_json(f"{self.base_url}/graph/embedding", params)
            return _candidates(data.get("results") or [], tag)
        data = self.http.post_json(
            f"{self.base_url}/search", {"query": query, "n_results": n_results}
        )
        return _candidates(data.get("theorems") or [], tag)

    def find_papers(self, title: str, limit: int = 3) -> list[PaperRef]:
        data = self.http.get_json(f"{self.base_url}/paper-search", {"q": title, "limit": limit})
        return [
            PaperRef(
                id=str(p["paper_id"]),
                title=collapse_whitespace(p.get("title") or ""),
                arxiv_id=strip_arxiv_version(p.get("external_id")),
            )
            for p in data.get("papers") or []
            if p.get("paper_id")
        ]

    def statements_of(self, paper_id: str, retrieved_by: str) -> list[Candidate]:
        data = self.http.get_json(f"{self.base_url}/graph/paper/{paper_id}")
        informal = [
            s for s in data.get("statements") or []
            if (s.get("formality") or "informal") == "informal"  # skip Lean declarations
        ]
        return _candidates(informal, retrieved_by, paper=data.get("paper") or {})

    def neighbours(self, statement_id: str, retrieved_by: str) -> list[Candidate]:
        """Statements linked to this one in the dependency graph (documented, not yet
        checked live). The response is read defensively: {"statement", "neighbors"} where
        each neighbour is a statement record, possibly nested under "statement"."""
        data = self.http.get_json(
            f"{self.base_url}/graph/statement/{statement_id}",
            {"direction": "both", "formality": "informal"},
        )
        records = []
        for n in data.get("neighbors") or data.get("neighbours") or []:
            record = n.get("statement") if isinstance(n.get("statement"), dict) else n
            if (record.get("formality") or "informal") == "informal":
                records.append(record)
        return _candidates(records, retrieved_by)
