"""Citation tracker: theorems from papers that cite the conjecture's source paper.

Papers that settle a conjecture almost always cite the paper that stated it, even when
they phrase the result very differently. That makes citations a second retrieval path
that doesn't depend on wording.

Steps:
  1. Find the source paper in OpenAlex (by DOI, or by title search).
  2. List works that cite it, newest first.
  3. For each citing work, find it in Theorem Search by title and pull its statements.
"""

from __future__ import annotations

import os
import re
from typing import Any

from checker.models import Candidate, Conjecture
from checker.retrieval.base import HttpClient
from checker.retrieval.theorem_search import TheoremSearchClient

OPENALEX = "https://api.openalex.org"
DOI_RE = re.compile(r"^(?:https?://doi\.org/)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)


def normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


class OpenAlexClient:
    def __init__(self, http: HttpClient, email: str | None = None) -> None:
        self.http = http
        self.email = email if email is not None else os.environ.get("OPENALEX_EMAIL", "")

    def _params(self, extra: dict[str, Any]) -> dict[str, Any]:
        params = dict(extra)
        if self.email:
            params["mailto"] = self.email  # OpenAlex "polite pool"
        return params

    def find_work(self, source: str) -> dict[str, Any] | None:
        doi = DOI_RE.match(source.strip())
        if doi:
            data = self.http.get_json(f"{OPENALEX}/works/doi:{doi.group(1)}", self._params({}))
            return data if data.get("id") else None
        data = self.http.get_json(
            f"{OPENALEX}/works", self._params({"search": source, "per-page": 1})
        )
        results = data.get("results", [])
        return results[0] if results else None

    def citing_works(self, work_id: str, limit: int = 50) -> list[dict[str, Any]]:
        short_id = work_id.rsplit("/", 1)[-1]
        data = self.http.get_json(
            f"{OPENALEX}/works",
            self._params(
                {
                    "filter": f"cites:{short_id}",
                    "sort": "publication_date:desc",
                    "per-page": min(limit, 200),
                }
            ),
        )
        return list(data.get("results", []))[:limit]


class CitationRetriever:
    name = "citations"

    def __init__(
        self,
        openalex: OpenAlexClient,
        theorem_search: TheoremSearchClient,
        max_citing_papers: int = 30,
    ) -> None:
        self.openalex = openalex
        self.theorem_search = theorem_search
        self.max_citing_papers = max_citing_papers
        self.notes: list[str] = []  # what happened, for the report

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> list[Candidate]:
        self.notes = []
        if not conjecture.source:
            self.notes.append("No source paper given; citation tracking skipped.")
            return []
        work = self.openalex.find_work(conjecture.source)
        if not work:
            self.notes.append(f"Source paper not found in OpenAlex: {conjecture.source!r}")
            return []
        title = work.get("display_name") or work.get("title") or ""
        citing = self.openalex.citing_works(work["id"], limit=self.max_citing_papers)
        self.notes.append(f"Source paper: {title!r}; {len(citing)} citing works checked.")

        candidates: list[Candidate] = []
        matched = 0
        for cw in citing:
            cw_title = cw.get("display_name") or cw.get("title") or ""
            if not cw_title:
                continue
            paper_id = self._match_in_theorem_search(cw_title)
            if paper_id is None:
                continue
            matched += 1
            tag = f"citation:{cw.get('id', '')}"
            candidates.extend(self.theorem_search.paper_statements(paper_id, tag))
        self.notes.append(f"{matched} citing works found in Theorem Search.")
        return candidates

    def _match_in_theorem_search(self, title: str) -> str | None:
        wanted = normalise_title(title)
        for p in self.theorem_search.find_paper(title, limit=3):
            if normalise_title(p.get("title") or "") == wanted:
                return str(p.get("paper_id"))
        return None
