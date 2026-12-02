"""Citation tracker: theorems from papers that cite the conjecture's source paper.

Papers that settle a conjecture almost always cite the paper that stated it, even when
they phrase the result very differently. That makes citations a second retrieval path
that doesn't depend on wording.

Steps:
  1. Find the source paper in OpenAlex (by DOI, arXiv ID, or title search).
  2. List works that cite it: the most-cited ones (landmark results) and the newest ones
     (recent resolutions), since well-known sources can have hundreds of citing works.
  3. For each citing work on arXiv, find it in Theorem Search and pull its statements.
     Matching is by arXiv ID when OpenAlex has one (DOIs of the form 10.48550/arxiv.X),
     otherwise by exact normalised title.
"""

from __future__ import annotations

import os
import re
from typing import Any

from checker.models import Candidate, Conjecture
from checker.retrieval.base import HttpClient
from checker.retrieval.theorem_search import TheoremSearchClient

OPENALEX = "https://api.openalex.org"
DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)
ARXIV_RE = re.compile(
    r"^(?:arxiv:|https?://arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})"
    r"(?:v\d+)?(?:\.pdf)?$",
    re.IGNORECASE,
)
ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(.+)$", re.IGNORECASE)


def normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _strip_version(arxiv_id: str | None) -> str | None:
    return re.sub(r"v\d+$", "", arxiv_id.strip().lower()) if arxiv_id else None


def arxiv_id_of(work: dict[str, Any]) -> str | None:
    """arXiv ID of an OpenAlex work, from ids.arxiv or an arXiv DOI."""
    ids = work.get("ids") or {}
    hosts = [
        loc.get("landing_page_url") or loc.get("pdf_url")
        for loc in (work.get("locations") or [])
        if isinstance(loc, dict)
    ]
    for value in (ids.get("arxiv"), ids.get("doi"), work.get("doi"), *hosts):
        if not value:
            continue
        m = ARXIV_DOI_RE.search(str(value))
        if m:
            return m.group(1)
        m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?$", str(value))
        if m:
            return re.sub(r"v\d+$", "", m.group(1))
    return None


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
        source = source.strip()
        doi = DOI_RE.match(source)
        arxiv = ARXIV_RE.match(source)
        if arxiv and not doi:
            doi_value = f"10.48550/arxiv.{arxiv.group(1)}"
        elif doi:
            doi_value = doi.group(1)
        else:
            doi_value = None
        if doi_value:
            data = self.http.get_json(f"{OPENALEX}/works/doi:{doi_value}", self._params({}))
            return data if data.get("id") else None
        data = self.http.get_json(
            f"{OPENALEX}/works", self._params({"search": source, "per-page": 1})
        )
        results = data.get("results", [])
        return results[0] if results else None

    def citing_works(
        self, work_id: str, limit: int = 25, sort: str = "publication_date:desc"
    ) -> tuple[list[dict[str, Any]], int]:
        """Return (works, total number of citing works)."""
        short_id = work_id.rsplit("/", 1)[-1]
        data = self.http.get_json(
            f"{OPENALEX}/works",
            self._params(
                {"filter": f"cites:{short_id}", "sort": sort, "per-page": min(limit, 200)}
            ),
        )
        total = int((data.get("meta") or {}).get("count") or len(data.get("results", [])))
        return list(data.get("results", []))[:limit], total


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

    def _citing(self, work_id: str) -> tuple[list[dict[str, Any]], int]:
        half = max(1, self.max_citing_papers // 2)
        most_cited, total = self.openalex.citing_works(work_id, half, "cited_by_count:desc")
        newest, _ = self.openalex.citing_works(work_id, half, "publication_date:desc")
        seen: set[str] = set()
        merged = []
        for w in most_cited + newest:
            key = w.get("id") or w.get("display_name") or ""
            if key and key not in seen:
                seen.add(key)
                merged.append(w)
        return merged, total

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
        citing, total = self._citing(work["id"])
        self.notes.append(
            f"Source paper: {title!r}; {total} citing works in OpenAlex, "
            f"{len(citing)} checked (most cited and newest)."
        )

        candidates: list[Candidate] = []
        matched = 0
        for cw in citing:
            paper_id = self._match_in_theorem_search(cw)
            if paper_id is None:
                continue
            matched += 1
            tag = f"citation:{cw.get('id', '')}"
            candidates.extend(self.theorem_search.paper_statements(paper_id, tag))
        self.notes.append(
            f"{matched} citing works found in Theorem Search (it indexes mostly arXiv)."
        )
        return candidates

    def _match_in_theorem_search(self, work: dict[str, Any]) -> str | None:
        title = work.get("display_name") or work.get("title") or ""
        if not title:
            return None
        arxiv = _strip_version(arxiv_id_of(work))
        wanted = normalise_title(title)
        for p in self.theorem_search.find_paper(title, limit=3):
            if arxiv and _strip_version(str(p.get("external_id") or "")) == arxiv:
                return str(p.get("paper_id"))
            if normalise_title(p.get("title") or "") == wanted:
                return str(p.get("paper_id"))
        return None
