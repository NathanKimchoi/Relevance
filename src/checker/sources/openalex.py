"""OpenAlex (openalex.org) as a CitationSource: find a paper, list papers citing it.

Checked live on 2026-12-01: search and `filter=cites:` work as expected; arXiv papers
carry DOIs of the form 10.48550/arxiv.X; well-known papers have hundreds of citing works.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from checker.http import NotFound
from checker.interfaces import HttpClient
from checker.models import Work
from checker.text import arxiv_id_from_link, parse_arxiv_id, parse_doi

API = "https://api.openalex.org"
ORDER = {"most_cited": "cited_by_count:desc", "newest": "publication_date:desc"}


def work_from_record(record: dict[str, Any]) -> Work:
    ids = record.get("ids") or {}
    hosts = [
        loc.get("landing_page_url") or loc.get("pdf_url")
        for loc in record.get("locations") or []
        if isinstance(loc, dict)
    ]
    arxiv = None
    for value in (ids.get("arxiv"), ids.get("doi"), record.get("doi"), *hosts):
        arxiv = arxiv_id_from_link(value)
        if arxiv:
            break
    venue = ((record.get("primary_location") or {}).get("source") or {}).get("display_name")
    return Work(
        id=str(record["id"]),
        title=record.get("display_name") or record.get("title") or "",
        year=record.get("publication_year"),
        doi=record.get("doi"),
        arxiv_id=arxiv,
        cited_by_count=record.get("cited_by_count"),
        venue=venue,
    )


class OpenAlexCitations:
    """Implements interfaces.CitationSource."""

    def __init__(self, http: HttpClient, email: str | None = None) -> None:
        self.http = http
        self.email = email if email is not None else os.environ.get("OPENALEX_EMAIL", "")

    def _params(self, extra: dict[str, Any]) -> dict[str, Any]:
        return {**extra, "mailto": self.email} if self.email else dict(extra)  # polite pool

    def find_work(self, source: str) -> Work | None:
        arxiv = parse_arxiv_id(source)
        doi = parse_doi(source) or (f"10.48550/arxiv.{arxiv}" if arxiv else None)
        if doi:
            try:
                record = self.http.get_json(f"{API}/works/doi:{doi}", self._params({}))
            except NotFound:
                return None
            return work_from_record(record) if record.get("id") else None
        data = self.http.get_json(f"{API}/works", self._params({"search": source, "per-page": 1}))
        results = data.get("results") or []
        return work_from_record(results[0]) if results else None

    def citing_works(
        self, work: Work, limit: int, order: Literal["most_cited", "newest"]
    ) -> tuple[list[Work], int]:
        short_id = work.id.rsplit("/", 1)[-1]
        data = self.http.get_json(
            f"{API}/works",
            self._params(
                {"filter": f"cites:{short_id}", "sort": ORDER[order], "per-page": min(limit, 200)}
            ),
        )
        results = data.get("results") or []
        total = int((data.get("meta") or {}).get("count") or len(results))
        return [work_from_record(r) for r in results[:limit]], total
