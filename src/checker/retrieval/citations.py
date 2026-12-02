"""Citation retriever: theorems from papers that cite the conjecture's source paper.

Papers that settle a conjecture almost always cite the paper that stated it, even when
they word the result very differently. So this path finds what text search misses.

Steps:
  1. Find the source paper in the CitationSource (DOI, arXiv ID or title).
  2. Take the most-cited half and the newest half of the papers citing it: well-known
     sources have hundreds of citing works (661 for the four colour theorem paper), and
     resolutions are usually either landmark papers or recent ones.
  3. Look each one up in the TheoremIndex (by arXiv ID, else exact title) and take its
     statements. Citing papers not in the index (often journal-only) are returned as
     `leads`, so the report can list them for a manual check.

Checked on real data (Kahn-Kalai, 2026-12-01): the source paper has 125 citing works and
"A proof of the Kahn-Kalai conjecture" ranks 5th by citations, so step 2 reaches it.
"""

from __future__ import annotations

from checker.interfaces import CitationSource, TheoremIndex
from checker.models import Conjecture, RetrievalResult, Work
from checker.text import normalise_title


class CitationRetriever:
    """Implements interfaces.Retriever. A failure on one citing paper skips only that paper."""

    name = "citations"

    def __init__(
        self,
        citations: CitationSource,
        index: TheoremIndex,
        max_citing_papers: int = 30,
    ) -> None:
        self.citations = citations
        self.index = index
        self.max_citing_papers = max_citing_papers

    def retrieve(self, conjecture: Conjecture, queries: list[str]) -> RetrievalResult:
        result = RetrievalResult()
        if not conjecture.source:
            result.notes.append(
                "No source paper given, so citation tracking was skipped. Giving the paper "
                "that stated the conjecture often finds results that word it differently."
            )
            return result

        try:
            source = self.citations.find_work(conjecture.source)
        except Exception as exc:
            result.errors.append(f"looking up the source paper failed: {exc}")
            result.failed = True
            return result
        if source is None:
            result.notes.append(
                f"Source paper not found: {conjecture.source!r}. Try its DOI or arXiv ID."
            )
            return result

        try:
            citing, total = self._citing_works(source)
        except Exception as exc:
            result.errors.append(f"listing papers that cite {source.title!r} failed: {exc}")
            result.failed = True
            return result
        result.notes.append(
            f"Source paper: {source.title!r}. {total} papers cite it; "
            f"checked {len(citing)} (most cited and newest)."
        )

        matched = lookup_errors = 0
        for work in citing:
            try:
                paper_id = self._find_in_index(work)
                if paper_id is None:
                    result.leads.append(work)
                    continue
                result.candidates.extend(
                    self.index.statements_of(paper_id, f"citation:{work.id}")
                )
                matched += 1
            except Exception as exc:
                lookup_errors += 1
                result.errors.append(f"reading citing paper {work.title[:60]!r} failed: {exc}")
                result.leads.append(work)
        # If every lookup failed, the theorem index is down: this path did not really run.
        result.failed = bool(citing) and lookup_errors == len(citing)
        result.notes.append(
            f"{matched} of them were found in {self.index.name} "
            f"({len(result.candidates)} statements); {len(result.leads)} listed to check by hand."
        )
        return result

    def _citing_works(self, source: Work) -> tuple[list[Work], int]:
        half = max(1, self.max_citing_papers // 2)
        most_cited, total = self.citations.citing_works(source, half, "most_cited")
        newest, _ = self.citations.citing_works(source, half, "newest")
        unique: dict[str, Work] = {}
        for work in most_cited + newest:
            unique.setdefault(work.id, work)
        return list(unique.values()), total

    def _find_in_index(self, work: Work) -> str | None:
        if not work.title:
            return None
        wanted = normalise_title(work.title)
        for ref in self.index.find_papers(work.title, limit=3):
            if work.arxiv_id and ref.arxiv_id == work.arxiv_id:
                return ref.id
            if normalise_title(ref.title) == wanted:
                return ref.id
        return None
