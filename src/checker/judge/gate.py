"""Relevance gate: choose which candidates go to the (costly) judge, best first.

Why it's built this way (outside review, 2026-12-01): putting every citation-path statement
first, in citing-paper order, filled all judge slots with the first few citing papers'
lemmas. For Kahn-Kalai the resolving paper is the 5th citing paper, so it would never have
been judged, and no search result would have been judged either.

Rules now:
1. Candidates found by BOTH search and citations go first: two independent signals.
2. Citation-path statements are ranked by word overlap with the conjecture (they have no
   search score), and each citing paper contributes at most `per_paper_cap` statements.
3. The remaining slots alternate between the search list (by score) and the citation list
   (by overlap), so neither path can crowd out the other. If one list runs out, the other
   fills the rest.
4. Search results scoring below `min_score` are dropped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from checker.models import Candidate
from checker.text import word_overlap


@dataclass(frozen=True)
class GateConfig:
    max_candidates: int = 30
    min_score: float = 0.0
    per_paper_cap: int = 3


def _citing_paper(c: Candidate) -> str:
    tags = [t for t in c.retrieved_by if t.startswith("citation:")]
    return tags[0] if tags else (c.paper.id if c.paper and c.paper.id else c.theorem_id)


def relevance_gate(
    candidates: list[Candidate],
    conjecture: str,
    config: GateConfig = GateConfig(),  # noqa: B008 - frozen dataclass, safe default
) -> tuple[list[Candidate], int]:
    """(candidates to judge, best first; number skipped)."""
    if config.max_candidates <= 0:
        return [], len(candidates)

    def overlap(c: Candidate) -> float:
        return word_overlap(conjecture, f"{c.slogan or ''} {c.body}")

    both = [c for c in candidates if c.found_by_search and c.found_by_citation]
    search_only = [c for c in candidates
                   if c.found_by_search and not c.found_by_citation and c.score >= config.min_score]
    citation_only = [c for c in candidates if c.found_by_citation and not c.found_by_search]
    other = [c for c in candidates if not c.found_by_search and not c.found_by_citation]

    both.sort(key=lambda c: (c.score, overlap(c)), reverse=True)
    search_only.sort(key=lambda c: c.score, reverse=True)

    # Citation statements: best few per citing paper, then all of those by overlap.
    by_paper: dict[str, list[Candidate]] = defaultdict(list)
    for c in citation_only:
        by_paper[_citing_paper(c)].append(c)
    capped: list[Candidate] = []
    for group in by_paper.values():
        group.sort(key=overlap, reverse=True)
        capped.extend(group[: config.per_paper_cap])
    capped.sort(key=overlap, reverse=True)
    other.sort(key=overlap, reverse=True)

    kept = both[: config.max_candidates]
    queues = [search_only, capped]
    turn = 0
    while len(kept) < config.max_candidates and any(queues):
        queue = queues[turn % 2] or queues[(turn + 1) % 2]
        kept.append(queue.pop(0))
        turn += 1
    for c in other:  # anything from an unknown path, only if room is left
        if len(kept) >= config.max_candidates:
            break
        kept.append(c)
    return kept, len(candidates) - len(kept)
