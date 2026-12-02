"""Relevance gate: choose which candidates go to the (costly) judge, best first.

History (outside review, 2026-12-01):
- v1 put every citation-path statement first, in citing-paper order, so the first few
  citing papers' lemmas filled all judge slots. For Kahn-Kalai the resolving paper is the
  5th citing paper: it, and every search result, would have gone unjudged.
- v2 alternated search and citation queues and ranked citation statements by word overlap.
  Re-review: with 30 on-topic citing papers and a resolving theorem written mostly in LaTeX,
  overlap still ranked it out.

Rules now (v3):
1. Candidates found by BOTH search and citations go first: two independent signals.
2. Citation-path statements are chosen paper by paper. Each citing paper gets a priority
   from its TITLE (resolution words like "proof of", "counterexample", "disproof",
   "resolution", "conjecture", and overlap with the conjecture) and its best statement's
   overlap. Papers then take turns: the best statement of each paper in priority order, then
   the second best, ..., at most `per_paper_cap` each. Breadth across papers beats depth.
   Within a paper, main results (theorem, main theorem, corollary) come before lemmas.
3. The remaining slots alternate between the search list (by score) and that citation list,
   so neither path can crowd out the other. If one runs out, the other fills the rest.
4. Search results scoring below `min_score` are dropped.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from checker.models import Candidate
from checker.text import content_words, word_overlap


@dataclass(frozen=True)
class GateConfig:
    max_candidates: int = 30
    min_score: float = 0.0
    per_paper_cap: int = 3


RESOLUTION_WORDS = re.compile(
    r"\b(proof|proofs|proved|prove|resolution|resolve[sd]?|solution|settl\w*|counterexamples?|"
    r"disproof|false|refut\w*|answer)\b",
    re.IGNORECASE,
)
MAIN_KINDS = {"theorem", "corollary", "main theorem", "proposition"}


def _citing_paper(c: Candidate) -> str:
    tags = [t for t in c.retrieved_by if t.startswith("citation:")]
    return tags[0] if tags else (c.paper.id if c.paper and c.paper.id else c.theorem_id)


def _statement_score(c: Candidate, conjecture: str) -> float:
    overlap = word_overlap(conjecture, f"{c.slogan or ''} {c.body}")
    kind = (c.theorem_type or "").lower()
    name = (c.name or "").lower()
    main = kind in MAIN_KINDS or "main" in name or bool(re.search(r"\b(1|1\.1|a)\b", name))
    return overlap + (0.15 if main else 0.0)


def _paper_priority(title: str, conjecture: str, best_statement: float) -> float:
    resolution = 1.0 if RESOLUTION_WORDS.search(title) else 0.0
    mentions_conjecture = 0.5 if "conjecture" in title.lower() else 0.0
    shared = len(content_words(title) & content_words(conjecture))
    return resolution + mentions_conjecture + 0.2 * min(shared, 5) + best_statement


def _citation_order(cands: list[Candidate], conjecture: str, cap: int) -> list[Candidate]:
    by_paper: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        by_paper[_citing_paper(c)].append(c)
    ranked_papers = []
    for group in by_paper.values():
        group.sort(key=lambda c: _statement_score(c, conjecture), reverse=True)
        title = group[0].paper.title if group[0].paper else ""
        priority = _paper_priority(title, conjecture, _statement_score(group[0], conjecture))
        ranked_papers.append((priority, group[:cap]))
    ranked_papers.sort(key=lambda pg: pg[0], reverse=True)
    order: list[Candidate] = []
    for turn in range(cap):  # round robin: every paper's best, then every paper's second...
        order.extend(group[turn] for _, group in ranked_papers if turn < len(group))
    return order


def relevance_gate(
    candidates: list[Candidate],
    conjecture: str,
    config: GateConfig = GateConfig(),  # noqa: B008 - frozen dataclass, safe default
) -> tuple[list[Candidate], int]:
    """(candidates to judge, best first; number skipped)."""
    if config.max_candidates <= 0:
        return [], len(candidates)

    both = [c for c in candidates if c.found_by_search and c.found_by_citation]
    search_only = [c for c in candidates
                   if c.found_by_search and not c.found_by_citation and c.score >= config.min_score]
    citation_only = [c for c in candidates if c.found_by_citation and not c.found_by_search]
    other = [c for c in candidates if not c.found_by_search and not c.found_by_citation]

    both.sort(key=lambda c: (c.score, _statement_score(c, conjecture)), reverse=True)
    search_only.sort(key=lambda c: c.score, reverse=True)
    citation_queue = _citation_order(citation_only, conjecture, config.per_paper_cap)
    other.sort(key=lambda c: _statement_score(c, conjecture), reverse=True)

    kept = both[: config.max_candidates]
    queues = [search_only, citation_queue]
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
