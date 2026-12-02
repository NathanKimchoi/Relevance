"""Relevance gate: choose which candidates go to the (costly) judge."""

from __future__ import annotations

from checker.models import Candidate


def relevance_gate(
    candidates: list[Candidate], max_candidates: int = 30, min_score: float = 0.0
) -> tuple[list[Candidate], int]:
    """Keep the most promising candidates. Returns (kept, number skipped).

    Rules:
    - Candidates found through citations go first: a paper citing the source is strong
      evidence of relevance, and citation-path statements have no search score.
    - Search results scoring below `min_score` are dropped.
    - Within each group, higher search score first; at most `max_candidates` are kept.
    """
    eligible = [c for c in candidates if c.found_by_citation or c.score >= min_score]
    ranked = sorted(eligible, key=lambda c: (c.found_by_citation, c.score), reverse=True)
    kept = ranked[:max_candidates]
    return kept, len(candidates) - len(kept)
