"""Combine what all retrievers found into one list of unique candidates."""

from __future__ import annotations

from dataclasses import replace

from checker.models import Candidate


def merge_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """De-duplicate by theorem ID, keeping the best score and every retrieval path.

    Inputs are not modified. Order: first appearance.
    """
    merged: dict[str, Candidate] = {}
    for c in candidates:
        if c.theorem_id not in merged:
            merged[c.theorem_id] = replace(c, retrieved_by=list(c.retrieved_by))
            continue
        m = merged[c.theorem_id]
        m.score = max(m.score, c.score)
        m.retrieved_by.extend(t for t in c.retrieved_by if t not in m.retrieved_by)
    return list(merged.values())
