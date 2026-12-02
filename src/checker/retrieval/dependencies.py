"""Dependency expansion: add the statements that the best candidates use or are used by.

Why: a conjecture is sometimes settled by combining a lemma with the theorem that uses it,
and the judge sees one statement at a time. Pulling in a candidate's graph neighbours puts
those pieces in front of the judge (labelled "implies" when they settle it only together).

Off by default (CHECKER_EXPAND_DEPENDENCIES=1 turns it on): the Theorem Search endpoint it
uses, GET /graph/statement/{id}, is documented but not yet checked live.
"""

from __future__ import annotations

from checker.interfaces import StatementGraph
from checker.models import Candidate, Conjecture, RetrievalResult


class DependencyExpander:
    """Implements interfaces.CandidateExpander."""

    name = "dependencies"

    def __init__(self, graph: StatementGraph, top_n: int = 5, score_factor: float = 0.9):
        self.graph = graph
        self.top_n = top_n
        self.score_factor = score_factor

    def expand(self, conjecture: Conjecture, found: list[Candidate]) -> RetrievalResult:
        result = RetrievalResult()
        seeds = sorted((c for c in found if c.found_by_search), key=lambda c: -c.score)
        seeds = seeds[: self.top_n]
        known = {c.theorem_id for c in found}
        for seed in seeds:
            try:
                neighbours = self.graph.neighbours(seed.theorem_id, f"dependency:{seed.theorem_id}")
            except Exception as exc:
                result.errors.append(f"dependencies of {seed.theorem_id} failed: {exc}")
                continue
            for n in neighbours:
                if n.theorem_id in known:
                    continue
                known.add(n.theorem_id)
                n.score = round(seed.score * self.score_factor, 4)  # ranked just below its seed
                result.candidates.append(n)
        result.failed = bool(seeds) and len(result.errors) == len(seeds)
        result.notes.append(
            f"Added {len(result.candidates)} linked statements from the dependency graph of the "
            f"top {len(seeds)} search results."
        )
        return result
