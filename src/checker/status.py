"""Overall status from the judged evidence and from whether the run itself worked.

Thresholds are guesses until tuned on the benchmark's dev split.
"""

from __future__ import annotations

from dataclasses import dataclass

from checker.models import Evidence, Label, RunStats, Status


@dataclass(frozen=True)
class Thresholds:
    resolve: float = 0.7  # confidence for "proves"/"disproves" to count as settled
    partial: float = 0.5  # confidence for any related label to count as partial


DEFAULT_THRESHOLDS = Thresholds()


def _paper(e: Evidence) -> str:
    return e.candidate.paper.title if e.candidate.paper else "an unknown paper"


def decide_status(
    evidence: list[Evidence],
    t: Thresholds = DEFAULT_THRESHOLDS,
    stats: RunStats | None = None,
    n_sources: int = 1,
) -> tuple[Status, str]:
    """(status, one-sentence summary).

    `evidence` should exclude unrelated verdicts. `stats` tells whether sources or the judge
    failed: a run that couldn't look must never be reported as "no evidence found".
    """
    stats = stats or RunStats()
    all_failed = n_sources > 0 and len(stats.failed_sources) >= n_sources

    proves = [e for e in evidence
              if e.verdict.label is Label.PROVES and e.verdict.confidence >= t.resolve]
    disproves = [e for e in evidence
                 if e.verdict.label is Label.DISPROVES and e.verdict.confidence >= t.resolve]
    caveat = "" if stats.complete else " Some sources or judgements failed; see Problems."

    if proves and disproves:
        return Status.CONFLICTING, (
            "Conflicting evidence: some theorems appear to prove the conjecture and others to "
            "refute it. A person needs to check." + caveat
        )
    if proves or disproves:
        best = max(proves or disproves, key=lambda e: e.verdict.confidence)
        status = Status.PROVED if proves else Status.DISPROVED
        verb = "proves" if proves else "refutes"
        return status, (
            f"A theorem in {_paper(best)!r} appears to {verb.rstrip('s')} the conjecture "
            f"({best.verdict.label.value}, confidence {best.verdict.confidence:.2f}). "
            "Check the quoted statement and its hypotheses." + caveat
        )

    related = [e for e in evidence
               if e.verdict.label is not Label.UNRELATED and e.verdict.confidence >= t.partial]
    if related:
        return Status.PARTIALLY_RESOLVED, (
            f"Related results found ({len(related)}): special cases, weaker forms or steps "
            "towards it, but nothing that settles it with high confidence." + caveat
        )
    if all_failed:
        return Status.CHECK_FAILED, (
            "The check failed: no source could be searched, so nothing can be concluded. "
            "See Problems, then try again."
        )
    if not stats.complete:
        return Status.INCOMPLETE, (
            "Nothing relevant was found, but some sources or judgements failed, so this is "
            "not a reliable 'no evidence'. See Problems, then try again."
        )
    return Status.NO_EVIDENCE, (
        "No evidence found in the searched literature. This does not mean the conjecture is "
        "open or that a result is new: coverage is mostly arXiv theorem statements."
    )
