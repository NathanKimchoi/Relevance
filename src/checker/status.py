"""Overall status from the judged evidence. Thresholds are guesses until tuned on the
benchmark's dev split."""

from __future__ import annotations

from dataclasses import dataclass

from checker.models import Evidence, Label, Status


@dataclass(frozen=True)
class Thresholds:
    resolve: float = 0.7  # confidence for "proves"/"disproves" to count as resolved
    partial: float = 0.5  # confidence for any related label to count as partial


DEFAULT_THRESHOLDS = Thresholds()


def decide_status(
    evidence: list[Evidence], t: Thresholds = DEFAULT_THRESHOLDS
) -> tuple[Status, str]:
    """(status, one-sentence summary). `evidence` should exclude unrelated verdicts."""
    strong = [
        e for e in evidence
        if e.verdict.label in (Label.PROVES, Label.DISPROVES) and e.verdict.confidence >= t.resolve
    ]
    proves = any(e.verdict.label is Label.PROVES for e in strong)
    disproves = any(e.verdict.label is Label.DISPROVES for e in strong)
    if proves and disproves:
        return Status.RESOLVED, (
            "Conflicting evidence: some theorems appear to prove the conjecture and others to "
            "disprove it. Needs human review."
        )
    if strong:
        best = max(strong, key=lambda e: e.verdict.confidence)
        verb = "proves" if best.verdict.label is Label.PROVES else "disproves"
        paper = best.candidate.paper.title if best.candidate.paper else "an unknown paper"
        return Status.RESOLVED, (
            f"Likely resolved: a theorem in {paper!r} {verb} the conjecture "
            f"(confidence {best.verdict.confidence:.2f})."
        )
    related = [
        e for e in evidence
        if e.verdict.label is not Label.UNRELATED and e.verdict.confidence >= t.partial
    ]
    if related:
        return Status.PARTIALLY_RESOLVED, (
            f"Partial results found ({len(related)}), but nothing that settles the conjecture "
            "with high confidence."
        )
    return Status.NO_EVIDENCE, (
        "No evidence found in the searched literature. This does not mean the conjecture is "
        "open: coverage is limited to the indexed sources."
    )
