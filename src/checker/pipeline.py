"""Conjecture -> queries -> candidates (search + citations) -> gate -> judge -> report."""

from __future__ import annotations

from dataclasses import dataclass

from checker.judge.judge import Judge, JudgeError, relevance_gate
from checker.llm.budget import BudgetExceeded
from checker.llm.client import LLMClient
from checker.models import (
    Candidate,
    Conjecture,
    Evidence,
    Label,
    Report,
    RunStats,
    Status,
)
from checker.queries import generate_queries
from checker.retrieval.base import Retriever

LABEL_ORDER = {
    Label.PROVES: 0,
    Label.DISPROVES: 0,
    Label.IMPLIES: 1,
    Label.PARTIAL: 2,
    Label.UNRELATED: 3,
}


@dataclass
class PipelineConfig:
    n_queries: int = 4
    max_candidates: int = 30  # most candidates sent to the judge per conjecture
    min_score: float = 0.0
    resolve_threshold: float = 0.7  # confidence needed to call a conjecture resolved
    partial_threshold: float = 0.5
    prompt_version: str = "v1"


class CountingLLM:
    """Counts every completion request (cached or not) for the run statistics."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.model = getattr(inner, "model", "unknown")
        self.calls = 0

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        self.calls += 1
        return self.inner.complete(system, prompt, max_tokens)


def merge_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """De-duplicate by theorem ID, keeping the best score and every retrieval path."""
    merged: dict[str, Candidate] = {}
    for c in candidates:
        if c.theorem_id not in merged:
            merged[c.theorem_id] = Candidate(**{**c.__dict__, "retrieved_by": list(c.retrieved_by)})
            continue
        m = merged[c.theorem_id]
        m.score = max(m.score, c.score)
        m.retrieved_by.extend(t for t in c.retrieved_by if t not in m.retrieved_by)
    return list(merged.values())


def decide_status(evidence: list[Evidence], config: PipelineConfig) -> tuple[Status, str]:
    strong = [
        e for e in evidence
        if e.verdict.label in (Label.PROVES, Label.DISPROVES)
        and e.verdict.confidence >= config.resolve_threshold
    ]
    proves = [e for e in strong if e.verdict.label is Label.PROVES]
    disproves = [e for e in strong if e.verdict.label is Label.DISPROVES]
    if proves and disproves:
        return Status.RESOLVED, (
            "Conflicting evidence: some theorems appear to prove the conjecture and others to "
            "disprove it. Needs human review."
        )
    if strong:
        e = strong[0]
        verb = "proves" if e.verdict.label is Label.PROVES else "disproves"
        paper = e.candidate.paper.title if e.candidate.paper else "an unknown paper"
        return Status.RESOLVED, (
            f"Likely resolved: a theorem in {paper!r} {verb} the conjecture "
            f"(confidence {e.verdict.confidence:.2f})."
        )
    weaker = [
        e for e in evidence
        if e.verdict.label is not Label.UNRELATED
        and e.verdict.confidence >= config.partial_threshold
    ]
    if weaker:
        return Status.PARTIALLY_RESOLVED, (
            f"Partial results found ({len(weaker)}), but nothing that settles the conjecture "
            "with high confidence."
        )
    return Status.NO_EVIDENCE, (
        "No evidence found in the searched literature. This does not mean the conjecture is "
        "open: coverage is limited to the indexed sources."
    )


class Pipeline:
    def __init__(
        self,
        llm: LLMClient,
        retrievers: list[Retriever],
        config: PipelineConfig | None = None,
    ) -> None:
        self.llm = CountingLLM(llm)
        self.retrievers = retrievers
        self.config = config or PipelineConfig()
        self.judge = Judge(self.llm, self.config.prompt_version)
        self.last_candidates: list[Candidate] = []  # all merged candidates, for evaluation

    def estimate_llm_calls(self) -> int:
        """Upper bound on LLM calls for one conjecture: query generation plus the judge."""
        return 1 + self.config.max_candidates

    def run(self, conjecture: Conjecture) -> Report:
        stats = RunStats()
        try:
            stats.queries = generate_queries(conjecture, self.llm, self.config.n_queries)
        except Exception as exc:  # noqa: BLE001 - keep going with the raw statement
            stats.errors.append(f"query generation: {exc}")
            stats.queries = [conjecture.statement]

        found: list[Candidate] = []
        for r in self.retrievers:
            try:
                found.extend(r.retrieve(conjecture, stats.queries))
            except Exception as exc:  # noqa: BLE001 - one failing source shouldn't stop the run
                stats.errors.append(f"{r.name}: {exc}")
            stats.notes.extend(getattr(r, "notes", []))

        candidates = merge_candidates(found)
        self.last_candidates = candidates
        stats.candidates_found = len(candidates)
        kept, stats.skipped_by_gate = relevance_gate(
            candidates, self.config.max_candidates, self.config.min_score
        )

        evidence: list[Evidence] = []
        for c in kept:
            try:
                verdict = self.judge.judge(conjecture, c)
            except JudgeError as exc:
                stats.rejected_verdicts += 1
                stats.errors.append(f"judge rejected output for {c.theorem_id}: {exc}")
                continue
            except BudgetExceeded as exc:
                stats.errors.append(str(exc))
                break
            stats.candidates_judged += 1
            if verdict.label is Label.UNRELATED:
                stats.unrelated += 1
            else:
                evidence.append(Evidence(c, verdict))

        evidence.sort(key=lambda e: (LABEL_ORDER[e.verdict.label], -e.verdict.confidence))
        status, summary = decide_status(evidence, self.config)
        stats.llm_calls = self.llm.calls
        return Report(conjecture, status, summary, evidence, stats)
