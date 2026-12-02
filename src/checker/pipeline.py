"""The pipeline: conjecture -> queries -> candidates -> gate -> judge -> status -> report.

Every stage is a component passed in from wiring.py, so the pipeline itself never
changes when a component is replaced (e.g. our own index instead of the API).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from checker.interfaces import Judge, QueryGenerator, Retriever
from checker.judge.gate import relevance_gate
from checker.judge.judge import JudgeError
from checker.llm.budget import Budget, BudgetExceeded, CountingLLM
from checker.models import (
    Candidate,
    Conjecture,
    Evidence,
    Label,
    Report,
    RunResult,
    RunStats,
)
from checker.retrieval.merge import merge_candidates
from checker.status import Thresholds, decide_status

# Order of evidence in reports: decisive results first, then by confidence.
LABEL_ORDER = {Label.PROVES: 0, Label.DISPROVES: 0, Label.IMPLIES: 1, Label.PARTIAL: 2,
               Label.UNRELATED: 3}


@dataclass
class PipelineConfig:
    max_candidates: int = 30  # most candidates sent to the judge per conjecture
    min_score: float = 0.0  # search results below this score are not judged
    thresholds: Thresholds = field(default_factory=Thresholds)


class Pipeline:
    def __init__(
        self,
        queries: QueryGenerator,
        retrievers: list[Retriever],
        judge: Judge,
        config: PipelineConfig | None = None,
        budget: Budget | None = None,
        llm_meter: CountingLLM | None = None,
    ) -> None:
        self.queries = queries
        self.retrievers = retrievers
        self.judge = judge
        self.config = config or PipelineConfig()
        self.budget = budget
        self.llm_meter = llm_meter
        # Runs share the budget and meter, so one run at a time (a run takes minutes anyway).
        self._lock = threading.Lock()

    def estimate_llm_calls(self) -> int:
        """Upper bound on LLM calls for one conjecture: query generation plus the judge."""
        return 1 + self.config.max_candidates

    def run(self, conjecture: Conjecture) -> RunResult:
        with self._lock:
            if self.budget:
                self.budget.reset()
            calls_before = self.llm_meter.calls if self.llm_meter else 0
            result = self._run(conjecture)
            if self.llm_meter:
                result.report.stats.llm_calls = self.llm_meter.calls - calls_before
            return result

    # ---------------------------------------------------------------- stages

    def _run(self, conjecture: Conjecture) -> RunResult:
        stats = RunStats()
        stats.queries = self._make_queries(conjecture, stats)
        candidates = self._retrieve(conjecture, stats)
        kept, stats.skipped_by_gate = relevance_gate(
            candidates, self.config.max_candidates, self.config.min_score
        )
        judged = self._judge_all(conjecture, kept, stats)
        related = [e for e in judged if e.verdict.label is not Label.UNRELATED]
        related.sort(key=lambda e: (LABEL_ORDER[e.verdict.label], -e.verdict.confidence))
        status, summary = decide_status(related, self.config.thresholds)
        report = Report(conjecture, status, summary, related, stats)
        return RunResult(report=report, candidates=candidates, judged=judged)

    def _make_queries(self, conjecture: Conjecture, stats: RunStats) -> list[str]:
        try:
            return self.queries.generate(conjecture)
        except Exception as exc:  # keep going with the raw statement
            stats.errors.append(f"query generation failed, using the statement only: {exc}")
            return [conjecture.statement]

    def _retrieve(self, conjecture: Conjecture, stats: RunStats) -> list[Candidate]:
        found: list[Candidate] = []
        for retriever in self.retrievers:
            try:
                result = retriever.retrieve(conjecture, stats.queries)
            except Exception as exc:  # one failing source shouldn't stop the run
                stats.errors.append(f"{retriever.name} failed: {exc}")
                continue
            found.extend(result.candidates)
            stats.notes.extend(result.notes)
        candidates = merge_candidates(found)
        stats.candidates_found = len(candidates)
        return candidates

    def _judge_all(
        self, conjecture: Conjecture, candidates: list[Candidate], stats: RunStats
    ) -> list[Evidence]:
        judged: list[Evidence] = []
        for candidate in candidates:
            try:
                verdict = self.judge.judge(conjecture, candidate)
            except JudgeError as exc:
                stats.rejected_verdicts += 1
                stats.errors.append(f"judge output rejected for {candidate.theorem_id}: {exc}")
                continue
            except BudgetExceeded as exc:
                stats.errors.append(str(exc))
                break
            stats.candidates_judged += 1
            if verdict.label is Label.UNRELATED:
                stats.unrelated += 1
            judged.append(Evidence(candidate, verdict))
        return judged
