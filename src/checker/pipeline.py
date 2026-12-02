"""The pipeline: conjecture -> queries -> candidates -> [expand] -> gate -> judge -> status.

Every stage is a component passed in from wiring.py, so the pipeline itself never
changes when a component is replaced (e.g. our own index instead of the API).

Failure policy (after an outside review): nothing that goes wrong inside a stage stops the
run. Each problem is recorded; a run where sources failed can never be reported as
"no evidence found" (it becomes "incomplete" or "check failed", see status.py).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from checker.http import AuthError, ServiceDown
from checker.interfaces import CandidateExpander, Judge, QueryGenerator, Retriever
from checker.judge.gate import GateConfig, relevance_gate
from checker.judge.judge import JudgeError
from checker.llm.budget import Budget, BudgetExceeded, CountingLLM
from checker.models import (
    Candidate,
    Conjecture,
    Evidence,
    Label,
    Report,
    RetrievalResult,
    RunResult,
    RunStats,
    Work,
)
from checker.retrieval.merge import merge_candidates
from checker.status import Thresholds, decide_status

# Order of evidence in reports: decisive results first, then by confidence.
LABEL_ORDER = {Label.PROVES: 0, Label.DISPROVES: 0, Label.IMPLIES: 1, Label.PARTIAL: 2,
               Label.UNRELATED: 3}

Progress = Callable[[str], None]


def _no_progress(message: str) -> None:
    pass


@dataclass
class PipelineConfig:
    max_candidates: int = 30  # most candidates sent to the judge per conjecture
    min_score: float = 0.0  # search results below this score are not judged
    per_paper_cap: int = 3  # most statements judged from any one citing paper
    max_leads: int = 15  # most "papers to check by hand" listed in a report
    thresholds: Thresholds = field(default_factory=Thresholds)

    def __post_init__(self) -> None:
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be at least 1")

    @property
    def gate(self) -> GateConfig:
        return GateConfig(self.max_candidates, self.min_score, self.per_paper_cap)


class Pipeline:
    def __init__(
        self,
        queries: QueryGenerator,
        retrievers: list[Retriever],
        judge: Judge,
        config: PipelineConfig | None = None,
        budget: Budget | None = None,
        llm_meter: CountingLLM | None = None,
        expanders: list[CandidateExpander] | None = None,
    ) -> None:
        self.queries = queries
        self.retrievers = retrievers
        self.expanders = expanders or []
        self.judge = judge
        self.config = config or PipelineConfig()
        self.budget = budget
        self.llm_meter = llm_meter
        # Runs share the budget and meter, so one run at a time (a run takes minutes anyway).
        self._lock = threading.Lock()

    def estimate_llm_calls(self) -> int:
        """Upper bound on LLM calls for one conjecture: query generation plus the judge."""
        return 1 + self.config.max_candidates

    def run(self, conjecture: Conjecture, progress: Progress = _no_progress) -> RunResult:
        progress("Waiting for an earlier check to finish")
        with self._lock:
            if self.budget:
                self.budget.reset()
            calls_before = self.llm_meter.calls if self.llm_meter else 0
            result = self._run(conjecture, progress)
            if self.llm_meter:
                result.report.stats.llm_calls = self.llm_meter.calls - calls_before
            return result

    # ---------------------------------------------------------------- stages

    def _run(self, conjecture: Conjecture, progress: Progress) -> RunResult:
        stats = RunStats()
        progress("Writing search queries")
        stats.queries = self._make_queries(conjecture, stats)
        progress("Searching the literature")
        found, leads = self._retrieve(conjecture, stats)
        if self.expanders:
            progress("Following theorem dependencies")
            found = self._expand(conjecture, found, stats)
        candidates = merge_candidates(found)
        stats.candidates_found = len(candidates)

        ranked, stats.skipped_by_gate = relevance_gate(
            candidates, conjecture.statement, self.config.gate
        )
        judged = self._judge_all(conjecture, ranked, stats, progress)

        related = [e for e in judged if e.verdict.label is not Label.UNRELATED]
        related.sort(key=lambda e: (LABEL_ORDER[e.verdict.label], -e.verdict.confidence))
        status, summary = decide_status(
            related, self.config.thresholds, stats, n_sources=len(self.retrievers)
        )
        leads.sort(key=lambda w: -(w.cited_by_count or 0))
        report = Report(conjecture, status, summary, related, stats,
                        leads=leads[: self.config.max_leads])
        progress("Done")
        return RunResult(report=report, candidates=candidates, judged=judged, ranked=ranked)

    def _make_queries(self, conjecture: Conjecture, stats: RunStats) -> list[str]:
        try:
            queries = self.queries.generate(conjecture)
        except (AuthError, ServiceDown) as exc:  # the LLM is unusable: judging will fail too
            stats.fatal_error = f"The LLM could not be used: {exc}"
            stats.errors.append(f"query generation failed: {exc}")
            return [conjecture.statement]
        except Exception as exc:  # keep going with the raw statement
            stats.errors.append(f"query generation failed, searched the statement only: {exc}")
            return [conjecture.statement]
        return queries or [conjecture.statement]

    def _collect(self, name: str, result: RetrievalResult, stats: RunStats) -> None:
        stats.notes.extend(result.notes)
        stats.errors.extend(f"{name}: {e}" for e in result.errors)
        if result.failed:
            stats.failed_sources.append(name)

    def _retrieve(
        self, conjecture: Conjecture, stats: RunStats
    ) -> tuple[list[Candidate], list[Work]]:
        found: list[Candidate] = []
        leads: list[Work] = []
        for retriever in self.retrievers:
            try:
                result = retriever.retrieve(conjecture, stats.queries)
            except Exception as exc:  # a bug or outage in one source can't stop the run
                result = RetrievalResult(errors=[f"failed: {exc}"], failed=True)
            self._collect(retriever.name, result, stats)
            found.extend(result.candidates)
            leads.extend(result.leads)
        return found, leads

    def _expand(
        self, conjecture: Conjecture, found: list[Candidate], stats: RunStats
    ) -> list[Candidate]:
        extra: list[Candidate] = []
        for expander in self.expanders:
            try:
                result = expander.expand(conjecture, found)
            except Exception as exc:
                result = RetrievalResult(errors=[f"failed: {exc}"])
            # An expander failing makes the run less thorough, not unusable: note it only.
            stats.notes.extend(result.notes)
            stats.errors.extend(f"{expander.name}: {e}" for e in result.errors)
            extra.extend(result.candidates)
        return found + extra

    def _judge_all(
        self, conjecture: Conjecture, ranked: list[Candidate], stats: RunStats,
        progress: Progress,
    ) -> list[Evidence]:
        judged: list[Evidence] = []
        if stats.fatal_error:
            stats.judge_errors += len(ranked)
            return judged
        for i, candidate in enumerate(ranked, 1):
            progress(f"Judging candidate {i} of {len(ranked)}")
            try:
                verdict = self.judge.judge(conjecture, candidate)
            except (AuthError, ServiceDown) as exc:  # no point trying the rest
                stats.fatal_error = f"The judge could not be used: {exc}"
                stats.judge_errors += len(ranked) - i + 1
                stats.errors.append(f"judging stopped at candidate {i}: {exc}")
                break
            except JudgeError as exc:  # the judge answered, but unusably
                stats.rejected_verdicts += 1
                stats.errors.append(f"judge output rejected for {candidate.theorem_id}: {exc}")
                stats.rejected_replies.append({
                    "theorem_id": candidate.theorem_id, "reason": str(exc),
                    "reply": (exc.raw or "")[:2000],
                })
                continue
            except BudgetExceeded as exc:
                stats.judge_errors += len(ranked) - i + 1
                stats.errors.append(f"{exc} ({len(ranked) - i + 1} candidates not judged)")
                break
            except Exception as exc:  # network error, provider outage, bug: skip this one
                stats.judge_errors += 1
                stats.errors.append(f"judge failed for {candidate.theorem_id}: {exc}")
                continue
            stats.candidates_judged += 1
            if verdict.label is Label.UNRELATED:
                stats.unrelated += 1
            judged.append(Evidence(candidate, verdict))
        return judged
