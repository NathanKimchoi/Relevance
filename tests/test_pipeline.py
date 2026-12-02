"""Pipeline behaviour, status rules, report output and CLI."""

import json
import threading

from checker.cli import main
from checker.judge.judge import JudgeError
from checker.llm.budget import Budget
from checker.models import Candidate, Evidence, Label, RetrievalResult, Status, Verdict
from checker.pipeline import Pipeline, PipelineConfig
from checker.queries import StatementOnlyQueries
from checker.report import to_json, to_markdown
from checker.settings import Settings
from checker.status import Thresholds, decide_status
from checker.wiring import build_pipeline
from tests.conftest import GOLDBACH, PLANAR, UNKNOWN

SETTINGS = Settings()


def offline(**kw):
    return build_pipeline(SETTINGS, offline=True, **kw)


def ev(label, conf, title="P"):
    from checker.models import Paper

    c = Candidate("t", "body", paper=Paper(title=title))
    return Evidence(c, Verdict("t", label, "j", "q", conf, "v1"))


# ------------------------------------------------------------------ status rules


def test_status_rules():
    t = Thresholds()
    assert decide_status([ev(Label.PROVES, 0.9)], t)[0] is Status.RESOLVED
    assert decide_status([ev(Label.DISPROVES, 0.9)], t)[0] is Status.RESOLVED
    assert decide_status([ev(Label.PROVES, 0.6)], t)[0] is Status.PARTIALLY_RESOLVED
    assert decide_status([ev(Label.IMPLIES, 0.8)], t)[0] is Status.PARTIALLY_RESOLVED
    assert decide_status([ev(Label.PARTIAL, 0.3)], t)[0] is Status.NO_EVIDENCE
    assert decide_status([], t)[0] is Status.NO_EVIDENCE
    status, summary = decide_status([ev(Label.PROVES, 0.9), ev(Label.DISPROVES, 0.8)], t)
    assert status is Status.RESOLVED and "Conflicting" in summary


def test_summary_names_the_most_confident_paper():
    _, summary = decide_status([ev(Label.PROVES, 0.75, "Weak"), ev(Label.PROVES, 0.95, "Strong")])
    assert "Strong" in summary


# ------------------------------------------------------------------ end to end (demo world)


def test_resolved():
    result = offline().run(PLANAR)
    top = result.report.evidence[0]
    assert result.report.status is Status.RESOLVED
    assert top.candidate.theorem_id == "t-4ct" and top.verdict.quote in top.candidate.body


def test_partial_found_through_citations():
    report = offline().run(GOLDBACH).report
    assert report.status is Status.PARTIALLY_RESOLVED
    chen = next(e for e in report.evidence if e.candidate.theorem_id == "t-chen")
    assert chen.candidate.found_by_citation


def test_no_evidence():
    report = offline().run(UNKNOWN).report
    assert report.status is Status.NO_EVIDENCE
    assert "does not mean the conjecture is open" in report.summary


def test_run_result_keeps_all_candidates_and_unrelated_verdicts():
    result = offline().run(GOLDBACH)
    assert len(result.candidates) == result.report.stats.candidates_found
    assert any(e.verdict.label is Label.UNRELATED for e in result.judged)
    assert all(e.verdict.label is not Label.UNRELATED for e in result.report.evidence)


def test_llm_calls_are_counted_per_run_not_cumulatively():
    pipeline = offline()
    first = pipeline.run(PLANAR).report.stats.llm_calls
    second = pipeline.run(PLANAR).report.stats.llm_calls
    assert first == second > 0


def test_max_candidates_limits_judge_calls():
    report = offline(config=PipelineConfig(max_candidates=1)).run(PLANAR).report
    assert report.stats.candidates_judged == 1 and report.stats.llm_calls == 2


# ------------------------------------------------------------------ failure handling


class OneCandidate:
    name = "one"

    def retrieve(self, conjecture, queries):
        return RetrievalResult([Candidate("x", "Some theorem.", score=0.5)], ["note"])


class Broken:
    name = "broken"

    def retrieve(self, conjecture, queries):
        raise ConnectionError("service down")


class RejectingJudge:
    def judge(self, conjecture, candidate):
        raise JudgeError("bad output")


class BudgetJudge:
    def __init__(self):
        self.budget = Budget(max_calls=1)

    def judge(self, conjecture, candidate):
        self.budget.charge()
        return Verdict(candidate.theorem_id, Label.PARTIAL, "j", "Some", 0.8, "v1")


class FailingQueries:
    def generate(self, conjecture):
        raise TimeoutError("LLM timed out")


def test_one_failing_retriever_does_not_stop_the_run():
    p = Pipeline(StatementOnlyQueries(), [Broken(), OneCandidate()], RejectingJudge())
    report = p.run(PLANAR).report
    assert any("broken failed: service down" in e for e in report.stats.errors)
    assert report.stats.candidates_found == 1 and report.stats.rejected_verdicts == 1
    assert report.status is Status.NO_EVIDENCE


def test_query_generation_failure_falls_back_to_statement():
    report = Pipeline(FailingQueries(), [OneCandidate()], RejectingJudge()).run(PLANAR).report
    assert report.stats.queries == [PLANAR.statement]
    assert "query generation failed" in report.stats.errors[0]


def test_budget_exhaustion_stops_judging_but_keeps_results():
    class TwoCandidates(OneCandidate):
        def retrieve(self, conjecture, queries):
            return RetrievalResult([Candidate("a", "Some x.", score=0.9),
                                    Candidate("b", "Some y.", score=0.8)])

    report = Pipeline(StatementOnlyQueries(), [TwoCandidates()], BudgetJudge()).run(PLANAR).report
    assert report.stats.candidates_judged == 1
    assert any("Stopped after 1 LLM calls" in e for e in report.stats.errors)


def test_runs_are_serialised():
    """Concurrent runs (e.g. two web requests) must not share per-run state."""
    pipeline = offline()
    counts = []

    def run():
        counts.append(pipeline.run(PLANAR).report.stats.llm_calls)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(counts)) == 1


# ------------------------------------------------------------------ report and CLI


def test_markdown_and_json_reports():
    report = offline().run(PLANAR).report
    md = to_markdown(report)
    assert "## Status: Likely resolved" in md and "PROVES" in md and "Key phrase" in md
    data = json.loads(to_json(report))
    assert data["status"] == "resolved" and data["evidence"][0]["verdict"]["label"] == "proves"


def test_cli_check_writes_json(tmp_path):
    out = tmp_path / "r.json"
    assert main(["check", PLANAR.statement, "--offline", "--json", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "resolved"


def test_cli_refuses_over_budget_and_bad_input(monkeypatch):
    monkeypatch.setenv("CHECKER_MAX_LLM_CALLS", "5")
    assert main(["check", PLANAR.statement, "--offline"]) == 2
    monkeypatch.delenv("CHECKER_MAX_LLM_CALLS")
    assert main(["check", "   ", "--offline"]) == 2
    assert main(["check", "x" * 2001, "--offline"]) == 2


def test_cli_live_without_key_explains(capsys):
    assert main(["check", PLANAR.statement]) == 2
    assert "Set ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_cli_search_offline(capsys):
    assert main(["search", "planar four colors", "--offline", "-n", "2"]) == 0
    assert "planar" in capsys.readouterr().out.lower()
