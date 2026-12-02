"""Pipeline behaviour, failure handling, status rules, report output and CLI.

Several tests reproduce problems found in an outside review (2026-12-01) so they stay fixed.
"""

import json
import threading

import pytest
import requests

from checker.cli import main
from checker.judge.judge import JudgeError
from checker.llm.budget import Budget
from checker.models import (
    Candidate,
    Conjecture,
    Evidence,
    Label,
    Paper,
    RetrievalResult,
    RunStats,
    Status,
    Verdict,
    Work,
)
from checker.pipeline import Pipeline, PipelineConfig
from checker.queries import StatementOnlyQueries
from checker.report import problems, safe_link, to_json, to_markdown
from checker.settings import Settings
from checker.status import Thresholds, decide_status
from checker.wiring import build_pipeline
from tests.conftest import GOLDBACH, PLANAR, UNKNOWN

SETTINGS = Settings()


def offline(**kw):
    return build_pipeline(SETTINGS, offline=True, **kw)


def ev(label, conf, title="P"):
    c = Candidate("t", "body", paper=Paper(title=title))
    return Evidence(c, Verdict("t", label, "j", "q", conf, "v1"))


# ------------------------------------------------------------------ status rules


def test_status_rules_when_everything_worked():
    t = Thresholds()
    assert decide_status([ev(Label.PROVES, 0.9)], t)[0] is Status.PROVED
    assert decide_status([ev(Label.DISPROVES, 0.9)], t)[0] is Status.DISPROVED
    assert decide_status([ev(Label.PROVES, 0.9), ev(Label.DISPROVES, 0.8)], t)[0] is (
        Status.CONFLICTING)
    assert decide_status([ev(Label.PROVES, 0.6)], t)[0] is Status.PARTIALLY_RESOLVED
    # A confident "implies" (a stronger result is proved) settles the conjecture too
    assert decide_status([ev(Label.IMPLIES, 0.8)], t)[0] is Status.PROVED
    assert decide_status([ev(Label.IMPLIES, 0.6)], t)[0] is Status.PARTIALLY_RESOLVED
    assert decide_status([ev(Label.PARTIAL, 0.3)], t)[0] is Status.NO_EVIDENCE
    assert decide_status([], t)[0] is Status.NO_EVIDENCE


def test_failures_never_look_like_no_evidence():
    some = RunStats(failed_sources=["citations"])
    assert decide_status([], stats=some, n_sources=2)[0] is Status.INCOMPLETE
    every = RunStats(failed_sources=["search", "citations"])
    assert decide_status([], stats=every, n_sources=2)[0] is Status.CHECK_FAILED
    judge = RunStats(judge_errors=3)
    assert decide_status([], stats=judge, n_sources=2)[0] is Status.INCOMPLETE
    # Positive evidence still counts even if something else failed, with a caveat
    status, summary = decide_status([ev(Label.PROVES, 0.9)], stats=some, n_sources=2)
    assert status is Status.PROVED and "failed" in summary


def test_fatal_error_is_check_failed_and_found_but_unjudged_is_explained():
    fatal = RunStats(fatal_error="LLM key rejected (401)")
    assert decide_status([], stats=fatal, n_sources=2)[0] is Status.CHECK_FAILED
    unjudged = RunStats(candidates_found=12, candidates_judged=0, judge_errors=12)
    status, summary = decide_status([], stats=unjudged, n_sources=2)
    assert status is Status.INCOMPLETE and "none" in summary.lower()


def test_summary_names_the_most_confident_paper():
    _, summary = decide_status([ev(Label.PROVES, 0.75, "Weak"), ev(Label.PROVES, 0.95, "Strong")])
    assert "Strong" in summary


# ------------------------------------------------------------------ end to end (demo world)


def test_proved():
    result = offline().run(PLANAR)
    top = result.report.evidence[0]
    assert result.report.status is Status.PROVED and result.report.stats.complete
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


def test_run_result_keeps_all_candidates_ranked_and_unrelated_verdicts():
    result = offline().run(GOLDBACH)
    assert len(result.candidates) == result.report.stats.candidates_found
    assert result.ranked and len(result.ranked) <= len(result.candidates)
    assert any(e.verdict.label is Label.UNRELATED for e in result.judged)
    assert all(e.verdict.label is not Label.UNRELATED for e in result.report.evidence)


def test_llm_calls_are_counted_per_run_not_cumulatively():
    pipeline = offline()
    first = pipeline.run(PLANAR).report.stats.llm_calls
    assert first == pipeline.run(PLANAR).report.stats.llm_calls > 0


def test_max_candidates_limits_judge_calls_and_must_be_positive():
    report = offline(config=PipelineConfig(max_candidates=1)).run(PLANAR).report
    assert report.stats.candidates_judged == 1 and report.stats.llm_calls == 2
    with pytest.raises(ValueError):
        PipelineConfig(max_candidates=0)


def test_progress_is_reported():
    stages: list[str] = []
    offline().run(PLANAR, stages.append)
    assert stages[0].startswith("Waiting") and "Searching the literature" in stages
    assert any(s.startswith("Judging candidate") for s in stages) and stages[-1] == "Done"


# ------------------------------------------------------------------ failure handling


class OneCandidate:
    name = "one"

    def retrieve(self, conjecture, queries):
        return RetrievalResult([Candidate("x", "Some theorem.", score=0.5)], ["note"])


class Broken:
    name = "broken"

    def retrieve(self, conjecture, queries):
        raise ConnectionError("service down")


class FlakyIndex:
    """Fails for one query only."""

    name = "flaky"

    def search(self, query, n_results=10):
        if "bad" in query:
            raise requests.HTTPError("503")
        return [Candidate(f"c-{query}", "A theorem statement.", score=0.5,
                          retrieved_by=[f"search:{query}"])]

    def find_papers(self, title, limit=3):
        return []

    def statements_of(self, paper_id, retrieved_by):
        return []


class RejectingJudge:
    def judge(self, conjecture, candidate):
        raise JudgeError("bad output")


class HttpErrorJudge:
    """The reviewer's crash case: a network error inside the judge."""

    def __init__(self):
        self.calls = 0

    def judge(self, conjecture, candidate):
        self.calls += 1
        if self.calls == 1:
            raise requests.HTTPError("502 Bad Gateway")
        return Verdict(candidate.theorem_id, Label.PARTIAL, "j", candidate.body, 0.8, "v")


class FailingQueries:
    def generate(self, conjecture):
        raise TimeoutError("LLM timed out")


def test_total_failure_is_check_failed_not_no_evidence():
    p = Pipeline(StatementOnlyQueries(), [Broken()], RejectingJudge())
    report = p.run(PLANAR).report
    assert report.status is Status.CHECK_FAILED
    assert report.stats.failed_sources == ["broken"] and problems(report)
    assert "## Check failed" in to_markdown(report)
    assert "Problems with this check" in to_markdown(report)


def test_one_failing_source_makes_no_evidence_incomplete():
    p = Pipeline(StatementOnlyQueries(), [Broken(), OneCandidate()], RejectingJudge())
    report = p.run(PLANAR).report
    assert report.status is Status.INCOMPLETE
    assert any("broken: failed: service down" in e for e in report.stats.errors)
    assert report.stats.candidates_found == 1 and report.stats.rejected_verdicts == 1


def test_judge_network_error_skips_one_candidate_instead_of_crashing():
    class Two(OneCandidate):
        def retrieve(self, conjecture, queries):
            return RetrievalResult([Candidate("a", "First theorem text.", score=0.9),
                                    Candidate("b", "Second theorem text.", score=0.8)])

    report = Pipeline(StatementOnlyQueries(), [Two()], HttpErrorJudge()).run(PLANAR).report
    assert report.stats.judge_errors == 1 and report.stats.candidates_judged == 1
    assert report.status is Status.PARTIALLY_RESOLVED and not report.stats.complete
    assert any("judge failed for a: 502" in e for e in report.stats.errors)


def test_one_failing_query_does_not_lose_the_others():
    from checker.retrieval.search import SearchRetriever

    class Queries:
        def generate(self, conjecture):
            return ["good one", "bad one", "good two"]

    p = Pipeline(Queries(), [SearchRetriever(FlakyIndex())], RejectingJudge())
    report = p.run(PLANAR).report
    assert report.stats.candidates_found == 2 and not report.stats.failed_sources
    assert any("search failed for 'bad one'" in e for e in report.stats.errors)


def test_query_generation_failure_falls_back_to_statement():
    report = Pipeline(FailingQueries(), [OneCandidate()], RejectingJudge()).run(PLANAR).report
    assert report.stats.queries == [PLANAR.statement]
    assert "query generation failed" in report.stats.errors[0]


def test_budget_exhaustion_counts_the_unjudged_candidates():
    class Three(OneCandidate):
        def retrieve(self, conjecture, queries):
            return RetrievalResult([Candidate(i, f"Statement number {i} here.", score=0.9)
                                    for i in "abc"])

    class BudgetJudge:
        budget = Budget(max_calls=1)

        def judge(self, conjecture, candidate):
            self.budget.charge()
            return Verdict(candidate.theorem_id, Label.PARTIAL, "j", candidate.body, 0.8, "v")

    report = Pipeline(StatementOnlyQueries(), [Three()], BudgetJudge()).run(PLANAR).report
    assert report.stats.candidates_judged == 1 and report.stats.judge_errors == 2
    assert any("2 candidates not judged" in e for e in report.stats.errors)


def test_runs_are_serialised():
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


def test_leads_are_reported_most_cited_first():
    class WithLeads(OneCandidate):
        def retrieve(self, conjecture, queries):
            return RetrievalResult(leads=[Work("W1", "Minor note", cited_by_count=2),
                                          Work("W2", "Journal proof", 2023, cited_by_count=90,
                                               doi="10.1090/jams/1028", venue="JAMS")])

    report = Pipeline(StatementOnlyQueries(), [WithLeads()], RejectingJudge()).run(PLANAR).report
    assert [w.id for w in report.leads] == ["W2", "W1"]
    md = to_markdown(report)
    assert "## Papers to check by hand" in md
    assert "[Journal proof](https://doi.org/10.1090/jams/1028) (2023, JAMS, 90 citations)" in md


# ------------------------------------------------------------------ report and CLI


def test_markdown_and_json_reports():
    report = offline().run(PLANAR).report
    md = to_markdown(report)
    assert "## Appears proved" in md and "PROVES, high confidence (0.95)" in md
    assert "Source: demo, 900 citations" in md and "does not mean" in md
    data = json.loads(to_json(report))
    assert data["status"] == "proved" and data["status_text"] == "Appears proved"
    assert data["complete"] is True and data["evidence"][0]["verdict"]["label"] == "proves"


def test_only_web_links_are_shown():
    assert safe_link("https://arxiv.org/abs/1") == "https://arxiv.org/abs/1"
    assert safe_link("javascript:alert(1)") is None and safe_link(None) is None


def test_cli_check_writes_json(tmp_path):
    out = tmp_path / "r.json"
    assert main(["check", PLANAR.statement, "--offline", "--json", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "proved"


def test_cli_rejects_bad_input_and_over_budget(monkeypatch):
    assert main(["check", "   ", "--offline"]) == 2
    assert main(["check", "x" * 2001, "--offline"]) == 2
    assert main(["check", PLANAR.statement, "--offline", "--max-candidates", "-5"]) == 2
    monkeypatch.setenv("CHECKER_MAX_LLM_CALLS", "5")
    assert main(["check", PLANAR.statement, "--offline"]) == 2


def test_cli_exit_code_3_when_check_failed(monkeypatch, capsys):
    """Live mode with every service unreachable: must not exit 0 with 'No evidence'."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def unreachable(*args, **kwargs):
        raise requests.ConnectionError("network unreachable")

    monkeypatch.setattr(requests, "get", unreachable)
    monkeypatch.setattr(requests, "post", unreachable)
    monkeypatch.setattr("checker.http.time.sleep", lambda s: None)
    code = main(["check", PLANAR.statement, "--source", "arXiv:2208.10936"])
    out, err = capsys.readouterr()
    assert code == 3 and "## Check failed" in out and "Warning: Check failed" in err


def test_cli_live_without_key_explains(capsys):
    assert main(["check", PLANAR.statement]) == 2
    assert "Set ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_cli_search_offline(capsys):
    assert main(["search", "planar four colors", "--offline", "-n", "2"]) == 0
    assert "planar" in capsys.readouterr().out.lower()


def test_cli_verbose_prints_progress(capsys):
    main(["check", PLANAR.statement, "--offline", "-v"])
    assert "... Judging candidate 1" in capsys.readouterr().err


def test_conjecture_type_is_used():
    assert Conjecture("x").source is None


# ------------------------------------------------------------------ fatal LLM errors


class DeadKeyLLM:
    def complete(self, prompt, system="", max_tokens=1000, temperature=0.0):
        from checker.http import AuthError
        raise AuthError("401 from api: check the API key")


def test_rejected_llm_key_is_check_failed_not_no_evidence():
    from checker.judge.judge import LLMJudge
    from checker.queries import LLMQueryGenerator
    base = offline()
    pipe = Pipeline(LLMQueryGenerator(DeadKeyLLM()), base.retrievers, LLMJudge(DeadKeyLLM()),
                    base.config)
    report = pipe.run(PLANAR).report
    assert report.status is Status.CHECK_FAILED
    assert "API key" in report.stats.fatal_error
    assert "API key" in to_markdown(report)
