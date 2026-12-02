import json

from checker.cli import main
from checker.config import build_pipeline
from checker.models import Candidate, Conjecture, Evidence, Label, Status, Verdict
from checker.pipeline import PipelineConfig, decide_status, merge_candidates
from checker.report import to_markdown

PLANAR = Conjecture("Every planar graph can be properly colored with four colors.")
GOLDBACH = Conjecture(
    "Every even integer greater than 2 is the sum of two primes.",
    source="[demo] Letter on sums of primes",
)
UNKNOWN = Conjecture("Every widget is a gadget.")


def ev(label, conf):
    c = Candidate("t", "body")
    return Evidence(c, Verdict("t", label, "j", "q", conf, "v1"))


def test_merge_keeps_best_score_and_all_paths():
    merged = merge_candidates([
        Candidate("a", "x", score=0.2, retrieved_by=["search:1"]),
        Candidate("a", "x", score=0.6, retrieved_by=["citation:W"]),
        Candidate("b", "y", score=0.1, retrieved_by=["search:1"]),
    ])
    a = next(c for c in merged if c.theorem_id == "a")
    assert len(merged) == 2 and a.score == 0.6 and a.retrieved_by == ["search:1", "citation:W"]


def test_status_rules():
    cfg = PipelineConfig()
    assert decide_status([ev(Label.PROVES, 0.9)], cfg)[0] is Status.RESOLVED
    assert decide_status([ev(Label.PROVES, 0.6)], cfg)[0] is Status.PARTIALLY_RESOLVED
    assert decide_status([ev(Label.PARTIAL, 0.8)], cfg)[0] is Status.PARTIALLY_RESOLVED
    assert decide_status([ev(Label.PARTIAL, 0.3)], cfg)[0] is Status.NO_EVIDENCE
    assert decide_status([], cfg)[0] is Status.NO_EVIDENCE
    status, summary = decide_status([ev(Label.PROVES, 0.9), ev(Label.DISPROVES, 0.9)], cfg)
    assert status is Status.RESOLVED and "Conflicting" in summary


def test_end_to_end_resolved_offline():
    report = build_pipeline(offline=True).run(PLANAR)
    assert report.status is Status.RESOLVED
    assert report.evidence[0].candidate.theorem_id == "t-4ct"
    assert report.evidence[0].verdict.quote in report.evidence[0].candidate.body


def test_end_to_end_partial_via_citations_offline():
    report = build_pipeline(offline=True).run(GOLDBACH)
    assert report.status is Status.PARTIALLY_RESOLVED
    chen = next(e for e in report.evidence if e.candidate.theorem_id == "t-chen")
    assert any(t.startswith("citation:") for t in chen.candidate.retrieved_by)


def test_end_to_end_no_evidence_offline():
    report = build_pipeline(offline=True).run(UNKNOWN)
    assert report.status is Status.NO_EVIDENCE
    assert "does not mean the conjecture is open" in report.summary


def test_judge_budget_respected():
    report = build_pipeline(offline=True, config=PipelineConfig(max_candidates=1)).run(PLANAR)
    assert report.stats.candidates_judged <= 1
    assert report.stats.llm_calls <= 2


def test_markdown_report_contains_evidence():
    md = to_markdown(build_pipeline(offline=True).run(PLANAR))
    assert "## Status: Likely resolved" in md and "PROVES" in md and "Key phrase" in md


def test_cli_check_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["check", PLANAR.statement, "--offline", "--json", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["status"] == "resolved"


def test_cli_refuses_over_budget(monkeypatch):
    monkeypatch.setenv("CHECKER_MAX_LLM_CALLS", "5")
    assert main(["check", PLANAR.statement, "--offline", "--max-candidates", "30"]) == 2
