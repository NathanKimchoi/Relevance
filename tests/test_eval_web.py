"""Evaluation harness and web page."""

from checker.models import (
    Candidate,
    Evidence,
    Label,
    Report,
    RunResult,
    RunStats,
    Status,
    Verdict,
)
from checker.settings import Settings
from checker.web.app import create_app
from checker.wiring import build_pipeline
from eval.run_eval import Tally, evaluate, load_items, main, score_item, summary_markdown, wilson
from tests.conftest import PLANAR


def test_wilson_interval():
    lo, hi = wilson(45, 100)
    assert 0.35 < lo < 0.45 < hi < 0.55
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(3, 3)
    assert hi == 1.0 and lo < 0.5  # 3 out of 3 says little


def test_demo_file_only_used_offline():
    assert {i["id"] for i in load_items("dev", offline=True)} >= {"demo-planar"}
    assert all(not i["id"].startswith("demo-") for i in load_items("dev", offline=False))


def test_offline_eval_scores_demo_world():
    results = evaluate(load_items("dev", offline=True), build_pipeline(Settings(), offline=True),
                       offline=True)
    assert results["status_accuracy"]["value"] == 1.0
    assert results["retrieval_recall"]["value"] == 1.0
    assert results["judge_accuracy"]["n"] >= 2
    assert "Status accuracy: 100%" in summary_markdown(results)


def test_gold_retrieved_but_not_judged_is_not_counted_as_a_judge_error():
    class FakePipeline:
        def run(self, conjecture):
            cands = [Candidate("gold-1", "x"), Candidate("other", "y")]
            judged = [Evidence(cands[1], Verdict("other", Label.UNRELATED, "", "", 0.9, "v"))]
            report = Report(conjecture, Status.NO_EVIDENCE, "s", [], RunStats())
            return RunResult(report, cands, judged)

    tally = Tally()
    item = {"id": "x", "statement": "s", "expected_status": "resolved",
            "gold": [{"theorem_id": "gold-1", "label": "proves"}]}
    row = score_item(FakePipeline(), item, tally)  # type: ignore[arg-type]
    assert tally.judge_n == 0 and tally.gold_retrieved_not_judged == 1
    assert row["gold_retrieved"] is True and row["status_correct"] is False


def test_live_eval_refuses_when_over_cost_limit(monkeypatch, tmp_path, capsys):
    bench = tmp_path / "b.json"
    bench.write_text('{"items": [{"id": "a", "split": "dev", "statement": "s",'
                     ' "expected_status": "resolved", "gold": []}]}')
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    assert main(["--files", str(bench), "--max-llm-calls", "5", "--no-save"]) == 2
    assert "Above --max-llm-calls=5" in capsys.readouterr().err


def test_web_page_renders_report_and_validates_input():
    client = create_app(offline=True).test_client()
    assert b"Conjecture checker" in client.get("/").data
    resp = client.post("/check", data={"statement": PLANAR.statement})
    assert resp.status_code == 200 and b"Likely resolved" in resp.data and b"PROVES" in resp.data
    assert client.post("/check", data={"statement": " "}).status_code == 400
    assert client.post("/check", data={"statement": "x" * 2001}).status_code == 400


def test_web_page_escapes_html():
    client = create_app(offline=True).test_client()
    resp = client.post("/check", data={"statement": "<script>alert(1)</script> planar"})
    assert b"<script>alert(1)</script>" not in resp.data
