"""Evaluation harness, review tools, web page and JSON API."""

import json
import time

import pytest

from checker.models import (
    Candidate,
    Evidence,
    Label,
    Paper,
    Report,
    RunResult,
    RunStats,
    Status,
    Verdict,
    Work,
)
from checker.settings import Settings
from checker.web.app import create_app
from checker.wiring import build_pipeline
from eval.review import agreement, cohens_kappa, export_rows
from eval.review import main as review_main
from eval.run_eval import (
    aggregate,
    evaluate,
    gold_paper,
    load_items,
    main,
    matches,
    score_item,
    summary_markdown,
    validate_item,
    wilson,
)
from tests.conftest import FIXTURES, PLANAR

# ------------------------------------------------------------------ statistics and loading


def test_wilson_interval():
    lo, hi = wilson(45, 100)
    assert 0.35 < lo < 0.45 < hi < 0.55
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(3, 3)
    assert hi == 1.0 and lo < 0.5  # 3 out of 3 says little


def test_demo_file_only_used_offline():
    assert {i["id"] for i in load_items("dev", offline=True)} >= {"demo-planar"}
    assert all(not i["id"].startswith("demo-") for i in load_items("dev", offline=False))


def test_validation_rejects_ambiguous_or_unidentified_items():
    with pytest.raises(ValueError, match="use 'proved' or 'disproved'"):
        validate_item({"expected_status": "resolved"}, "x")
    with pytest.raises(ValueError, match="needs a paper"):
        validate_item({"expected_status": "proved", "gold": [{"label": "proves"}]}, "x")
    validate_item({"expected_status": "disproved",
                   "gold": [{"paper": {"arxiv_id": "1905.02167"}, "label": "disproves"}]}, "x")


def test_draft_test_set_is_valid_but_marked_unverified():
    items = json.loads((FIXTURES.parent.parent / "eval/drafts/first_test_set.json")
                       .read_text())["items"]
    for item in items:
        validate_item(item, item["id"])
        assert item["needs_verification"] is True


# ------------------------------------------------------------------ matching gold papers


def test_gold_matches_by_arxiv_id_title_or_theorem():
    gold = gold_paper({"paper": {"arxiv_id": "arXiv:2203.17207v2",
                                 "title": "A proof of the Kahn–Kalai conjecture"}})
    assert gold["arxiv_id"] == "2203.17207"
    by_id = Candidate("x", "b", paper=Paper(title="Different title", arxiv_id="2203.17207"))
    by_title = Candidate("y", "b", paper=Paper(title="A proof of the Kahn-Kalai Conjecture"))
    other = Candidate("z", "b", paper=Paper(title="Something else", arxiv_id="1111.11111"))
    assert matches(by_id, gold) and matches(by_title, gold) and not matches(other, gold)
    legacy = gold_paper({"paper_title": "[demo] Map colour theorem", "theorem_id": "t-5ct"})
    assert matches(Candidate("t-5ct", "b"), legacy)


# ------------------------------------------------------------------ scoring


class FakePipeline:
    """Returns a fixed RunResult: the gold paper is 3rd in the judge order, judged 'partial'."""

    def __init__(self, failed=False):
        self.failed = failed

    def run(self, conjecture):
        gold = Candidate("g", "body", paper=Paper("Gold", arxiv_id="2203.17207"),
                         retrieved_by=["citation:W5"])
        others = [Candidate(f"o{i}", "b", paper=Paper(f"O{i}"), retrieved_by=["search:q"])
                  for i in range(2)]
        ranked = [*others, gold]
        judged = [Evidence(gold, Verdict("g", Label.PARTIAL, "", "body", 0.8, "v"))]
        stats = RunStats(failed_sources=["search"] if self.failed else [])
        status = Status.INCOMPLETE if self.failed else Status.PARTIALLY_RESOLVED
        return RunResult(Report(conjecture, status, "s", [], stats), ranked, judged, ranked)


ITEM = {"id": "kk", "statement": "s", "expected_status": "proved", "resolved_on": "2022-03-31",
        "gold": [{"paper": {"arxiv_id": "2203.17207"}, "label": "proves"}]}


def test_score_item_records_rank_path_and_judge_pair():
    row = score_item(FakePipeline(), ITEM, cutoff="2025-01-01")  # type: ignore[arg-type]
    assert row["first_gold_rank"] == 3 and row["paths_found"] == ["citation"]
    assert row["judge_pairs"] == [["proves", "partial"]] and row["group"] == "before_cutoff"
    assert row["status_correct"] is False and row["run_failed"] is False


def test_aggregate_metrics():
    rows = [score_item(FakePipeline(), ITEM, "2025-01-01")]  # type: ignore[arg-type]
    res = aggregate(rows, offline=True)
    assert res["recall_at_k"]["1"]["value"] == 0 and res["recall_at_k"]["5"]["value"] == 1
    assert res["mrr"] == round(1 / 3, 3) and res["recall_by_path"]["citation"]["value"] == 1
    assert res["judge_accuracy"]["value"] == 0 and res["contamination"]["before_cutoff"]["n"] == 1


def test_failed_runs_count_against_status_accuracy():
    """Review round 2: excluding failed runs let outages flatter the score."""
    item = {**ITEM, "expected_status": "no_evidence_found", "gold": []}
    rows = [score_item(FakePipeline(failed=True), item)]  # type: ignore[arg-type]
    res = aggregate(rows, offline=True)
    assert res["runs_incomplete"] == 1 and res["runs_failed"] == 1
    assert res["status_accuracy"]["n"] == 1 and res["status_accuracy"]["value"] == 0
    assert res["status_accuracy_completed"]["n"] == 0
    md = summary_markdown(res)
    assert "(run had failures)" in md and "gold paper missed" not in md  # no gold: not a miss


def test_gold_matched_by_doi_and_credited_when_only_a_lead():
    gold = gold_paper({"paper": {"doi": "https://doi.org/10.4007/annals.2024.199.1.7"}})
    assert matches(Candidate("x", "b", paper=Paper("T", link="https://doi.org/10.4007/"
                                                    "annals.2024.199.1.7")), gold)

    class LeadPipeline(FakePipeline):
        def run(self, conjecture):
            res = super().run(conjecture)
            res.report.leads = [Work("W1", "Unopened", doi="10.4007/annals.2024.199.1.7")]
            res.candidates, res.ranked, res.judged = [], [], []
            return res

    item = {**ITEM, "gold": [{"paper": {"doi": "10.4007/annals.2024.199.1.7"},
                              "label": "proves"}]}
    row = score_item(LeadPipeline(), item)  # type: ignore[arg-type]
    assert row["gold_in_leads"] and row["paths_found"] == ["lead"] and not row["gold_found"]
    res = aggregate([row], offline=True)
    assert res["paper_recall"]["value"] == 0 and res["paper_recall_with_leads"]["value"] == 1


def test_offline_eval_scores_demo_world():
    results = evaluate(load_items("dev", offline=True), build_pipeline(Settings(), offline=True),
                       offline=True)
    assert results["status_accuracy"]["value"] == 1.0 and results["runs_failed"] == 0
    assert results["paper_recall"]["value"] == 1.0 and results["recall_at_k"]["30"]["value"] == 1
    assert results["judge_accuracy"]["n"] >= 2
    assert "Status accuracy (all runs; failures count as wrong): 100%" in summary_markdown(results)


def test_eval_saves_incrementally_and_resumes(tmp_path, monkeypatch):
    import eval.run_eval as run_eval

    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    assert main(["--offline"]) == 0
    (log,) = tmp_path.glob("*.jsonl")
    assert len(log.read_text().splitlines()) == 3
    assert log.with_suffix(".json").exists() and log.with_suffix(".md").exists()
    lines = log.read_text().splitlines()
    log.write_text(lines[0] + "\n")  # pretend the run stopped after one item
    assert main(["--offline", "--resume", str(log)]) == 0
    assert len(log.read_text().splitlines()) == 3
    # Resuming with different settings is refused (it would mix two setups)
    log.write_text(lines[0] + "\n")
    monkeypatch.setenv("CHECKER_JUDGE_PROMPT", "v1")
    assert main(["--offline", "--resume", str(log)]) == 2
    assert main(["--offline", "--resume", str(log), "--force-resume"]) == 0


def test_live_eval_refuses_when_over_cost_limit(monkeypatch, tmp_path, capsys):
    bench = tmp_path / "b.json"
    bench.write_text(json.dumps({"items": [{**ITEM, "split": "dev"}]}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    assert main(["--files", str(bench), "--max-llm-calls", "5", "--no-save"]) == 2
    assert "Above --max-llm-calls=5" in capsys.readouterr().err


def test_eval_reports_benchmark_errors(tmp_path, capsys):
    bench = tmp_path / "b.json"
    bench.write_text(json.dumps({"items": [{**ITEM, "expected_status": "resolved"}]}))
    assert main(["--files", str(bench), "--offline", "--no-save"]) == 2
    assert "ambiguous" in capsys.readouterr().err


# ------------------------------------------------------------------ review tools


def test_cohens_kappa():
    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert cohens_kappa([], []) is None


def test_agreement_and_export(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"items": [{"id": "x", "expected_status": "proved"},
                                       {"id": "y", "expected_status": "disproved"}]}))
    b.write_text(json.dumps({"items": [{"id": "x", "expected_status": "proved"},
                                       {"id": "y", "expected_status": "partially_resolved"}]}))
    result = agreement(a, b)
    assert result["agree"] == 1 and result["disagreements"][0]["id"] == "y"

    results = aggregate([score_item(FakePipeline(), ITEM)], offline=True)  # type: ignore[arg-type]
    assert export_rows(results)[0]["label"] == "partial"
    res_file, out = tmp_path / "r.json", tmp_path / "r.csv"
    res_file.write_text(json.dumps(results))
    assert review_main(["export", str(res_file), "--out", str(out)]) == 0
    assert out.read_text().splitlines()[0].startswith("item_id,theorem_id")


# ------------------------------------------------------------------ web page and API


def wait_for(client, path, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(path)
        if b"Checking" not in resp.data:
            return resp
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_web_job_flow_progress_and_report():
    client = create_app(offline=True).test_client()
    assert b"Conjecture checker" in client.get("/").data
    resp = client.post("/jobs", data={"statement": PLANAR.statement})
    assert resp.status_code == 303 and "/jobs/" in resp.headers["Location"]
    page = wait_for(client, resp.headers["Location"])
    assert b"Appears proved" in page.data and b"PROVES" in page.data
    assert b"Is this verdict right?" in page.data and b"mathjax" in page.data


def test_web_validates_input_and_escapes_html():
    client = create_app(offline=True).test_client()
    assert client.post("/jobs", data={"statement": " "}).status_code == 400
    assert client.post("/jobs", data={"statement": "x" * 2001}).status_code == 400
    assert client.get("/jobs/nope").status_code == 404
    resp = client.post("/jobs", data={"statement": "<script>alert(1)</script> planar"})
    page = wait_for(client, resp.headers["Location"])
    assert b"<script>alert(1)</script>" not in page.data


def test_web_shows_failure_banner():
    from checker.pipeline import Pipeline
    from checker.queries import StatementOnlyQueries
    from tests.test_pipeline import Broken, RejectingJudge

    pipeline = Pipeline(StatementOnlyQueries(), [Broken()], RejectingJudge())
    client = create_app(offline=True, pipeline=pipeline).test_client()
    resp = client.post("/jobs", data={"statement": "anything"})
    page = wait_for(client, resp.headers["Location"])
    assert b"Check failed" in page.data and b"Problems with this check" in page.data


def test_feedback_is_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKER_FEEDBACK_FILE", str(tmp_path / "fb.jsonl"))
    client = create_app(offline=True).test_client()
    resp = client.post("/feedback", data={"theorem_id": "t-4ct", "label": "proves",
                                          "verdict_ok": "no", "conjecture": "c"})
    assert resp.status_code == 200
    record = json.loads((tmp_path / "fb.jsonl").read_text())
    assert record["theorem_id"] == "t-4ct" and record["verdict_ok"] is False


def test_json_api():
    client = create_app(offline=True).test_client()
    assert client.post("/api/check", json={}).status_code == 400
    data = client.post("/api/check", json={"statement": PLANAR.statement}).get_json()
    assert data["status"] == "proved" and data["complete"] is True
    job = client.post("/api/jobs", json={"statement": PLANAR.statement}).get_json()["job"]
    deadline = time.time() + 5
    body = client.get(f"/api/jobs/{job}").get_json()
    while not body["done"] and time.time() < deadline:
        time.sleep(0.05)
        body = client.get(f"/api/jobs/{job}").get_json()
    assert body["report"]["status"] == "proved"
    assert client.get("/api/jobs/missing").status_code == 404


def test_compare_human_labels(tmp_path, capsys):
    import csv

    from eval.review import FIELDS, compare

    rows = [dict.fromkeys(FIELDS, "") | {"item_id": "a", "theorem_id": f"t{i}", "label": j,
                                          "human_label": h}
            for i, (j, h) in enumerate([("proves", "proves"), ("partial", "proves"),
                                        ("unrelated", "unrelated"), ("related", ""),
                                        ("proves", "maybe")])]
    out = compare(rows)
    assert out["reviewed"] == 3 and abs(out["judge_accuracy"] - 2 / 3) < 1e-9
    assert out["disagreements"][0]["theorem_id"] == "t1" and len(out["invalid_rows"]) == 1
    path = tmp_path / "r.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert review_main(["compare", str(path)]) == 0
    assert '"reviewed": 3' in capsys.readouterr().out


def test_web_rejects_bad_json_shapes():
    client = create_app(offline=True).test_client()
    for body in ([1, 2], "text", {"statement": ["a"]}, {"statement": "x", "source": 5}):
        assert client.post("/api/check", json=body).status_code == 400
        assert client.post("/api/jobs", json=body).status_code == 400


def test_web_caps_pending_jobs_and_keeps_unfinished_ones(monkeypatch):
    import threading

    import checker.web.app as web

    gate = threading.Event()

    class Slow:
        def run(self, conjecture, progress=None):
            gate.wait(5)
            return build_pipeline(Settings(), offline=True).run(PLANAR)

    monkeypatch.setattr(web, "MAX_PENDING_JOBS", 3)
    monkeypatch.setattr(web, "MAX_JOBS_KEPT", 1)
    client = create_app(offline=True, pipeline=Slow()).test_client()  # type: ignore[arg-type]
    ids = [client.post("/api/jobs", json={"statement": f"s{i}"}).get_json()["job"]
           for i in range(3)]
    assert client.post("/api/jobs", json={"statement": "s4"}).status_code == 503
    assert client.post("/jobs", data={"statement": "s5"}).status_code == 503
    assert all(client.get(f"/api/jobs/{i}").status_code == 200 for i in ids)  # none pruned
    gate.set()


def test_feedback_rejects_empty_or_bad_records(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKER_FEEDBACK_FILE", str(tmp_path / "fb.jsonl"))
    client = create_app(offline=True).test_client()
    assert client.post("/feedback", data={}).status_code == 400
    assert client.post("/feedback", data={"theorem_id": "t", "label": "maybe",
                                          "verdict_ok": "no"}).status_code == 400
    assert not (tmp_path / "fb.jsonl").exists()


def test_eval_time_limit_and_max_candidates(tmp_path, monkeypatch, capsys):
    import eval.run_eval as run_eval

    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    assert main(["--offline", "--max-minutes", "0.0000001", "--max-candidates", "5"]) == 0
    (summary,) = tmp_path.glob("*.json")
    assert json.loads(summary.read_text())["n_conjectures"] < 3  # stopped early
    assert "Time limit reached" in capsys.readouterr().err
    assert main(["--offline", "--max-candidates", "0", "--no-save"]) == 2
