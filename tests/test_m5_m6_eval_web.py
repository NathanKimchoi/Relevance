from checker.web.app import create_app
from eval.run_eval import evaluate, load_items, summary_markdown, wilson


def test_wilson_interval():
    lo, hi = wilson(45, 100)
    assert 0.35 < lo < 0.45 < hi < 0.55
    assert wilson(0, 0) == (0.0, 0.0)


def test_demo_file_only_used_offline():
    assert {i["id"] for i in load_items("dev", offline=True)} >= {"demo-planar"}
    assert all(not i["id"].startswith("demo-") for i in load_items("dev", offline=False))


def test_offline_eval_scores_demo_world():
    results = evaluate(load_items("dev", offline=True), offline=True)
    assert results["status_accuracy"]["value"] == 1.0
    assert results["retrieval_recall"]["value"] == 1.0
    assert results["judge_accuracy"]["n"] >= 2
    assert "Status accuracy: 100%" in summary_markdown(results)


def test_web_page_renders_report():
    client = create_app(offline=True).test_client()
    assert b"Conjecture checker" in client.get("/").data
    resp = client.post("/check", data={
        "statement": "Every planar graph can be properly colored with four colors.",
    })
    assert resp.status_code == 200
    assert b"Likely resolved" in resp.data and b"PROVES" in resp.data


def test_web_rejects_empty():
    client = create_app(offline=True).test_client()
    assert client.post("/check", data={"statement": " "}).status_code == 400
