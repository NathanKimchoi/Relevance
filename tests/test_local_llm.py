"""The local-model client (Ollama, LM Studio, llama.cpp...) with a fake server."""

import pytest
import requests

from checker.cache import DiskCache
from checker.judge.judge import parse_verdict
from checker.llm.budget import Budget
from checker.llm.client import LocalClient, strip_thinking
from checker.settings import Settings
from checker.wiring import build_pipeline


class FakeServer:
    def __init__(self, content):
        self.content, self.sent = content, []

    def post(self, url, json=None, timeout=None, **kw):
        self.sent.append((url, json))
        resp = requests.Response()
        resp.status_code = 200
        resp._content = requests.compat.json.dumps(
            {"choices": [{"message": {"content": self.content}}]}).encode()
        return resp


def client(tmp_path, thinking=False):
    return LocalClient(base_url="http://localhost:11434/v1/", model="qwen3:8b",
                       thinking=thinking, cache=DiskCache(tmp_path), budget=Budget(10))


def test_strip_thinking():
    assert strip_thinking('<think>a {b} c</think>\n{"x": 1}') == '{"x": 1}'
    assert strip_thinking('<think>cut off {"x"') == ""
    assert strip_thinking('{"x": 1}') == '{"x": 1}'


def test_local_client_no_think_by_default(tmp_path, monkeypatch):
    server = FakeServer("<think>\n\n</think>\n\nanswer")
    monkeypatch.setattr("checker.llm.client.requests.post", server.post)
    assert client(tmp_path).complete("sys", "question") == "answer"
    url, body = server.sent[0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert body["model"] == "qwen3:8b" and body["messages"][1]["content"].endswith("/no_think")
    assert body["temperature"] == 0


def test_local_client_thinking_mode_gets_room_and_is_cached(tmp_path, monkeypatch):
    server = FakeServer("<think>Is it {proved}? Yes.</think>ok")
    monkeypatch.setattr("checker.llm.client.requests.post", server.post)
    llm = client(tmp_path, thinking=True)
    assert llm.complete("s", "q", max_tokens=300) == "ok"
    assert llm.complete("s", "q", max_tokens=300) == "ok"  # cached: no second call
    assert len(server.sent) == 1 and server.sent[0][1]["max_tokens"] == 4096
    assert "/no_think" not in server.sent[0][1]["messages"][1]["content"]


def test_judge_parses_qwen_style_answer_with_thinking():
    raw = strip_thinking('<think>The theorem {says} X.</think>\n```json\n{"label": "proves", '
                         '"justification": "same statement", "quote": "Every planar graph is '
                         '4-colourable", "confidence": 0.9}\n```')
    from checker.models import Candidate
    verdict = parse_verdict(raw, Candidate("t", "Every planar graph is 4-colourable."), "v2")
    assert verdict.label.value == "proves"


def test_local_server_not_running_gives_clear_check_failed(tmp_path, monkeypatch):
    from checker.judge.judge import LLMJudge
    from checker.models import Status
    from checker.pipeline import Pipeline
    from checker.queries import LLMQueryGenerator
    from tests.conftest import PLANAR

    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("checker.llm.client.requests.post", refuse)
    monkeypatch.setattr("checker.http.time.sleep", lambda s: None)
    llm = client(tmp_path)
    base = build_pipeline(Settings(), offline=True)  # demo retrieval, real local client
    pipe = Pipeline(LLMQueryGenerator(llm), base.retrievers, LLMJudge(llm), base.config)
    report = pipe.run(PLANAR).report
    assert report.status is Status.CHECK_FAILED
    assert "ollama serve" in report.stats.fatal_error
    assert len(calls) <= 2  # gave up at once instead of trying every candidate


def test_local_is_the_provider_in_settings():
    s = Settings.from_env({"CHECKER_LLM_PROVIDER": "local", "LOCAL_LLM_MODEL": "qwen3-8b",
                           "LOCAL_LLM_URL": "http://localhost:1234/v1", "LOCAL_LLM_THINKING": "1"})
    assert (s.llm_provider, s.local_model, s.local_thinking) == ("local", "qwen3-8b", True)


def test_unknown_provider_message():
    with pytest.raises(RuntimeError, match="local"):
        build_pipeline(Settings(llm_provider="qwen"))


# ------------------------------------------------------------------ JSON mode, raw replies


class RejectingServer(FakeServer):
    """Refuses JSON mode with a 400, like a server that doesn't support it."""

    def post(self, url, json=None, timeout=None, **kw):
        if "response_format" in json:
            self.sent.append((url, json))
            resp = requests.Response()
            resp.status_code, resp._content, resp.url = 400, b"{}", url
            return resp
        return super().post(url, json=json, timeout=timeout)


def test_judge_uses_json_mode_on_local_model(tmp_path, monkeypatch):
    server = FakeServer('{"label": "unrelated", "justification": "j", "quote": "", '
                        '"confidence": 0.9}')
    monkeypatch.setattr("checker.llm.client.requests.post", server.post)
    from checker.judge.judge import LLMJudge
    from checker.llm.budget import CountingLLM
    from checker.models import Candidate
    from tests.conftest import PLANAR

    LLMJudge(CountingLLM(client(tmp_path))).judge(PLANAR, Candidate("t", "Some theorem."))
    assert server.sent[0][1]["response_format"] == {"type": "json_object"}


def test_no_json_mode_when_thinking_or_for_plain_calls(tmp_path, monkeypatch):
    server = FakeServer("ok")
    monkeypatch.setattr("checker.llm.client.requests.post", server.post)
    client(tmp_path / "a", thinking=True).complete_json("s", "q")
    client(tmp_path / "b").complete("s", "q")
    assert all("response_format" not in body for _, body in server.sent)


def test_json_mode_refused_falls_back_and_remembers(tmp_path, monkeypatch):
    server = RejectingServer("plain")
    monkeypatch.setattr("checker.llm.client.requests.post", server.post)
    monkeypatch.setattr("checker.http.time.sleep", lambda s: None)
    llm = client(tmp_path)
    assert llm.complete_json("s", "q1") == "plain"
    assert llm.json_supported is False
    assert llm.complete_json("s", "q2") == "plain"
    assert sum("response_format" in b for _, b in server.sent) == 1  # asked once only


def test_rejected_replies_are_kept_for_debugging():
    from checker.judge.judge import LLMJudge
    from checker.pipeline import Pipeline
    from tests.conftest import PLANAR

    class Garbled:
        model = "fake"

        def complete(self, system, prompt, max_tokens=1024):
            return "I think it proves it! {not json"

    base = build_pipeline(Settings(), offline=True)
    pipe = Pipeline(base.queries, base.retrievers, LLMJudge(Garbled()), base.config)
    stats = pipe.run(PLANAR).report.stats
    assert stats.rejected_verdicts > 0
    first = stats.rejected_replies[0]
    assert first["reply"].startswith("I think it proves")
    assert first["theorem_id"] and first["reason"]


def test_morning_report(tmp_path):
    import json

    from eval.morning import main as morning_main

    row = {"id": "four-colour", "got_status": "proved", "status_correct": True, "has_gold": True,
           "gold_found": True, "seconds": 300, "rejected_verdicts": 2, "candidates_judged": 28,
           "rejected_replies": [{"theorem_id": "t1", "reason": "quote not found: 'abc'",
                                 "reply": "{\"label\": \"proves\", \"quote\": \"abc\"}"},
                                {"theorem_id": "t2", "reason": "quote not found: 'xyz'",
                                 "reply": ""}]}
    (tmp_path / "pass1_nothink.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (tmp_path / "pass1_nothink.md").write_text("# Evaluation\n- Status accuracy: 100%\n",
                                                encoding="utf-8")
    test_set = tmp_path / "set.json"
    test_set.write_text(json.dumps({"items": [
        {"id": "four-colour", "expected_status": "proved"},
        {"id": "kahn-kalai", "expected_status": "proved"}]}), encoding="utf-8")
    assert morning_main([str(tmp_path), "--test-set", str(test_set), "--model", "qwen3:8b"]) == 0
    md = (tmp_path / "MORNING.md").read_text(encoding="utf-8")
    assert ("| four-colour | proved | proved (right) | yes | 2 / 28 | 5.0 | not run |"
            in md)
    assert "| kahn-kalai | proved | not run |" in md
    assert "2 × quote not found: …" in md and "(empty reply)" in md
    assert "Status accuracy: 100%" in md
