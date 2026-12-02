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
