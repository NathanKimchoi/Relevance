"""Models, text helpers, cache, HTTP retries, budget, settings."""

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import pytest
import requests

from checker.cache import DiskCache
from checker.http import NotFound, with_retries
from checker.llm.budget import Budget, BudgetExceeded, CountingLLM
from checker.models import Candidate, Label, Paper, Verdict
from checker.settings import Settings, load_dotenv
from checker.text import (
    arxiv_id_from_link,
    normalise_title,
    parse_arxiv_id,
    parse_doi,
    strip_arxiv_version,
)

# ------------------------------------------------------------------ models


def test_candidate_round_trip():
    c = Candidate("t1", "Every planar graph is 4-colourable.",
                  paper=Paper(title="P", year=1977), retrieved_by=["search:q"], score=0.8)
    assert Candidate.from_dict(json.loads(json.dumps(asdict(c)))) == c


def test_verdict_rejects_unknown_label():
    good = {"candidate_id": "t", "label": "proves", "justification": "j", "quote": "q",
            "confidence": "0.9", "prompt_version": "v1"}
    assert Verdict.from_dict(good).label is Label.PROVES
    with pytest.raises(ValueError):
        Verdict.from_dict({**good, "label": "maybe"})


def test_found_by_citation():
    assert Candidate("a", "x", retrieved_by=["search:q", "citation:W1"]).found_by_citation
    assert not Candidate("a", "x", retrieved_by=["search:q"]).found_by_citation


# ------------------------------------------------------------------ text helpers


@pytest.mark.parametrize("a,b", [
    ("Szemerédi's Theorem -- Part 2", "Szemeredi's theorem: part 2"),
    ("A proof of the Kahn–Kalai conjecture", "A proof of the Kahn-Kalai conjecture"),
    ("Discharging a\n  minimal 5-Chromatic", "discharging a minimal 5 chromatic"),
])
def test_titles_compare_equal(a, b):
    assert normalise_title(a) == normalise_title(b)


@pytest.mark.parametrize("text,expected", [
    ("arXiv:2208.10936", "2208.10936"),
    ("https://arxiv.org/abs/2208.10936v2", "2208.10936"),
    ("2208.10936v3", "2208.10936"),
    ("math/0601001", "math/0601001"),
    ("Every planar map is four colorable", None),
])
def test_parse_arxiv_id(text, expected):
    assert parse_arxiv_id(text) == expected


def test_parse_doi_and_links():
    assert parse_doi("https://doi.org/10.1090/jams/1028") == "10.1090/jams/1028"
    assert parse_doi("doi:10.1090/jams/1028") == "10.1090/jams/1028"
    assert parse_doi("not a doi") is None
    assert arxiv_id_from_link("https://doi.org/10.48550/arxiv.2611.04297") == "2611.04297"
    assert arxiv_id_from_link("https://arxiv.org/pdf/2208.10936.pdf") == "2208.10936"
    assert arxiv_id_from_link("https://doi.org/10.1016/j.dam.2026.11.025") is None
    assert strip_arxiv_version("solv-int/9901001") == "solv-int/9901001"


# ------------------------------------------------------------------ cache


def test_cache_calls_once_and_persists(tmp_path):
    calls = []

    def call():
        calls.append(1)
        return {"answer": 42}

    cache = DiskCache(tmp_path)
    assert cache.fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert cache.fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert DiskCache(tmp_path).fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert len(calls) == 1


def test_cache_key_ignores_contact_email(tmp_path):
    cache = DiskCache(tmp_path)
    cache.fetch("oa", {"params": {"search": "x", "mailto": "a@x.org"}}, lambda: {"r": 1})
    assert cache.get("oa", {"params": {"search": "x", "mailto": "b@y.org"}}) == {"r": 1}
    saved = next(tmp_path.glob("oa-*.json")).read_text()
    assert "a@x.org" not in saved


def test_cache_expiry_per_namespace(tmp_path):
    cache = DiskCache(tmp_path, max_age_days={"openalex": 30})
    cache.set("openalex", {"q": 1}, {"r": 1})
    cache.set("llm", {"q": 1}, {"r": 1})
    old = (datetime.now(UTC) - timedelta(days=31)).isoformat(timespec="seconds")
    for path in tmp_path.glob("*.json"):
        record = json.loads(path.read_text())
        record["saved_at"] = old
        path.write_text(json.dumps(record))
    assert cache.get("openalex", {"q": 1}) is None  # stale citation data is refetched
    assert cache.get("llm", {"q": 1}) == {"r": 1}  # LLM answers don't expire


def test_failed_calls_are_not_cached(tmp_path):
    cache = DiskCache(tmp_path)

    def boom():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        cache.fetch("ns", {"q": 1}, boom)
    assert cache.get("ns", {"q": 1}) is None


# ------------------------------------------------------------------ HTTP retries


class Resp:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}
        self.url = "https://example.org/x"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def sequence(*items):
    it = iter(items)

    def send():
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    return send


def test_retries_server_errors_with_growing_waits():
    waits: list[float] = []
    resp = with_retries(sequence(Resp(503), Resp(529), Resp(200)), sleep=waits.append)
    assert resp.status_code == 200 and waits == [1.0, 2.0]


def test_respects_retry_after():
    waits: list[float] = []
    with_retries(sequence(Resp(429, {"Retry-After": "5"}), Resp(200)), sleep=waits.append)
    assert waits == [5.0]


def test_connection_errors_retried_then_raised():
    assert with_retries(sequence(requests.ConnectionError(), Resp(200)),
                        sleep=lambda s: None).status_code == 200
    with pytest.raises(requests.ConnectionError):
        with_retries(sequence(*[requests.ConnectionError()] * 3), sleep=lambda s: None)


def test_404_is_not_found_and_400_not_retried():
    with pytest.raises(NotFound):
        with_retries(sequence(Resp(404)), sleep=lambda s: None)
    with pytest.raises(requests.HTTPError, match="400"):
        with_retries(sequence(Resp(400)), sleep=lambda s: None)


# ------------------------------------------------------------------ budget and settings


def test_budget_resets_per_run():
    b = Budget(max_calls=2)
    b.charge()
    b.charge()
    with pytest.raises(BudgetExceeded):
        b.charge()
    b.reset()
    b.charge()


def test_counting_llm_counts():
    class Echo:
        model = "echo"

        def complete(self, system, prompt, max_tokens=1024):
            return prompt

    llm = CountingLLM(Echo())
    llm.complete("s", "p")
    llm.complete("s", "p")
    assert llm.calls == 2 and llm.model == "echo"


def test_settings_from_env_and_secret_not_in_repr():
    s = Settings.from_env({"ANTHROPIC_API_KEY": "sk-secret", "CHECKER_MAX_LLM_CALLS": "7",
                           "THEOREM_SEARCH_MODE": "SEARCH"})
    assert s.max_llm_calls == 7 and s.theorem_search_mode == "search"
    assert "sk-secret" not in repr(s)
    assert Settings.from_env({}).theorem_search_mode == "graph"


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nOPENALEX_EMAIL='team@example.org'\nCHECKER_N_QUERIES=9\n")
    monkeypatch.setenv("CHECKER_N_QUERIES", "3")
    load_dotenv(env)
    assert os.environ["OPENALEX_EMAIL"] == "team@example.org"
    assert os.environ["CHECKER_N_QUERIES"] == "3"
    monkeypatch.delenv("OPENALEX_EMAIL")


# ------------------------------------------------------------------ fail fast (review round 2)


class _Resp:
    def __init__(self, code):
        self.status_code, self.headers, self.url = code, {}, "https://svc"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return {}


@pytest.mark.parametrize("code", [401, 403])
def test_bad_key_fails_at_once_without_retrying(code):
    from checker.http import AuthError
    calls = []
    with pytest.raises(AuthError):
        with_retries(lambda: calls.append(1) or _Resp(code), attempts=5, sleep=lambda s: None)
    assert len(calls) == 1


def test_circuit_breaker_stops_calling_a_dead_service(tmp_path, monkeypatch):
    from checker.http import CachedHttpClient, CircuitBreaker, ServiceDown
    calls = []
    monkeypatch.setattr("checker.http.time.sleep", lambda s: None)
    monkeypatch.setattr("checker.http.requests.get",
                        lambda *a, **k: calls.append(1) or _Resp(503))
    client = CachedHttpClient(DiskCache(tmp_path), "ts", attempts=2,
                              breaker=CircuitBreaker(threshold=2, cooldown=60))
    for i in range(2):
        with pytest.raises(requests.HTTPError):
            client.get_json("https://svc", {"q": i})
    with pytest.raises(ServiceDown):
        client.get_json("https://svc", {"q": 99})
    assert len(calls) == 4  # 2 calls x 2 attempts, then nothing more
