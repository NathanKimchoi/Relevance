"""Dependency expansion, citation-path leads and partial failures, LLM client parsing."""

import pytest
import requests

from checker.cache import DiskCache
from checker.llm.budget import Budget, BudgetExceeded
from checker.llm.client import AnthropicClient, OpenAIClient
from checker.models import Candidate, Conjecture, PaperRef, Work
from checker.retrieval.citations import CitationRetriever
from checker.retrieval.dependencies import DependencyExpander
from checker.sources.openalex import work_from_record
from checker.sources.theorem_search import TheoremSearchIndex
from tests.conftest import RoutedHttp

# ------------------------------------------------------------------ dependency expansion


def test_theorem_search_neighbours_reads_both_shapes_and_skips_formal():
    http = RoutedHttp({"/graph/statement/": {"statement": {}, "neighbors": [
        {"statement_id": "n1", "body": "A lemma used by the theorem.", "kind": "lemma"},
        {"statement": {"statement_id": "n2", "body": "Another linked result."}},
        {"statement_id": "lean", "body": "theorem x : True", "formality": "formal"},
    ]}})
    found = TheoremSearchIndex(http, "https://x").neighbours("s1", "dependency:s1")
    assert [c.theorem_id for c in found] == ["n1", "n2"]
    assert http.requests[0][2] == {"direction": "both", "formality": "informal"}


class Graph:
    def __init__(self, fail_for=()):
        self.fail_for = set(fail_for)

    def neighbours(self, statement_id, retrieved_by):
        if statement_id in self.fail_for:
            raise requests.HTTPError("503")
        return [Candidate(f"{statement_id}-dep", "Linked statement.", retrieved_by=[retrieved_by]),
                Candidate("already-found", "Duplicate.", retrieved_by=[retrieved_by])]


def test_dependency_expander_adds_new_neighbours_of_top_search_hits():
    found = [Candidate("a", "x", score=0.9, retrieved_by=["search:q"]),
             Candidate("b", "x", score=0.5, retrieved_by=["search:q"]),
             Candidate("already-found", "x", score=0.1, retrieved_by=["search:q"]),
             Candidate("c", "x", retrieved_by=["citation:W"])]
    result = DependencyExpander(Graph(fail_for={"b"}), top_n=2).expand(Conjecture("c"), found)
    assert [c.theorem_id for c in result.candidates] == ["a-dep"]
    assert result.candidates[0].score == pytest.approx(0.81)
    assert result.candidates[0].found_by_search  # dependency tags count as search-side
    assert len(result.errors) == 1 and not result.failed


def test_expander_is_wired_only_when_enabled():
    from checker.settings import Settings
    from checker.wiring import build_pipeline

    assert build_pipeline(Settings(), offline=True).expanders == []
    on = build_pipeline(Settings(expand_dependencies=True), offline=True)
    assert [e.name for e in on.expanders] == ["dependencies"]


# ------------------------------------------------------------------ citation path


class Citations:
    def __init__(self, citing, fail=False):
        self.citing = citing
        self.fail = fail

    def find_work(self, source):
        if self.fail:
            raise requests.ConnectionError("down")
        return Work("W0", "Source")

    def citing_works(self, work, limit, order):
        return self.citing[:limit], len(self.citing)


class Index:
    name = "idx"

    def search(self, query, n_results=10):
        return []

    def find_papers(self, title, limit=3):
        if title == "Broken paper":
            raise requests.HTTPError("500")
        if title == "On arXiv":
            return [PaperRef("P1", "On arXiv")]
        return []

    def statements_of(self, paper_id, retrieved_by):
        return [Candidate("P1-1", "A statement.", retrieved_by=[retrieved_by])]


def test_unmatched_and_broken_citing_papers_become_leads():
    citing = [Work("W1", "On arXiv"), Work("W2", "Journal only", cited_by_count=50),
              Work("W3", "Broken paper")]
    result = CitationRetriever(Citations(citing), Index()).retrieve(
        Conjecture("c", source="s"), [])
    assert [c.theorem_id for c in result.candidates] == ["P1-1"]
    assert [w.id for w in result.leads] == ["W2", "W3"]
    assert len(result.errors) == 1 and not result.failed


def test_source_lookup_failure_marks_citation_path_failed():
    result = CitationRetriever(Citations([], fail=True), Index()).retrieve(
        Conjecture("c", source="s"), [])
    assert result.failed and "looking up the source paper failed" in result.errors[0]


def test_openalex_venue_and_work_link():
    w = work_from_record({"id": "W", "doi": "https://doi.org/10.1090/jams/1028",
                          "primary_location": {"source": {"display_name": "JAMS"}}})
    assert w.venue == "JAMS" and w.link == "https://doi.org/10.1090/jams/1028"
    assert Work("W", "t", arxiv_id="2203.17207").link == "https://arxiv.org/abs/2203.17207"
    assert Work("W", "t").link is None


# ------------------------------------------------------------------ LLM clients


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.headers = {}
        self.url = "https://api.example"

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_anthropic_request_and_parsing(tmp_path, monkeypatch):
    sent: dict = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return FakeResponse(200, {"content": [{"type": "text", "text": "Hello "},
                                              {"type": "tool_use", "id": "x"},
                                              {"type": "text", "text": "world"}]})

    monkeypatch.setattr(requests, "post", post)
    llm = AnthropicClient(api_key="k", model="m", cache=DiskCache(tmp_path), budget=Budget(5))
    assert llm.complete("sys", "hi", 50) == "Hello world"
    assert sent["url"].endswith("/v1/messages") and sent["headers"]["x-api-key"] == "k"
    assert sent["body"]["system"] == "sys" and sent["body"]["temperature"] == 0
    assert llm.complete("sys", "hi", 50) == "Hello world"  # cached: no second charge
    assert llm.budget.calls == 1


def test_openai_parsing_and_budget(tmp_path, monkeypatch):
    def post(url, headers, json, timeout):
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(requests, "post", post)
    llm = OpenAIClient(api_key="k", model="m", cache=DiskCache(tmp_path), budget=Budget(1))
    assert llm.complete("s", "p1") == "ok"
    with pytest.raises(BudgetExceeded):
        llm.complete("s", "p2")


def test_llm_overload_is_retried(tmp_path, monkeypatch):
    replies = iter([FakeResponse(529, {}), FakeResponse(200, {"content": [
        {"type": "text", "text": "fine"}]})])
    monkeypatch.setattr(requests, "post", lambda *a, **k: next(replies))
    monkeypatch.setattr("checker.http.time.sleep", lambda s: None)
    llm = AnthropicClient(api_key="k", model="m", cache=DiskCache(tmp_path), budget=Budget(5))
    assert llm.complete("s", "p") == "fine"


# ------------------------------------------------------------------ CLI: index build


def test_index_build_on_empty_or_missing_folder(tmp_path, capsys):
    from checker.cli import main

    assert main(["index", "build", str(tmp_path), "--out", str(tmp_path / "i.json")]) == 1
    assert not (tmp_path / "i.json").exists()
    assert main(["index", "build", str(tmp_path / "nope"), "--out", "x.json"]) == 2
