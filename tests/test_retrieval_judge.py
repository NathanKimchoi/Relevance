"""Retrievers, merging, query generation, judge and gate."""

import json

import pytest

from checker.judge.gate import relevance_gate
from checker.judge.judge import JudgeError, LLMJudge, load_prompt, parse_verdict, quote_is_verbatim
from checker.models import Candidate, Conjecture, Label, PaperRef, Work
from checker.offline import FakeHttp, FakeLLM
from checker.queries import LLMQueryGenerator, StatementOnlyQueries, parse_json_list
from checker.retrieval.citations import CitationRetriever
from checker.retrieval.merge import merge_candidates
from checker.retrieval.search import SearchRetriever
from checker.sources.openalex import OpenAlexCitations
from checker.sources.theorem_search import TheoremSearchIndex
from tests.conftest import GOLDBACH, PLANAR

# ------------------------------------------------------------------ retrievers


def test_search_retriever_runs_every_query():
    http = FakeHttp()
    result = SearchRetriever(TheoremSearchIndex(http, "https://x"), 3).retrieve(
        PLANAR, ["planar four colors", "planar five colors"])
    assert sum(1 for _, u, _ in http.requests if u.endswith("/graph/embedding")) == 2
    assert result.candidates and "2 queries" in result.notes[0]


def test_citation_retriever_end_to_end_on_demo_world():
    http = FakeHttp()
    index = TheoremSearchIndex(http, "https://x")
    result = CitationRetriever(OpenAlexCitations(http, ""), index).retrieve(GOLDBACH, [])
    assert {"t-chen", "t-vino"} <= {c.theorem_id for c in result.candidates}
    assert all(c.found_by_citation for c in result.candidates)


class StubCitations:
    """CitationSource with fixed answers, recording the orders asked for."""

    def __init__(self, most_cited, newest, total):
        self.lists = {"most_cited": most_cited, "newest": newest}
        self.total = total
        self.orders = []

    def find_work(self, source):
        return Work(id="W0", title="Source")

    def citing_works(self, work, limit, order):
        self.orders.append(order)
        return self.lists[order][:limit], self.total


class StubIndex:
    name = "stub"

    def __init__(self, papers):
        self.papers = papers  # title -> PaperRef

    def search(self, query, n_results=10):
        return []

    def find_papers(self, title, limit=3):
        return list(self.papers.values())

    def statements_of(self, paper_id, retrieved_by):
        return [Candidate(f"{paper_id}-s1", "A statement.", retrieved_by=[retrieved_by])]


def test_citation_retriever_takes_most_cited_and_newest_and_dedupes():
    a, b, c = (Work(f"W{i}", f"T{i}") for i in range(3))
    citations = StubCitations(most_cited=[a, b], newest=[b, c], total=125)
    index = StubIndex({"T1": PaperRef("P1", "T1")})
    result = CitationRetriever(citations, index, max_citing_papers=4).retrieve(
        Conjecture("c", source="x"), [])
    assert citations.orders == ["most_cited", "newest"]
    assert "125 papers cite it; checked 3" in result.notes[0]


def test_citation_retriever_matches_by_arxiv_id_when_titles_differ():
    work = Work("W9", "Journal version title", arxiv_id="2208.10936")
    citations = StubCitations([work], [], 1)
    index = StubIndex({"x": PaperRef("P1", "arXiv version title", arxiv_id="2208.10936")})
    result = CitationRetriever(citations, index).retrieve(Conjecture("c", source="x"), [])
    assert [c.theorem_id for c in result.candidates] == ["P1-s1"]
    assert result.candidates[0].retrieved_by == ["citation:W9"]


def test_citation_retriever_without_source():
    result = CitationRetriever(StubCitations([], [], 0), StubIndex({})).retrieve(PLANAR, [])
    assert result.candidates == [] and "skipped" in result.notes[0]


def test_merge_keeps_best_score_all_paths_and_does_not_mutate_inputs():
    a1 = Candidate("a", "x", score=0.2, retrieved_by=["search:1"])
    a2 = Candidate("a", "x", score=0.6, retrieved_by=["citation:W"])
    merged = merge_candidates([a1, a2, Candidate("b", "y")])
    a = next(c for c in merged if c.theorem_id == "a")
    assert len(merged) == 2 and a.score == 0.6
    assert a.retrieved_by == ["search:1", "citation:W"]
    assert a1.retrieved_by == ["search:1"] and a1.score == 0.2


# ------------------------------------------------------------------ queries


def test_query_generator_statement_first_dedupes_and_caps():
    qs = LLMQueryGenerator(FakeLLM(), n=1).generate(PLANAR)
    assert qs[0] == PLANAR.statement and len(qs) == 2
    assert StatementOnlyQueries().generate(PLANAR) == [PLANAR.statement]


def test_parse_json_list():
    assert parse_json_list('Sure!\n["a", "b", 3, ""]\nDone') == ["a", "b"]
    assert parse_json_list("no list") == [] and parse_json_list("[not json") == []


# ------------------------------------------------------------------ judge

BODY = "Every loopless planar graph admits a proper vertex coloring with at most four colors."
CAND = Candidate(theorem_id="t-4ct", body=BODY)


def answer(**kw):
    return json.dumps({"label": "proves", "justification": "j",
                       "quote": "at most four colors", "confidence": 0.9, **kw})


def test_prompt_v1_loads_and_includes_candidate():
    prompt = load_prompt("v1")
    assert prompt.version == "v1" and "mathematician" in prompt.system
    text = LLMJudge(FakeLLM()).build_prompt(Conjecture("C"), CAND)
    assert "Candidate ID: t-4ct" in text and BODY in text


def test_prompt_formatting_survives_braces_in_theorem_text():
    c = Candidate("t", "The set {x : x > 0} is open {conjecture}.")
    assert "{conjecture}" in LLMJudge(FakeLLM()).build_prompt(Conjecture("C"), c)


def test_valid_verdict_and_clamping():
    v = parse_verdict("Here: " + answer(confidence=7), CAND, "v1")
    assert v.label is Label.PROVES and v.confidence == 1.0


@pytest.mark.parametrize("bad", [
    "no json", answer(label="maybe"), answer(confidence="high"),
    answer(quote="at most 4 colours"), answer(quote=""), "[1, 2]", "{not json}",
])
def test_bad_outputs_rejected(bad):
    with pytest.raises(JudgeError):
        parse_verdict(bad, CAND, "v1")


def test_quote_rules():
    assert quote_is_verbatim("proper   vertex\ncoloring", BODY)
    assert parse_verdict(answer(label="unrelated", quote=""), CAND, "v1").label is Label.UNRELATED


# ------------------------------------------------------------------ gate


def test_gate_citations_first_then_score_and_min_score():
    cs = [
        Candidate("a", "x", score=0.9, retrieved_by=["search:q"]),
        Candidate("b", "x", score=0.0, retrieved_by=["citation:W1"]),
        Candidate("c", "x", score=0.5, retrieved_by=["search:q"]),
        Candidate("d", "x", score=0.05, retrieved_by=["search:q"]),
    ]
    kept, skipped = relevance_gate(cs, max_candidates=2, min_score=0.1)
    assert [c.theorem_id for c in kept] == ["b", "a"] and skipped == 2
