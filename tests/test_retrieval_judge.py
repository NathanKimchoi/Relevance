"""Retrievers, merging, query generation, judge and gate."""

import json

import pytest
import requests

from checker.judge.gate import GateConfig, relevance_gate
from checker.judge.judge import JudgeError, LLMJudge, load_prompt, parse_verdict, quote_is_verbatim
from checker.models import Candidate, Conjecture, Label, Paper, PaperRef, Work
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


def test_prompts_load_and_v2_is_default():
    assert load_prompt("v1").version == "v1"
    judge = LLMJudge(FakeLLM())
    assert judge.prompt.version == "v2"
    text = judge.build_prompt(Conjecture("C"), CAND)
    assert "Candidate ID: t-4ct" in text and BODY in text and "write every backslash" in text


def test_prompt_formatting_survives_braces_in_theorem_text():
    c = Candidate("t", "The set {x : x > 0} is open {conjecture}.")
    assert "{conjecture}" in LLMJudge(FakeLLM()).build_prompt(Conjecture("C"), c)


def test_valid_verdict_and_clamping():
    v = parse_verdict("Here: " + answer(confidence=7), CAND, "v1")
    assert v.label is Label.PROVES and v.confidence == 1.0


def test_trailing_text_after_json_is_ignored():
    v = parse_verdict(answer() + "\nNote: I am fairly sure. {extra}", CAND, "v1")
    assert v.label is Label.PROVES


def test_raw_latex_backslashes_are_tolerated():
    body = r"For all $n \geq 1$ we have $\binom{2n}{n} \leq 4^n$ and $\nu(G) \leq 2$."
    cand = Candidate("t", body)
    raw = ('{"label": "partial", "justification": "bound", '
           r'"quote": "$\binom{2n}{n} \leq 4^n$ and $\nu(G) \leq 2$", "confidence": 0.7}')
    assert parse_verdict(raw, cand, "v2").quote == r"$\binom{2n}{n} \leq 4^n$ and $\nu(G) \leq 2$"
    escaped = json.dumps({"label": "partial", "justification": "b",
                          "quote": r"$\binom{2n}{n} \leq 4^n$", "confidence": 0.7})
    assert parse_verdict(escaped, cand, "v2").label is Label.PARTIAL


@pytest.mark.parametrize("bad", [
    "no json", answer(label="maybe"), answer(confidence="high"),
    answer(quote="at most 4 colours"), answer(quote=""), "[1, 2]", "{not json}",
    answer(quote="Every"), answer(quote="four colors"),
])
def test_bad_outputs_rejected(bad):
    with pytest.raises(JudgeError):
        parse_verdict(bad, CAND, "v1")


def test_short_quote_allowed_when_it_is_the_whole_theorem():
    short = Candidate("s", "$G$ is 4-colourable")
    assert parse_verdict(answer(quote="$G$ is 4-colourable"), short, "v").label is Label.PROVES
    assert quote_is_verbatim("proper   vertex\ncoloring", BODY)
    assert parse_verdict(answer(label="unrelated", quote=""), CAND, "v1").label is Label.UNRELATED


# ------------------------------------------------------------------ gate

GATE = GateConfig(max_candidates=30, per_paper_cap=3)


def _citing(paper, n, words="lemma about something else"):
    return [Candidate(f"{paper}-{i}", f"Statement {i}: {words}.", score=0.0,
                      retrieved_by=[f"citation:{paper}"]) for i in range(n)]


def test_gate_no_longer_starves_search_or_late_citing_papers():
    """Reviewer's case: 5 citing papers x 12 statements + 10 strong search hits. The resolving
    statement is in the 5th citing paper. Before the fix, papers 1-3 filled all 30 slots."""
    conjecture = ("threshold of every monotone property is within a log factor of "
                  "expectation threshold")
    cands = []
    for p in range(1, 5):
        cands += _citing(f"W{p}", 12)
    cands += _citing("W5", 11)
    cands.append(Candidate("W5-key", "The threshold of every monotone property is at most "
                           "K times its expectation threshold times a log factor.",
                           retrieved_by=["citation:W5"]))
    cands += [Candidate(f"s{i}", f"Search result {i}.", score=0.9 - i / 100,
                        retrieved_by=["search:q"]) for i in range(10)]
    kept, skipped = relevance_gate(cands, conjecture, GATE)
    ids = [c.theorem_id for c in kept]
    assert "W5-key" in ids[:2]  # most similar citation statement comes first in its queue
    assert sum(1 for i in ids if i.startswith("s")) == 10  # every search hit judged
    for p in range(1, 6):  # no citing paper contributes more than the cap
        assert sum(1 for i in ids if i.startswith(f"W{p}-")) <= 3
    assert len(kept) == 25 and skipped == len(cands) - 25


def test_gate_both_paths_first_then_alternates():
    both = Candidate("both", "x", score=0.1, retrieved_by=["search:q", "citation:W"])
    s = [Candidate(f"s{i}", "x", score=0.5 - i / 10, retrieved_by=["search:q"]) for i in range(3)]
    c = _citing("W2", 3, words="relevant words here")
    kept, _ = relevance_gate([*s, *c, both], "relevant words", GateConfig(max_candidates=5))
    assert [k.theorem_id for k in kept][:3] == ["both", "s0", c[0].theorem_id]


def test_gate_min_score_and_limits():
    cs = [Candidate("lo", "x", score=0.05, retrieved_by=["search:q"]),
          Candidate("hi", "x", score=0.5, retrieved_by=["search:q"])]
    kept, skipped = relevance_gate(cs, "c", GateConfig(max_candidates=5, min_score=0.1))
    assert [c.theorem_id for c in kept] == ["hi"] and skipped == 1
    assert relevance_gate(cs, "c", GateConfig(max_candidates=0)) == ([], 2)


class FailingCitations(StubCitations):
    def __init__(self, works):
        super().__init__(works, [], len(works))


class BrokenIndex(StubIndex):
    def find_papers(self, title, limit=3):
        raise requests.ConnectionError("down")


def test_citation_path_is_failed_when_every_lookup_fails():
    works = [Work(f"W{i}", f"Paper {i}") for i in range(4)]
    result = CitationRetriever(FailingCitations(works), BrokenIndex({})).retrieve(
        Conjecture("c", source="x"), [])
    assert result.failed and not result.candidates and len(result.leads) == 4


def test_gate_finds_resolving_theorem_among_thirty_on_topic_citing_papers():
    """Reviewer's harder variant: overlap alone ranked the LaTeX-heavy main theorem out."""
    conj = ("There is a universal K such that for every finite X and every nontrivial "
            "increasing family F, the threshold p_c(F) is at most K q(F) log l(F).")
    cands = []
    for p in range(30):
        for i in range(8):
            cands.append(Candidate(
                f"W{p}-{i}", f"For every increasing family F the threshold p_c(F) and the "
                f"expectation threshold q(F) satisfy bound {i}.", theorem_type="lemma",
                paper=Paper(f"Thresholds for monotone properties, part {p}"),
                retrieved_by=[f"citation:W{p}"]))
    resolving = Paper("A proof of the Kahn-Kalai conjecture")
    cands.append(Candidate("PP", r"There is a universal $K$ such that $p_c(\mathcal F) \le "
                           r"K q(\mathcal F)\log \ell(\mathcal F)$.", theorem_type="theorem",
                           name="Theorem 1.1", paper=resolving, retrieved_by=["citation:WPP"]))
    cands += [Candidate(f"s{i}", "hit", score=0.9, retrieved_by=["search:q"]) for i in range(10)]
    kept, _ = relevance_gate(cands, conj, GateConfig(max_candidates=30))
    ids = [c.theorem_id for c in kept]
    assert "PP" in ids[:5]
    assert sum(i.startswith("s") for i in ids) == 10
