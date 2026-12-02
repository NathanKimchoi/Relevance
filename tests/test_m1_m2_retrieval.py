from checker.models import Conjecture
from checker.offline import FakeHttp, FakeLLM
from checker.queries import _parse_list, generate_queries
from checker.retrieval.citations import CitationRetriever, OpenAlexClient, normalise_title
from checker.retrieval.theorem_search import (
    TheoremSearchClient,
    TheoremSearchRetriever,
    candidate_from_api,
)

PLANAR = Conjecture("Every planar graph can be properly colored with four colors.")
GOLDBACH = Conjecture(
    "Every even integer greater than 2 is the sum of two primes.",
    source="[demo] Letter on sums of primes",
)


def test_candidate_from_documented_api_shape():
    item = {
        "slogan_id": "s1", "theorem_id": "th-9", "name": "Lemma 2.1",
        "body": "Let G be planar. Then G is 5-colorable.",
        "slogan": "Planar graphs are 5-colorable.",
        "theorem_type": "lemma", "link": "https://arxiv.org/abs/0000.00000", "similarity": 0.71,
        "score": 0.74,
        "paper": {"source": "arxiv", "title": "T", "primary_category": "math.CO", "year": 2001,
                  "citations": 12, "journal_published": True},
    }
    c = candidate_from_api(item, "search:x")
    assert c.theorem_id == "th-9" and c.score == 0.74 and c.paper.year == 2001
    assert c.retrieved_by == ["search:x"]


def test_missing_id_gets_stable_fallback():
    a = candidate_from_api({"body": "Same text."}, "s")
    b = candidate_from_api({"body": "Same text."}, "s")
    assert a.theorem_id == b.theorem_id and a.theorem_id.startswith("sha1:")


def test_search_mode_sends_documented_body_and_ranks():
    http = FakeHttp()
    client = TheoremSearchClient(http, base_url="https://api.theoremsearch.com", mode="search")
    results = client.search("planar graph colored with four colors", n_results=5)
    method, url, body = http.requests[0]
    assert (method, url) == ("POST", "https://api.theoremsearch.com/search")
    assert body == {"query": "planar graph colored with four colors", "n_results": 5}
    assert "t-4ct" in {c.theorem_id for c in results}
    assert [c.score for c in results] == sorted((c.score for c in results), reverse=True)


def test_query_generation_keeps_statement_first_and_dedupes():
    qs = generate_queries(PLANAR, FakeLLM())
    assert qs[0] == PLANAR.statement
    assert len(qs) == len({q.lower() for q in qs}) == 3


def test_query_generation_without_llm():
    assert generate_queries(PLANAR, None) == [PLANAR.statement]


def test_parse_list_tolerates_extra_text():
    assert _parse_list('Sure!\n["a", "b", 3, ""]\nDone') == ["a", "b"]
    assert _parse_list("no list here") == []


def test_theorem_search_retriever_runs_every_query():
    http = FakeHttp()
    r = TheoremSearchRetriever(TheoremSearchClient(http, "https://x"), n_results=3)
    r.retrieve(PLANAR, ["q one planar", "q two planar"])
    assert sum(1 for _, u, _ in http.requests if u.endswith("/graph/embedding")) == 2


def test_citation_tracker_finds_citing_paper_theorems():
    http = FakeHttp()
    ts = TheoremSearchClient(http, "https://x")
    r = CitationRetriever(OpenAlexClient(http, email="team@example.com"), ts)
    found = r.retrieve(GOLDBACH, [])
    ids = {c.theorem_id for c in found}
    assert {"t-chen", "t-vino"} <= ids
    assert all(c.retrieved_by[0].startswith("citation:") for c in found)
    # polite-pool email is sent to OpenAlex
    openalex_params = [p for _, u, p in http.requests if "openalex" in u]
    assert all(p.get("mailto") == "team@example.com" for p in openalex_params)


def test_citation_tracker_without_source_is_skipped():
    http = FakeHttp()
    r = CitationRetriever(OpenAlexClient(http, email=""), TheoremSearchClient(http, "x"))
    assert r.retrieve(PLANAR, []) == []
    assert "skipped" in r.notes[0]


def test_normalise_title():
    assert normalise_title("On the Representation, of Large  Even Integers!") == (
        "on the representation of large even integers"
    )
