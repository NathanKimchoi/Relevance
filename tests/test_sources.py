"""Theorem Search and OpenAlex adapters, using response shapes recorded from the live APIs."""

import pytest

from checker.http import NotFound
from checker.sources.openalex import OpenAlexCitations, work_from_record
from checker.sources.theorem_search import TheoremSearchIndex, candidate_from_record
from tests.conftest import RoutedHttp, load_fixture

# ------------------------------------------------------------------ Theorem Search


def test_graph_layout_parses():
    record = load_fixture("live_graph_embedding.json")["results"][0]
    c = candidate_from_record(record, "search:q")
    assert c is not None and c.paper is not None
    assert c.theorem_id == "25bf96a3-5d8f-4c4d-b774-b2cffbcf7571"
    assert c.theorem_type == "corollary" and c.name == "Corollary 10.6"
    assert c.link == "https://arxiv.org/pdf/2208.10936"
    assert (c.paper.year, c.paper.citations, c.paper.primary_category) == (2022, 0, "math.CO")
    assert "\n" not in c.paper.title


def test_search_layout_parses():
    record = {
        "theorem_id": "th-9", "name": "Lemma 2.1",
        "body": "Let G be planar. Then G is 5-colorable.",
        "slogan": "Planar graphs are 5-colorable.", "theorem_type": "lemma",
        "link": "https://arxiv.org/abs/0000.00000", "similarity": 0.71, "score": 0.74,
        "paper": {"source": "arxiv", "title": "T", "primary_category": "math.CO", "year": 2001,
                  "citations": 12, "journal_published": True},
    }
    c = candidate_from_record(record, "search:x")
    assert c is not None and c.paper is not None
    assert (c.theorem_id, c.theorem_type, c.score, c.paper.year) == ("th-9", "lemma", 0.74, 2001)


def test_records_without_text_are_dropped_and_ids_are_stable():
    assert candidate_from_record({"statement_id": "x", "body": "   "}, "t") is None
    a = candidate_from_record({"body": "Same text."}, "t")
    b = candidate_from_record({"body": "Same text."}, "t")
    assert a is not None and b is not None
    assert a.theorem_id == b.theorem_id and a.theorem_id.startswith("sha1:")


def test_graph_mode_request():
    http = RoutedHttp({"/graph/embedding": load_fixture("live_graph_embedding.json")})
    results = TheoremSearchIndex(http, "https://api.theoremsearch.com/").search("planar", 3)
    method, url, params = http.requests[0]
    assert (method, url) == ("GET", "https://api.theoremsearch.com/graph/embedding")
    assert params == {"query": "planar", "n_results": 3, "formality": "informal"}
    assert results[0].retrieved_by == ["search:planar"]


def test_search_mode_request():
    http = RoutedHttp({"/search": {"theorems": [{"theorem_id": "a", "body": "Some theorem."}]}})
    index = TheoremSearchIndex(http, "https://x", mode="search")
    assert [c.theorem_id for c in index.search("q", 5)] == ["a"]
    assert http.requests[0][:2] == ("POST", "https://x/search")
    with pytest.raises(ValueError):
        TheoremSearchIndex(http, "https://x", mode="nope")


def test_statements_of_fills_paper_metadata_and_skips_formal():
    page = load_fixture("live_graph_paper.json")
    page["statements"].append({"statement_id": "lean-1", "body": "theorem foo : 1 = 1",
                               "formality": "formal"})
    index = TheoremSearchIndex(RoutedHttp({"/graph/paper/": page}), "https://x")
    cands = index.statements_of("p", "citation:W1")
    assert [c.theorem_id for c in cands] == ["dcde0145-9cc6-49e9-83af-9466f5b35697"]
    c = cands[0]
    assert c.paper is not None
    assert c.paper.year == 2022  # from updated_at: the live record has no year
    assert c.link == "https://arxiv.org/pdf/2208.10936"  # the paper's link
    assert c.retrieved_by == ["citation:W1"]


def test_find_papers():
    http = RoutedHttp({"/paper-search": {"papers": [
        {"paper_id": "P1", "title": "Another Proof\n  of X", "external_id": "2208.10936v1"},
        {"title": "no id, skipped"},
    ]}})
    refs = TheoremSearchIndex(http, "https://x").find_papers("Another proof")
    assert [(r.id, r.title, r.arxiv_id) for r in refs] == [("P1", "Another Proof of X",
                                                             "2208.10936")]


# ------------------------------------------------------------------ OpenAlex


def test_work_arxiv_id_from_doi_ids_or_locations():
    assert work_from_record({"id": "W", "doi": "https://doi.org/10.48550/arxiv.2611.04297"}
                            ).arxiv_id == "2611.04297"
    journal_with_arxiv_copy = {
        "id": "W", "doi": "https://doi.org/10.1090/jams/1028",
        "locations": [{"landing_page_url": "https://doi.org/10.1090/jams/1028"},
                      {"landing_page_url": "https://arxiv.org/abs/2203.17207v2"}],
    }
    assert work_from_record(journal_with_arxiv_copy).arxiv_id == "2203.17207"
    assert work_from_record({"id": "W", "doi": "https://doi.org/10.1/x"}).arxiv_id is None


@pytest.mark.parametrize("source,expected_path", [
    ("arXiv:2208.10936", "/works/doi:10.48550/arxiv.2208.10936"),
    ("https://arxiv.org/abs/2208.10936v2", "/works/doi:10.48550/arxiv.2208.10936"),
    ("https://doi.org/10.1090/jams/1028", "/works/doi:10.1090/jams/1028"),
])
def test_find_work_by_identifier(source, expected_path):
    http = RoutedHttp({"/works/doi:": {"id": "https://openalex.org/W1", "display_name": "T"}})
    work = OpenAlexCitations(http, email="").find_work(source)
    assert work is not None
    assert work.id == "https://openalex.org/W1"
    assert http.requests[0][1].endswith(expected_path)


def test_find_work_not_found_returns_none():
    def missing(url, params):
        raise NotFound(url)

    assert OpenAlexCitations(RoutedHttp({"/works/doi:": missing}), "").find_work(
        "10.1090/does-not-exist") is None
    empty = RoutedHttp({"/works": {"results": []}})
    assert OpenAlexCitations(empty, "").find_work("Some title") is None


def test_citing_works_order_total_and_polite_email():
    http = RoutedHttp({"/works": {"meta": {"count": 661}, "results": [
        {"id": "https://openalex.org/W2", "display_name": "A"},
        {"id": "https://openalex.org/W3", "display_name": "B"}]}})
    oa = OpenAlexCitations(http, email="team@example.org")
    source = work_from_record({"id": "https://openalex.org/W2148360835"})
    works, total = oa.citing_works(source, 1, "most_cited")
    params = http.requests[0][2]
    assert total == 661 and [w.id for w in works] == ["https://openalex.org/W2"]
    assert params["filter"] == "cites:W2148360835"
    assert params["sort"] == "cited_by_count:desc" and params["mailto"] == "team@example.org"
