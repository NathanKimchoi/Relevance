"""Parsing tests against response shapes recorded from the live APIs (see fixtures/)."""

import json
from pathlib import Path

from checker.models import Conjecture
from checker.retrieval.citations import (
    CitationRetriever,
    OpenAlexClient,
    _strip_version,
    arxiv_id_of,
)
from checker.retrieval.theorem_search import TheoremSearchClient, candidate_from_api

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_graph_embedding_result_parses():
    item = load("live_graph_embedding.json")["results"][0]
    c = candidate_from_api(item, "search:q")
    assert c.theorem_id == "25bf96a3-5d8f-4c4d-b774-b2cffbcf7571"
    assert c.theorem_type == "corollary"
    assert c.link == "https://arxiv.org/pdf/2208.10936"
    assert c.paper.year == 2022 and c.paper.citations == 0
    assert c.paper.primary_category == "math.CO"
    assert "\n" not in c.paper.title  # whitespace in live titles is collapsed


def test_graph_paper_statements_get_paper_metadata():
    data = load("live_graph_paper.json")

    class Http:
        def get_json(self, url, params=None):
            return data

    cands = TheoremSearchClient(Http(), "https://x", mode="graph").paper_statements("p", "cit")
    c = cands[0]
    assert c.theorem_type == "lemma" and c.name == "Lemma 2.1"
    assert c.paper.year == 2022  # taken from updated_at: the record has no year
    assert c.link == "https://arxiv.org/pdf/2208.10936"  # falls back to the paper link


def test_formal_statements_are_skipped():
    class Http:
        def get_json(self, url, params=None):
            return {"paper": {"paper_id": "p", "title": "T"},
                    "statements": [{"statement_id": "a", "body": "x", "formality": "formal"},
                                   {"statement_id": "b", "body": "y", "formality": "informal"}]}

    cands = TheoremSearchClient(Http(), "https://x").paper_statements("p", "t")
    assert [c.theorem_id for c in cands] == ["b"]


def test_graph_mode_request_shape():
    seen = {}

    class Http:
        def get_json(self, url, params=None):
            seen["url"], seen["params"] = url, params
            return load("live_graph_embedding.json")

    TheoremSearchClient(Http(), "https://api.theoremsearch.com", mode="graph").search(
        "planar", n_results=3, year_range=(2000, 2026)
    )
    assert seen["url"] == "https://api.theoremsearch.com/graph/embedding"
    assert seen["params"] == {"query": "planar", "n_results": 3, "formality": "informal",
                              "year_min": 2000, "year_max": 2026}


def test_arxiv_ids_from_openalex():
    assert arxiv_id_of({"doi": "https://doi.org/10.48550/arxiv.2611.04297"}) == "2611.04297"
    assert arxiv_id_of({"ids": {"arxiv": "https://arxiv.org/abs/2208.10936v2"}}) == "2208.10936"
    assert arxiv_id_of({"doi": "https://doi.org/10.1016/j.dam.2026.11.025"}) is None
    # journal DOI, but an arXiv copy listed among OpenAlex locations
    journal_with_arxiv = {
        "doi": "https://doi.org/10.1090/jams/1028",
        "locations": [{"landing_page_url": "https://doi.org/10.1090/jams/1028"},
                      {"landing_page_url": "https://arxiv.org/abs/2203.17207v2"}],
    }
    assert arxiv_id_of(journal_with_arxiv) == "2203.17207"
    assert arxiv_id_of({"locations": [{"pdf_url": "https://arxiv.org/pdf/2208.10936.pdf"}]}) == (
        "2208.10936"
    )
    assert _strip_version("2208.10936v3") == "2208.10936"
    assert _strip_version("solv-int/9901001") == "solv-int/9901001"


def test_find_work_by_arxiv_id_uses_arxiv_doi():
    calls = []

    class Http:
        def get_json(self, url, params=None):
            calls.append(url)
            return {"id": "https://openalex.org/W1", "display_name": "T"}

    oa = OpenAlexClient(Http(), email="")
    for src in ["arXiv:2208.10936", "https://arxiv.org/abs/2208.10936v2", "2208.10936"]:
        oa.find_work(src)
    assert all(u.endswith("/works/doi:10.48550/arxiv.2208.10936") for u in calls)


def test_citing_papers_matched_by_arxiv_id_even_if_title_differs():
    class Http:
        def get_json(self, url, params=None):
            params = params or {}
            if "openalex" in url and "filter" in params:
                return {"meta": {"count": 661}, "results": [
                    {"id": "https://openalex.org/W9", "display_name": "A different title",
                     "doi": "https://doi.org/10.48550/arxiv.2208.10936"}]}
            if "openalex" in url:
                return {"results": [{"id": "https://openalex.org/W1", "display_name": "Src"}]}
            if url.endswith("/paper-search"):
                return {"papers": [{"paper_id": "P1", "title": "Another Proof",
                                    "external_id": "2208.10936v1", "source": "arXiv"}]}
            return load("live_graph_paper.json")

    http = Http()
    r = CitationRetriever(OpenAlexClient(http, email=""), TheoremSearchClient(http, "https://x"))
    found = r.retrieve(Conjecture("c", source="Src"), [])
    assert found and found[0].retrieved_by == ["citation:https://openalex.org/W9"]
    assert "661 citing works" in r.notes[0]
