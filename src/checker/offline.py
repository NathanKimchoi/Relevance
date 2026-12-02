"""Offline stand-ins for every external service.

Used by the test suite and by `--offline` demo runs, so the whole pipeline can run with
no network and no API keys. The data here is a small hand-written DEMO world: paper
titles are marked "[demo]" and are not real citations.
"""

from __future__ import annotations

import json
import re
from typing import Any

DEMO_PAPERS: dict[str, dict[str, Any]] = {
    "p-4ct": {"paper_id": "p-4ct", "title": "[demo] Every planar map is four colorable",
              "year": 1977, "source": "demo", "citations": 900, "journal_published": True},
    "p-5ct": {"paper_id": "p-5ct", "title": "[demo] Map colour theorem",
              "year": 1890, "source": "demo", "citations": 300, "journal_published": True},
    "p-chen": {"paper_id": "p-chen",
               "title": "[demo] On the representation of large even integers",
               "year": 1973, "source": "demo", "citations": 400, "journal_published": True},
    "p-vino": {"paper_id": "p-vino", "title": "[demo] Sums of three primes",
               "year": 1937, "source": "demo", "citations": 350, "journal_published": True},
    "p-odd": {"paper_id": "p-odd", "title": "[demo] Solvability of groups of odd order",
              "year": 1963, "source": "demo", "citations": 800, "journal_published": True},
}

DEMO_THEOREMS: list[dict[str, Any]] = [
    {"theorem_id": "t-4ct", "paper_id": "p-4ct", "name": "Theorem 1", "theorem_type": "theorem",
     "body": "Every loopless planar graph admits a proper vertex coloring with at most four "
             "colors.",
     "slogan": "Planar graphs can be colored with four colors so adjacent vertices differ."},
    {"theorem_id": "t-5ct", "paper_id": "p-5ct", "name": "Theorem 2", "theorem_type": "theorem",
     "body": "Every planar graph is 5-colorable.",
     "slogan": "Planar graphs can always be properly colored using five colors."},
    {"theorem_id": "t-chen", "paper_id": "p-chen", "name": "Theorem 1",
     "theorem_type": "theorem",
     "body": "Every sufficiently large even integer can be written as the sum of a prime and "
             "a number with at most two prime factors.",
     "slogan": "Large even numbers are a prime plus an almost-prime with two factors."},
    {"theorem_id": "t-vino", "paper_id": "p-vino", "name": "Theorem", "theorem_type": "theorem",
     "body": "Every sufficiently large odd integer is the sum of three primes.",
     "slogan": "Large odd numbers are sums of three primes."},
    {"theorem_id": "t-odd", "paper_id": "p-odd", "name": "Theorem", "theorem_type": "theorem",
     "body": "Every finite group of odd order is solvable.",
     "slogan": "Finite groups of odd order are solvable groups."},
]

# OpenAlex stand-in: source works and who cites them
DEMO_WORKS = {
    "W-goldbach": {"id": "https://openalex.org/W-goldbach",
                   "display_name": "[demo] Letter on sums of primes"},
    "W-chen": {"id": "https://openalex.org/W-chen",
               "display_name": "[demo] On the representation of large even integers"},
    "W-vino": {"id": "https://openalex.org/W-vino", "display_name": "[demo] Sums of three primes"},
}
DEMO_CITES = {"W-goldbach": ["W-chen", "W-vino"]}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "a", "an", "the", "of", "is", "be", "can", "every", "with", "and", "to", "at", "as"
    }


def _theorem_record(t: dict[str, Any], score: float = 0.0) -> dict[str, Any]:
    paper = DEMO_PAPERS[t["paper_id"]]
    return {
        **{k: v for k, v in t.items() if k != "paper_id"},
        "link": None,
        "similarity": score,
        "score": score,
        "paper": dict(paper),
    }


def _graph_paper(p: dict[str, Any]) -> dict[str, Any]:
    """Paper record in the live /graph layout (no year or citations; a date instead)."""
    return {"paper_id": p["paper_id"], "title": p["title"], "kind": "paper", "source": "demo",
            "url": None, "external_id": None, "categories": ["math.CO"],
            "updated_at": f"{p['year']}-01-01T00:00:00Z"}


def _graph_statement(t: dict[str, Any]) -> dict[str, Any]:
    return {"statement_id": t["theorem_id"], "name": t["name"], "formality": "informal",
            "kind": t["theorem_type"], "body": t["body"], "slogan": t["slogan"]}


def _graph_result(t: dict[str, Any], score: float) -> dict[str, Any]:
    """Search result in the live /graph/embedding layout: flat, paper fields inline."""
    p = DEMO_PAPERS[t["paper_id"]]
    return {**_graph_statement(t), "paper_id": p["paper_id"], "source": "demo",
            "title": p["title"], "authors": [], "url": None, "external_id": None,
            "categories": ["math.CO"], "year": p["year"], "citation_count": p["citations"],
            "similarity": score, "score": score}


def _rank(query: str, n: int) -> list[tuple[float, dict[str, Any]]]:
    q = _words(query)
    scored = []
    for t in DEMO_THEOREMS:
        words = _words(t["body"] + " " + t["slogan"])
        overlap = len(q & words) / max(1, len(q | words))
        if overlap > 0:
            scored.append((round(overlap, 3), t))
    scored.sort(key=lambda x: -x[0])
    return scored[:n]


class FakeHttp:
    """Answers Theorem Search and OpenAlex URLs from the demo world, in the live layouts."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []

    def post_json(self, url: str, body: dict) -> dict:
        self.requests.append(("POST", url, body))
        if url.endswith("/search"):
            ranked = _rank(body["query"], int(body.get("n_results", 10)))
            return {"theorems": [_theorem_record(t, s) for s, t in ranked]}
        raise ValueError(f"FakeHttp: unexpected POST {url}")

    def get_json(self, url: str, params: dict | None = None) -> dict:
        params = params or {}
        self.requests.append(("GET", url, params))
        if url.endswith("/graph/embedding"):
            ranked = _rank(params["query"], int(params.get("n_results", 10)))
            return {"results": [_graph_result(t, s) for s, t in ranked]}
        if url.endswith("/paper-search"):
            q = _words(params.get("q", ""))
            hits = [p for p in DEMO_PAPERS.values() if q and q <= _words(p["title"])]
            return {"papers": [{"paper_id": p["paper_id"], "title": p["title"],
                                "external_id": None, "source": "demo"} for p in hits]}
        m = re.search(r"/graph/paper/([^/?]+)$", url)
        if m:
            pid = m.group(1)
            paper = DEMO_PAPERS.get(pid)
            if not paper:
                return {"paper": None, "statements": [], "dependencies": []}
            statements = [_graph_statement(t) for t in DEMO_THEOREMS if t["paper_id"] == pid]
            return {"paper": _graph_paper(paper), "statements": statements, "dependencies": []}
        if "openalex.org/works" in url:
            if "filter" in params:
                wid = params["filter"].split("cites:")[-1]
                citing = [DEMO_WORKS[w] for w in DEMO_CITES.get(wid, [])]
                return {"meta": {"count": len(citing)}, "results": citing}
            q = _words(params.get("search", ""))
            for w in DEMO_WORKS.values():
                if q and q <= _words(w["display_name"]):
                    return {"results": [w]}
            return {"results": []}
        raise ValueError(f"FakeHttp: unexpected GET {url}")


# (keyword that identifies the conjecture, candidate id) -> scripted judge answer
_SCRIPT: dict[tuple[str, str], dict[str, Any]] = {
    ("planar", "t-4ct"): {"label": "proves", "confidence": 0.95,
                          "quote": "admits a proper vertex coloring with at most four colors",
                          "justification": "This is the four colour theorem itself."},
    ("planar", "t-5ct"): {"label": "partial", "confidence": 0.8,
                          "quote": "is 5-colorable",
                          "justification": "Five colours, a weaker form of the conjecture."},
    ("prime", "t-chen"): {"label": "partial", "confidence": 0.85,
                          "quote": "sum of a prime and a number with at most two prime factors",
                          "justification": "Chen-type result: a weaker form for large evens."},
}


class FakeLLM:
    """Scripted LLM: answers query-generation and judge prompts from the demo world."""

    model = "fake-llm"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        self.calls += 1
        if "search queries" in prompt:
            low = prompt.lower()
            if "planar" in low:
                return json.dumps(["planar graph colored with four colors",
                                   "five colors suffice for planar graphs"])
            if "prime" in low:
                return json.dumps(["even integer sum of two primes",
                                   "large even integer prime plus almost prime"])
            return "[]"
        cid = re.search(r"Candidate ID: (\S+)", prompt)
        conj = re.search(r"Conjecture:\n(.*)", prompt)
        if not cid or not conj:
            return "not json"
        for (keyword, tid), answer in _SCRIPT.items():
            if tid == cid.group(1) and keyword in conj.group(1).lower():
                return json.dumps(answer)
        return json.dumps({"label": "unrelated", "confidence": 0.9, "quote": "",
                           "justification": "Different statement."})
