import json

import pytest

from checker.llm.budget import Budget, BudgetExceeded
from checker.models import Candidate, Label, Paper, Verdict
from checker.retrieval.cache import DiskCache


def test_candidate_round_trip():
    c = Candidate(
        theorem_id="t1",
        body="Every planar graph is 4-colourable.",
        paper=Paper(title="Every planar map is four colorable", year=1977),
        retrieved_by=["search:planar"],
        score=0.8,
    )
    from dataclasses import asdict

    again = Candidate.from_dict(json.loads(json.dumps(asdict(c))))
    assert again == c


def test_verdict_from_dict_validates_label():
    v = Verdict.from_dict(
        {
            "candidate_id": "t1",
            "label": "proves",
            "justification": "j",
            "quote": "q",
            "confidence": "0.9",
            "prompt_version": "v1",
        }
    )
    assert v.label is Label.PROVES and v.confidence == 0.9
    with pytest.raises(ValueError):
        Verdict.from_dict({**v.__dict__, "label": "maybe"})


def test_cache_calls_once(tmp_path):
    cache = DiskCache(tmp_path)
    calls = []

    def call():
        calls.append(1)
        return {"answer": 42}

    assert cache.fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert cache.fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert len(calls) == 1 and cache.hits == 1 and cache.misses == 1
    # a second cache object on the same folder still hits
    assert DiskCache(tmp_path).fetch("ns", {"q": "x"}, call) == {"answer": 42}
    assert len(calls) == 1


def test_budget_stops():
    b = Budget(max_calls=2)
    b.charge()
    b.charge()
    with pytest.raises(BudgetExceeded):
        b.charge()
