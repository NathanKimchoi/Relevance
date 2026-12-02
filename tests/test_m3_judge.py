import json

import pytest

from checker.judge.judge import (
    Judge,
    JudgeError,
    load_prompt,
    parse_verdict,
    quote_is_verbatim,
    relevance_gate,
)
from checker.models import Candidate, Conjecture, Label
from checker.offline import FakeLLM

BODY = "Every loopless planar graph admits a proper vertex coloring with at most four colors."
CAND = Candidate(theorem_id="t-4ct", body=BODY)


def answer(**kw):
    base = {"label": "proves", "justification": "j", "quote": "at most four colors",
            "confidence": 0.9}
    return json.dumps({**base, **kw})


def test_prompt_v1_loads_and_formats():
    p = load_prompt("v1")
    assert p.version == "v1" and "research mathematician" in p.system
    text = Judge(FakeLLM()).build_prompt(Conjecture("C"), CAND)
    assert "Candidate ID: t-4ct" in text and BODY in text


def test_valid_verdict():
    v = parse_verdict("Here you go: " + answer(), CAND, "v1")
    assert v.label is Label.PROVES and v.confidence == 0.9


def test_quote_must_be_verbatim():
    with pytest.raises(JudgeError, match="verbatim"):
        parse_verdict(answer(quote="at most 4 colours"), CAND, "v1")


def test_quote_whitespace_is_forgiven():
    assert quote_is_verbatim("proper   vertex\ncoloring", BODY)


def test_unrelated_needs_no_quote():
    v = parse_verdict(answer(label="unrelated", quote=""), CAND, "v1")
    assert v.label is Label.UNRELATED


@pytest.mark.parametrize("bad", ["no json", answer(label="maybe"), answer(confidence="high")])
def test_bad_outputs_rejected(bad):
    with pytest.raises(JudgeError):
        parse_verdict(bad, CAND, "v1")


def test_confidence_clamped():
    assert parse_verdict(answer(confidence=7), CAND, "v1").confidence == 1.0


def test_gate_prefers_citations_then_score():
    cs = [
        Candidate("a", "x", score=0.9, retrieved_by=["search:q"]),
        Candidate("b", "x", score=0.2, retrieved_by=["citation:W1"]),
        Candidate("c", "x", score=0.5, retrieved_by=["search:q"]),
    ]
    kept, skipped = relevance_gate(cs, max_candidates=2)
    assert [c.theorem_id for c in kept] == ["b", "a"] and skipped == 1


def test_gate_min_score_keeps_unscored():
    cs = [Candidate("a", "x", score=0.05), Candidate("b", "x", score=0.0)]
    kept, skipped = relevance_gate(cs, min_score=0.1)
    assert [c.theorem_id for c in kept] == ["b"] and skipped == 1
