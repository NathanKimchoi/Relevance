"""Turn a conjecture into search queries written like theorem slogans.

The theorem index stores plain-English "slogans" of theorems, so queries phrased the same
way match better (query rewriting, in the spirit of HyDE).
"""

from __future__ import annotations

import json
import re

from checker.interfaces import LLMClient
from checker.models import Conjecture

SYSTEM = (
    "You help mathematicians search the literature. You rewrite a conjecture into short "
    "search queries phrased like one-sentence plain-English summaries of theorems."
)

PROMPT = """Conjecture:
{statement}

Write {n} search queries that a paper resolving or partly resolving this conjecture
might match. Cover: the statement itself, its common name if it has one, an equivalent
reformulation, and a natural special case or weaker form.
Rules: plain English, no LaTeX, each under 30 words.
Answer with only a JSON list of strings."""


def parse_json_list(text: str) -> list[str]:
    """The first JSON list of non-empty strings in `text`, or [] if there is none."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def unique_in_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        if item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


class StatementOnlyQueries:
    """Implements interfaces.QueryGenerator with no LLM: just the statement."""

    def generate(self, conjecture: Conjecture) -> list[str]:
        return [conjecture.statement.strip()]


class LLMQueryGenerator:
    """Implements interfaces.QueryGenerator: the statement plus up to `n` LLM queries."""

    def __init__(self, llm: LLMClient, n: int = 4) -> None:
        self.llm = llm
        self.n = n

    def generate(self, conjecture: Conjecture) -> list[str]:
        prompt = PROMPT.format(statement=conjecture.statement, n=self.n)
        extra = parse_json_list(self.llm.complete(SYSTEM, prompt, 400))[: self.n]
        return unique_in_order([conjecture.statement.strip(), *extra])
