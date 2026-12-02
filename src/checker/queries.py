"""Turn a conjecture into search queries written like theorem slogans.

Theorem Search indexes plain-English "slogans" of theorems, so queries phrased the
same way match better (query rewriting, in the spirit of HyDE).
"""

from __future__ import annotations

import json
import re

from checker.llm.client import LLMClient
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


def _parse_list(text: str) -> list[str]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def generate_queries(conjecture: Conjecture, llm: LLMClient | None, n: int = 4) -> list[str]:
    """Return the statement itself plus up to `n` LLM-written queries, de-duplicated."""
    queries = [conjecture.statement.strip()]
    if llm is not None:
        text = llm.complete(SYSTEM, PROMPT.format(statement=conjecture.statement, n=n), 400)
        queries.extend(_parse_list(text)[:n])
    seen: set[str] = set()
    unique = []
    for q in queries:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique
