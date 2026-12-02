"""Slogans: short plain-English versions of statements, which are what gets embedded.

The Theorem Search paper's main finding: embedding slogans instead of raw LaTeX roughly
tripled retrieval quality (one embedder: 25.2% vs 9.0% Hit@20).
"""

from __future__ import annotations

import re

from checker.index.models import Statement
from checker.interfaces import LLMClient
from checker.text import collapse_whitespace

_SYMBOLS = {r"\leq": "<=", r"\le": "<=", r"\geq": ">=", r"\ge": ">=", r"\neq": "!=",
            r"\in": " in ", r"\subseteq": " subset of ", r"\to": " to ", r"\infty": "infinity"}


def latex_to_plain(text: str) -> str:
    """Rough LaTeX -> plain text: keep command arguments, drop commands and math markup."""
    for command, plain in sorted(_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(command, plain)
    text = re.sub(r"\\[a-zA-Z]+\*?\s*\{([^{}]*)\}", r"\1", text)  # \textbf{x} -> x
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)  # remaining commands
    text = re.sub(r"[${}^_~\\]", " ", text)
    return collapse_whitespace(text)


class PlainSloganWriter:
    """Implements interfaces.SloganWriter without an LLM: the statement as plain text.

    Free and offline, but much weaker than LLM slogans. Use for tests and quick builds.
    """

    def write(self, statement: Statement, context: str) -> str:
        return latex_to_plain(statement.body)


SYSTEM = "You summarise mathematical results for a search engine."

PROMPT = """Context from the paper (may define notation):
{context}

{kind}:
{body}

Write a slogan for this {kind}: at most four sentences of plain English that say what it
states, so a mathematician searching for it would recognise it.
Rules: plain ASCII, no LaTeX, define any notation you use in words, do not describe the
proof, do not start with "This theorem" or similar."""


class LLMSloganWriter:
    """Implements interfaces.SloganWriter with the paper's prompt rules.

    Calls are cached like every LLM call, so rebuilding an index only pays for new
    statements. The paper used temperature 0.2; our clients use 0 so caching is exact.
    """

    def __init__(self, llm: LLMClient, max_context_chars: int = 4000) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars

    def write(self, statement: Statement, context: str) -> str:
        prompt = PROMPT.format(
            context=context[: self.max_context_chars] or "(none)",
            kind=statement.kind.capitalize(),
            body=statement.body,
        )
        slogan = collapse_whitespace(self.llm.complete(SYSTEM, prompt, 400))
        return slogan or latex_to_plain(statement.body)
