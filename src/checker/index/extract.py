"""Extract theorem-like statements from LaTeX source.

This is the regex level of the Theorem Search paper's three-level approach (plasTeX tree
-> TeX logging -> regex). It's the simplest and most robust level; it loses theorem
numbers. A plasTeX-based extractor can be added later as another TheoremExtractor and
tried first, keeping this one as the fallback.
"""

from __future__ import annotations

import re

from checker.index.models import SourcePaper, Statement
from checker.text import collapse_whitespace

KINDS = ("theorem", "lemma", "proposition", "corollary", "conjecture", "claim")
ABBREVIATIONS = {"thm": "theorem", "lem": "lemma", "prop": "proposition", "cor": "corollary",
                 "conj": "conjecture", "clm": "claim"}
DEFAULT_ENVIRONMENTS = {k: k.capitalize() for k in KINDS} | {
    a: k.capitalize() for a, k in ABBREVIATIONS.items()
}

_COMMENT = re.compile(r"(?<!\\)%.*")
_NEWTHEOREM = re.compile(
    r"\\newtheorem\*?\s*\{([^}]+)\}\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}"
)
_LABEL = re.compile(r"\\label\{([^}]*)\}")
# Fragments the paper also drops: too short, or cut off mid-sentence.
_MIN_BODY = 8
_BAD_ENDINGS = ("and", "let", "where", "then", ",")


def kind_of(environment: str, display: str) -> str | None:
    """'thm' or 'Theorem' -> 'theorem'; 'Definition' -> None (not a result)."""
    for text in (display.lower(), environment.lower().rstrip("*")):
        for kind in KINDS:
            if kind in text:
                return kind
        for abbreviation, kind in ABBREVIATIONS.items():
            if text.startswith(abbreviation):
                return kind
    return None


def strip_comments(latex: str) -> str:
    return "\n".join(_COMMENT.sub("", line) for line in latex.splitlines())


class LatexTheoremExtractor:
    """Implements interfaces.TheoremExtractor."""

    def environments(self, latex: str) -> dict[str, str]:
        """Theorem-like environment name -> display name, from \\newtheorem plus defaults."""
        envs = dict(DEFAULT_ENVIRONMENTS)
        for env, display in _NEWTHEOREM.findall(latex):
            envs[env.strip()] = display.strip()
        return {env: display for env, display in envs.items() if kind_of(env, display)}

    def extract(self, paper: SourcePaper) -> list[Statement]:
        latex = strip_comments(paper.latex)
        envs = self.environments(latex)
        names = "|".join(re.escape(e) + r"\*?" for e in sorted(envs, key=len, reverse=True))
        pattern = re.compile(
            r"\\begin\{(" + names + r")\}\s*(?:\[([^\]]*)\])?(.*?)\\end\{\1\}", re.DOTALL
        )
        statements: list[Statement] = []
        for match in pattern.finditer(latex):
            env, note, raw = match.group(1), match.group(2), match.group(3)
            label_match = _LABEL.search(raw)
            body = collapse_whitespace(_LABEL.sub("", raw))
            if len(body) < _MIN_BODY or body.lower().endswith(_BAD_ENDINGS):
                continue
            display = envs.get(env.rstrip("*"), env)
            statements.append(
                Statement(
                    statement_id=f"{paper.paper_id}#{len(statements) + 1}",
                    paper_id=paper.paper_id,
                    kind=kind_of(env, display) or "theorem",
                    body=body,
                    name=f"{display} ({note.strip()})" if note else display,
                    label=label_match.group(1) if label_match else None,
                )
            )
        return statements
