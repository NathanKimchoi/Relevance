"""LLM judge: how does one candidate theorem relate to the conjecture?

Safeguards:
- Strict JSON output with a fixed set of labels.
- Except for "unrelated", the quote must be a verbatim substring of the theorem text, so
  every verdict points at real evidence. Failing verdicts are rejected, never repaired.
  This also limits the damage if a paper's text tries to instruct the model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from checker.interfaces import LLMClient
from checker.models import Candidate, Conjecture, Label, Verdict
from checker.text import collapse_whitespace

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT_VERSION = "v2"


class JudgeError(ValueError):
    """The judge's output can't be used. The pipeline skips the candidate and counts it.

    `raw` holds the model's reply, so rejected answers can be inspected later."""

    raw: str = ""


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str


def load_prompt(version: str = DEFAULT_PROMPT_VERSION) -> Prompt:
    """Read prompts/<version>.md, which has a '## system' and a '## user' section."""
    text = (PROMPTS_DIR / f"{version}.md").read_text()
    match = re.search(r"## system\n(.*?)\n## user\n(.*)", text, re.DOTALL)
    if not match:
        raise ValueError(f"Prompt {version} must have '## system' and '## user' sections")
    return Prompt(version, match.group(1).strip(), match.group(2).strip())


MIN_QUOTE_CHARS = 12  # non-space characters; "For all" or "$n$" is not evidence


def quote_is_verbatim(quote: str, body: str) -> bool:
    """True if `quote` appears in `body`, ignoring differences in whitespace only."""
    q = collapse_whitespace(quote)
    return bool(q) and q in collapse_whitespace(body)


def quote_is_meaningful(quote: str, body: str) -> bool:
    """Long enough to carry a claim, unless the whole theorem is shorter than that."""
    q = collapse_whitespace(quote)
    return len(q.replace(" ", "")) >= MIN_QUOTE_CHARS or q == collapse_whitespace(body)


def latex_safe_json(text: str) -> str:
    """Escape backslashes that LLMs leave raw in JSON strings, e.g. "\\binom" or "\\leq".

    A backslash followed by two letters is a LaTeX command, not a JSON escape (JSON's \\b,
    \\f, \\n, \\r, \\t, \\u would otherwise silently eat "\\binom", "\\frac", "\\nu"...).
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1 : i + 2]
        if nxt == "\\":
            out.append("\\\\")
            i += 2
        elif nxt and nxt in '"/bfnrtu' and not text[i + 1 : i + 3].isalpha():
            out.append(ch)
            i += 1
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _json_objects(text: str) -> list[dict]:
    """Every way of reading the first JSON object in `text`: as written, then LaTeX-safe.

    Text before the object and anything after it (notes, a second object) is ignored.
    """
    start = text.find("{")
    if start < 0:
        return []
    found = []
    for variant in (text[start:], latex_safe_json(text[start:])):
        try:
            obj, _ = json.JSONDecoder().raw_decode(variant)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append(obj)
    return found


def _verdict(data: dict, candidate: Candidate, prompt_version: str) -> Verdict:
    try:
        label = Label(str(data.get("label", "")).strip().lower())
    except ValueError as exc:
        raise JudgeError(f"unknown label {data.get('label')!r}") from exc
    quote = str(data.get("quote") or "")
    if label is not Label.UNRELATED:
        if not quote_is_verbatim(quote, candidate.body):
            raise JudgeError("quote is not a verbatim substring of the theorem")
        if not quote_is_meaningful(quote, candidate.body):
            raise JudgeError(f"quote too short to be evidence: {quote!r}")
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError) as exc:
        raise JudgeError("confidence is not a number") from exc
    return Verdict(
        candidate_id=candidate.theorem_id,
        label=label,
        justification=str(data.get("justification") or "").strip(),
        quote=quote.strip(),
        confidence=confidence,
        prompt_version=prompt_version,
    )


def parse_verdict(text: str, candidate: Candidate, prompt_version: str) -> Verdict:
    """Turn the judge's raw reply into a Verdict, or raise JudgeError.

    Tries the JSON as written first, then with raw LaTeX backslashes escaped, and keeps the
    first reading that passes every check.
    """
    readings = _json_objects(text)
    if not readings:
        raise JudgeError("no JSON object in judge output")
    first_error: JudgeError | None = None
    for data in readings:
        try:
            return _verdict(data, candidate, prompt_version)
        except JudgeError as exc:
            first_error = first_error or exc
    assert first_error is not None
    raise first_error


class LLMJudge:
    """Implements interfaces.Judge."""

    def __init__(self, llm: LLMClient, prompt_version: str = DEFAULT_PROMPT_VERSION) -> None:
        self.llm = llm
        self.prompt = load_prompt(prompt_version)

    def build_prompt(self, conjecture: Conjecture, c: Candidate) -> str:
        return self.prompt.user.format(
            conjecture=conjecture.statement,
            candidate_id=c.theorem_id,
            theorem_type=c.theorem_type or "statement",
            paper_title=c.paper.title if c.paper else "unknown paper",
            paper_year=c.paper.year if c.paper and c.paper.year else "year unknown",
            theorem_body=c.body,
            slogan=c.slogan or "none",
        )

    def judge(self, conjecture: Conjecture, candidate: Candidate) -> Verdict:
        ask = getattr(self.llm, "complete_json", None) or self.llm.complete
        reply = ask(self.prompt.system, self.build_prompt(conjecture, candidate), 600)
        try:
            return parse_verdict(reply, candidate, self.prompt.version)
        except JudgeError as exc:
            exc.raw = reply
            raise
