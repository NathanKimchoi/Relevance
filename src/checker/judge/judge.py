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
DEFAULT_PROMPT_VERSION = "v1"


class JudgeError(ValueError):
    """The judge's output can't be used. The pipeline skips the candidate and counts it."""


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


def quote_is_verbatim(quote: str, body: str) -> bool:
    """True if `quote` appears in `body`, ignoring differences in whitespace only."""
    q = collapse_whitespace(quote)
    return bool(q) and q in collapse_whitespace(body)


def parse_verdict(text: str, candidate: Candidate, prompt_version: str) -> Verdict:
    """Turn the judge's raw reply into a Verdict, or raise JudgeError."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise JudgeError("no JSON object in judge output")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise JudgeError("judge output is not a JSON object")

    try:
        label = Label(str(data.get("label", "")).strip().lower())
    except ValueError as exc:
        raise JudgeError(f"unknown label {data.get('label')!r}") from exc

    quote = str(data.get("quote") or "")
    if label is not Label.UNRELATED and not quote_is_verbatim(quote, candidate.body):
        raise JudgeError("quote is not a verbatim substring of the theorem")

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
        reply = self.llm.complete(self.prompt.system, self.build_prompt(conjecture, candidate), 600)
        return parse_verdict(reply, candidate, self.prompt.version)
