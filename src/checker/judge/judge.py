"""Judge each candidate theorem against the conjecture with an LLM.

Safeguards:
- Strict JSON output with a fixed label set.
- The quote must be a verbatim substring of the theorem text, so every verdict points
  at real evidence. Verdicts that fail this are rejected, not repaired.
- A cheap relevance gate limits how many candidates reach the LLM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from checker.llm.client import LLMClient
from checker.models import Candidate, Conjecture, Label, Verdict

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT_VERSION = "v1"


@dataclass
class Prompt:
    version: str
    system: str
    user: str


def load_prompt(version: str = DEFAULT_PROMPT_VERSION) -> Prompt:
    text = (PROMPTS_DIR / f"{version}.md").read_text()
    match = re.search(r"## system\n(.*?)\n## user\n(.*)", text, re.DOTALL)
    if not match:
        raise ValueError(f"Prompt {version} must have '## system' and '## user' sections")
    return Prompt(version, match.group(1).strip(), match.group(2).strip())


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quote_is_verbatim(quote: str, body: str) -> bool:
    """True if `quote` appears in `body`, ignoring differences in whitespace only."""
    q = _squash(quote)
    return bool(q) and q in _squash(body)


class JudgeError(ValueError):
    pass


def parse_verdict(text: str, candidate: Candidate, prompt_version: str) -> Verdict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise JudgeError("no JSON object in judge output")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"invalid JSON: {exc}") from exc
    try:
        label = Label(str(data.get("label", "")).strip().lower())
    except ValueError as exc:
        raise JudgeError(f"unknown label {data.get('label')!r}") from exc
    quote = str(data.get("quote", ""))
    if label is not Label.UNRELATED and not quote_is_verbatim(quote, candidate.body):
        raise JudgeError("quote is not a verbatim substring of the theorem")
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError) as exc:
        raise JudgeError("confidence is not a number") from exc
    return Verdict(
        candidate_id=candidate.theorem_id,
        label=label,
        justification=str(data.get("justification", "")).strip(),
        quote=quote.strip(),
        confidence=confidence,
        prompt_version=prompt_version,
    )


class Judge:
    def __init__(self, llm: LLMClient, prompt_version: str = DEFAULT_PROMPT_VERSION) -> None:
        self.llm = llm
        self.prompt = load_prompt(prompt_version)

    def build_prompt(self, conjecture: Conjecture, c: Candidate) -> str:
        return self.prompt.user.format(
            conjecture=conjecture.statement,
            candidate_id=c.theorem_id,
            theorem_type=c.theorem_type or "statement",
            paper_title=c.paper.title if c.paper else "unknown paper",
            paper_year=(c.paper.year if c.paper and c.paper.year else "year unknown"),
            theorem_body=c.body,
            slogan=c.slogan or "none",
        )

    def judge(self, conjecture: Conjecture, candidate: Candidate) -> Verdict:
        text = self.llm.complete(self.prompt.system, self.build_prompt(conjecture, candidate), 600)
        return parse_verdict(text, candidate, self.prompt.version)


def relevance_gate(
    candidates: list[Candidate], max_candidates: int = 30, min_score: float = 0.0
) -> tuple[list[Candidate], int]:
    """Keep the best-scoring candidates for the (costly) judge.

    Candidates found by citation tracking are always kept ahead of search-only ones up to
    the limit, because a citing paper is strong evidence of relevance even with a low
    text-similarity score. Returns (kept, number skipped).
    """
    def priority(c: Candidate) -> tuple[int, float]:
        cited = any(tag.startswith("citation") for tag in c.retrieved_by)
        return (1 if cited else 0, c.score)

    eligible = [c for c in candidates if c.score >= min_score or c.score == 0.0]
    ranked = sorted(eligible, key=priority, reverse=True)
    kept = ranked[:max_candidates]
    return kept, len(candidates) - len(kept)
