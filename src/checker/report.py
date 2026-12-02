"""Render a Report for people (Markdown) or programs (JSON).

What a reader must never miss is at the top: the status in plain words, and a problems
banner whenever any part of the check failed.
"""

from __future__ import annotations

import json
from typing import Any

from checker.models import Candidate, Report, Status, Work
from checker.status import DEFAULT_THRESHOLDS

STATUS_TEXT = {
    Status.PROVED.value: "Appears proved",
    Status.DISPROVED.value: "Appears disproved",
    Status.CONFLICTING.value: "Conflicting evidence",
    Status.PARTIALLY_RESOLVED.value: "Partial results found",
    Status.NO_EVIDENCE.value: "No evidence found",
    Status.INCOMPLETE.value: "Check incomplete",
    Status.CHECK_FAILED.value: "Check failed",
}

DISCLAIMER = (
    "Verdicts are LLM judgements from single theorem statements: read the quoted statement "
    "and its hypotheses. Coverage is mostly arXiv. \"No evidence found\" does not mean the "
    "conjecture is open or that a result is new."
)


def confidence_words(confidence: float) -> str:
    """Plain-language band, aligned with the status thresholds in status.py (0.7 / 0.5), so
    a verdict that makes the headline "proved" is always at least "high". The numbers are the
    model's own, not calibrated probabilities."""
    t = DEFAULT_THRESHOLDS
    if confidence >= t.resolve:
        return "high"
    if confidence >= t.partial:
        return "medium"
    return "low"


def paper_facts(c: Candidate) -> list[str]:
    """Short facts that help judge how much to trust the source."""
    p = c.paper
    if p is None:
        return ["unknown paper"]
    facts = []
    if p.arxiv_id:
        facts.append(f"arXiv {p.arxiv_id}")
    elif p.source:
        facts.append(p.source)
    if p.journal_published is True:
        facts.append("published in a journal")
    elif p.journal_published is False:
        facts.append("preprint, not journal-published")
    if p.citations is not None:
        facts.append(f"{p.citations} citation{'s' if p.citations != 1 else ''}")
    return facts


def safe_link(url: str | None) -> str | None:
    """Only http(s) links are shown; anything else from an API is dropped."""
    return url if url and url.lower().startswith(("https://", "http://")) else None


def problems(report: Report) -> list[str]:
    s = report.stats
    out = []
    if s.failed_sources:
        out.append(f"These sources could not be searched: {', '.join(s.failed_sources)}.")
    if s.judge_errors:
        out.append(f"{s.judge_errors} candidates could not be judged (errors or cost limit).")
    if s.rejected_verdicts:
        out.append(f"{s.rejected_verdicts} judge answers were unusable and were discarded.")
    if s.fatal_error:
        out.insert(0, s.fatal_error)
    if out or report.status.is_failure:
        out.append("Details are under Run details. Rerunning is free for everything cached.")
    return out


def to_dict(report: Report) -> dict[str, Any]:
    data = report.to_dict()
    data["status_text"] = STATUS_TEXT[report.status.value]
    data["complete"] = report.stats.complete
    data["problems"] = problems(report)
    return data


def to_json(report: Report) -> str:
    return json.dumps(to_dict(report), indent=2, ensure_ascii=False)


def _lead_line(w: Work) -> str:
    bits = [str(w.year)] if w.year else []
    if w.venue:
        bits.append(w.venue)
    if w.cited_by_count is not None:
        bits.append(f"{w.cited_by_count} citations")
    link = safe_link(w.link)
    title = f"[{w.title}]({link})" if link else w.title
    return f"- {title}" + (f" ({', '.join(bits)})" if bits else "")


def to_markdown(report: Report) -> str:
    r = report
    lines = ["# Conjecture check", "", f"**Conjecture:** {r.conjecture.statement}"]
    if r.conjecture.source:
        lines.append(f"**Source paper:** {r.conjecture.source}")
    lines += ["", f"## {STATUS_TEXT[r.status.value]}", "", r.summary, ""]

    issues = problems(r)
    if issues:
        lines += ["> **Problems with this check:**"] + [f"> - {p}" for p in issues] + [""]

    lines += ["## Evidence", ""]
    if not r.evidence:
        lines.append("No related theorems were found among those judged.")
    for i, e in enumerate(r.evidence, 1):
        c, v = e.candidate, e.verdict
        paper = c.paper.title if c.paper else "unknown paper"
        year = f" ({c.paper.year})" if c.paper and c.paper.year else ""
        name = f"{c.name}, " if c.name else ""
        link = safe_link(c.link)
        lines += [
            f"### {i}. {v.label.value.upper()}, {confidence_words(v.confidence)} confidence "
            f"({v.confidence:.2f})",
            "",
            f"{name}*{paper}*{year}" + (f" — [link]({link})" if link else ""),
            "",
            f"Source: {', '.join(paper_facts(c))}",
            "",
            f"> {c.body}",
            "",
            f"**Key phrase:** “{v.quote}”",
            "",
            f"**Why:** {v.justification}",
            "",
            f"Found by: {', '.join(c.retrieved_by)} · judge prompt {v.prompt_version}",
            "",
        ]

    if r.leads:
        lines += [
            "## Papers to check by hand",
            "",
            "These cite the source paper but are not in the theorem index (often journal-only), "
            "so their theorems were not read. A resolution may be among them.",
            "",
        ] + [_lead_line(w) for w in r.leads] + [""]

    s = r.stats
    lines += [
        "## Run details",
        "",
        f"- Queries: {'; '.join(s.queries)}",
        f"- Candidates found: {s.candidates_found}, judged: {s.candidates_judged}, "
        f"skipped by gate: {s.skipped_by_gate}, unrelated: {s.unrelated}, "
        f"unusable judge answers: {s.rejected_verdicts}, judge errors: {s.judge_errors}",
        f"- LLM calls: {s.llm_calls}",
    ]
    lines += [f"- Note: {n}" for n in s.notes]
    lines += [f"- Error: {e}" for e in s.errors]
    lines += ["", f"_Generated {r.created_at}. {DISCLAIMER}_"]
    return "\n".join(lines) + "\n"
