"""Render a Report as Markdown or JSON."""

from __future__ import annotations

import json

from checker.models import Report

STATUS_TEXT = {
    "resolved": "Likely resolved",
    "partially_resolved": "Partial results found",
    "no_evidence_found": "No evidence found",
}


def to_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)


def to_markdown(report: Report) -> str:
    r = report
    lines = [
        "# Conjecture check",
        "",
        f"**Conjecture:** {r.conjecture.statement}",
    ]
    if r.conjecture.source:
        lines.append(f"**Source paper:** {r.conjecture.source}")
    lines += [
        "",
        f"## Status: {STATUS_TEXT[r.status.value]}",
        "",
        r.summary,
        "",
        "## Evidence",
        "",
    ]
    if not r.evidence:
        lines.append("No related theorems were found.")
    for i, e in enumerate(r.evidence, 1):
        c, v = e.candidate, e.verdict
        paper = c.paper.title if c.paper else "unknown paper"
        year = f" ({c.paper.year})" if c.paper and c.paper.year else ""
        name = f"{c.name}, " if c.name else ""
        lines += [
            f"### {i}. {v.label.value.upper()} (confidence {v.confidence:.2f})",
            "",
            f"{name}*{paper}*{year}" + (f" — [link]({c.link})" if c.link else ""),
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
    s = r.stats
    lines += [
        "## Run details",
        "",
        f"- Queries: {'; '.join(s.queries)}",
        f"- Candidates found: {s.candidates_found}, judged: {s.candidates_judged}, "
        f"skipped by gate: {s.skipped_by_gate}, unrelated: {s.unrelated}, "
        f"rejected judge outputs: {s.rejected_verdicts}",
        f"- LLM calls: {s.llm_calls}",
    ]
    lines += [f"- Note: {n}" for n in s.notes]
    lines += [f"- Error: {e}" for e in s.errors]
    lines += ["", f"_Generated {r.created_at}. Verdicts are LLM judgements: check the evidence._"]
    return "\n".join(lines) + "\n"
