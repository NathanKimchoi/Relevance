"""Data classes shared by every part of the system.

Everything that moves between components is one of these plain dataclasses, so any
component can be replaced as long as it produces and consumes the same types.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class Label(StrEnum):
    """How a candidate theorem relates to the conjecture."""

    PROVES = "proves"
    DISPROVES = "disproves"
    IMPLIES = "implies"  # implies it only together with other known results
    PARTIAL = "partial"  # special case, weaker form, or bound
    UNRELATED = "unrelated"


class Status(StrEnum):
    """Overall status reported for a conjecture."""

    RESOLVED = "resolved"
    PARTIALLY_RESOLVED = "partially_resolved"
    NO_EVIDENCE = "no_evidence_found"


# ---------------------------------------------------------------- inputs


@dataclass
class Conjecture:
    statement: str
    source: str | None = None  # title, DOI or arXiv ID of the paper that stated it
    id: str | None = None


# ---------------------------------------------------------------- papers and theorems


@dataclass
class Paper:
    title: str
    id: str | None = None
    year: int | None = None
    link: str | None = None
    source: str | None = None
    primary_category: str | None = None
    citations: int | None = None
    journal_published: bool | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Paper | None:
        if not data:
            return None
        return cls(
            title=str(data.get("title") or ""),
            id=data.get("id"),
            year=data.get("year"),
            link=data.get("link"),
            source=data.get("source"),
            primary_category=data.get("primary_category"),
            citations=data.get("citations"),
            journal_published=data.get("journal_published"),
        )


@dataclass
class PaperRef:
    """A paper as listed by a theorem index (enough to fetch its statements)."""

    id: str
    title: str
    arxiv_id: str | None = None


@dataclass
class Work:
    """A paper as known to a citation source (OpenAlex, Semantic Scholar...)."""

    id: str
    title: str
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    cited_by_count: int | None = None


@dataclass
class Candidate:
    """A theorem that might bear on the conjecture."""

    theorem_id: str
    body: str
    name: str | None = None
    slogan: str | None = None
    theorem_type: str | None = None
    link: str | None = None
    paper: Paper | None = None
    score: float = 0.0
    retrieved_by: list[str] = field(default_factory=list)  # e.g. ["search:<q>", "citation:W1"]

    @property
    def found_by_citation(self) -> bool:
        return any(tag.startswith("citation") for tag in self.retrieved_by)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Candidate:
        return cls(
            theorem_id=str(data["theorem_id"]),
            body=str(data.get("body") or ""),
            name=data.get("name"),
            slogan=data.get("slogan"),
            theorem_type=data.get("theorem_type"),
            link=data.get("link"),
            paper=Paper.from_dict(data.get("paper")),
            score=float(data.get("score") or 0.0),
            retrieved_by=list(data.get("retrieved_by") or []),
        )


@dataclass
class RetrievalResult:
    """What a retriever returns: candidates plus plain-language notes for the report."""

    candidates: list[Candidate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- judgement and report


@dataclass
class Verdict:
    candidate_id: str
    label: Label
    justification: str
    quote: str
    confidence: float
    prompt_version: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Verdict:
        return cls(
            candidate_id=str(data["candidate_id"]),
            label=Label(data["label"]),
            justification=str(data["justification"]),
            quote=str(data["quote"]),
            confidence=float(data["confidence"]),
            prompt_version=str(data["prompt_version"]),
        )


@dataclass
class Evidence:
    """A judged candidate: the theorem plus the verdict about it."""

    candidate: Candidate
    verdict: Verdict


@dataclass
class RunStats:
    queries: list[str] = field(default_factory=list)
    candidates_found: int = 0
    candidates_judged: int = 0
    skipped_by_gate: int = 0
    rejected_verdicts: int = 0
    unrelated: int = 0
    llm_calls: int = 0
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class Report:
    """What users see. Only related evidence is listed; counts of the rest are in stats."""

    conjecture: Conjecture
    status: Status
    summary: str
    evidence: list[Evidence]
    stats: RunStats
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    """Everything one pipeline run produced, for evaluation and debugging.

    `report` is what users see; `candidates` is every merged candidate before the gate;
    `judged` is every judged candidate, including those labelled unrelated.
    """

    report: Report
    candidates: list[Candidate]
    judged: list[Evidence]
