"""Core data classes shared by every part of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class Label(StrEnum):
    """How a candidate theorem relates to the conjecture."""

    PROVES = "proves"
    DISPROVES = "disproves"
    IMPLIES = "implies"  # implies the conjecture only together with other known results
    PARTIAL = "partial"  # special case, weaker form, or bound
    UNRELATED = "unrelated"


class Status(StrEnum):
    """Overall status reported for a conjecture."""

    RESOLVED = "resolved"
    PARTIALLY_RESOLVED = "partially_resolved"
    NO_EVIDENCE = "no_evidence_found"


@dataclass
class Conjecture:
    statement: str
    source: str | None = None  # title, DOI or arXiv ID of the paper that stated it
    id: str | None = None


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
        return cls(**{k: data.get(k) for k in cls.__dataclass_fields__})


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
    retrieved_by: list[str] = field(default_factory=list)  # e.g. ["search:<query>", "citation"]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Candidate:
        fields = {k: data.get(k) for k in cls.__dataclass_fields__ if k != "paper"}
        fields["retrieved_by"] = list(data.get("retrieved_by") or [])
        fields["score"] = float(data.get("score") or 0.0)
        return cls(paper=Paper.from_dict(data.get("paper")), **fields)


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
            candidate_id=data["candidate_id"],
            label=Label(data["label"]),
            justification=data["justification"],
            quote=data["quote"],
            confidence=float(data["confidence"]),
            prompt_version=data["prompt_version"],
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
    conjecture: Conjecture
    status: Status
    summary: str
    evidence: list[Evidence]
    stats: RunStats
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
