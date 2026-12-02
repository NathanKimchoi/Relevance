"""Data classes for building our own index."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SourcePaper:
    """A paper's LaTeX source plus the metadata we know about it."""

    paper_id: str
    title: str
    latex: str
    year: int | None = None
    arxiv_id: str | None = None
    link: str | None = None


@dataclass
class Statement:
    """One theorem-like statement extracted from a paper."""

    statement_id: str  # "<paper_id>#<n>", stable for the same source text
    paper_id: str
    kind: str  # theorem, lemma, proposition, corollary, conjecture, claim
    body: str  # the statement's text (LaTeX), whitespace collapsed
    name: str | None = None  # e.g. "Theorem (Shokurov reduction)"
    label: str | None = None  # the \label{...} key, if any
