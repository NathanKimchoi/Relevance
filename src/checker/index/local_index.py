"""LocalIndex: our own index, usable anywhere a TheoremIndex is expected.

Holds statements, their slogans and vectors, and paper metadata. Saved as one JSON file,
built by index.build.IndexBuilder. Pass it to the pipeline with --index-file.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from checker.index.embed import HashingEmbedder
from checker.index.models import SourcePaper, Statement
from checker.index.store import InMemoryVectorStore
from checker.interfaces import Embedder
from checker.models import Candidate, Paper, PaperRef
from checker.text import normalise_title

FORMAT_VERSION = 1


class LocalIndex:
    """Implements interfaces.TheoremIndex."""

    name = "local_index"

    def __init__(
        self,
        papers: dict[str, SourcePaper],
        statements: dict[str, Statement],
        slogans: dict[str, str],
        store: InMemoryVectorStore,
        embedder: Embedder,
    ) -> None:
        self.papers = papers
        self.statements = statements
        self.slogans = slogans
        self.store = store
        self.embedder = embedder

    # ---------------------------------------------------------------- TheoremIndex

    def search(self, query: str, n_results: int = 10) -> list[Candidate]:
        (vector,) = self.embedder.embed([query], kind="query")
        hits = self.store.search(vector, n_results)
        # Similarity <= 0 means nothing in common with the query: don't pad results with it.
        return [self._candidate(sid, f"search:{query}", s) for sid, s in hits if s > 0]

    def find_papers(self, title: str, limit: int = 3) -> list[PaperRef]:
        wanted = normalise_title(title)
        matches = [p for p in self.papers.values() if normalise_title(p.title) == wanted]
        return [PaperRef(p.paper_id, p.title, p.arxiv_id) for p in matches[:limit]]

    def statements_of(self, paper_id: str, retrieved_by: str) -> list[Candidate]:
        return [
            self._candidate(s.statement_id, retrieved_by, 0.0)
            for s in self.statements.values()
            if s.paper_id == paper_id
        ]

    # ---------------------------------------------------------------- helpers

    def _candidate(self, statement_id: str, tag: str, score: float) -> Candidate:
        s = self.statements[statement_id]
        p = self.papers.get(s.paper_id)
        return Candidate(
            theorem_id=s.statement_id,
            body=s.body,
            name=s.name,
            slogan=self.slogans.get(s.statement_id),
            theorem_type=s.kind,
            link=p.link if p else None,
            paper=Paper(title=p.title, id=p.paper_id, year=p.year, link=p.link, source="local",
                        arxiv_id=p.arxiv_id)
            if p
            else None,
            score=round(score, 4),
            retrieved_by=[tag],
        )

    # ---------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        if not isinstance(self.embedder, HashingEmbedder):
            raise NotImplementedError("Saving is implemented for HashingEmbedder indexes only")
        data: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "embedder": {"kind": "hashing", "dim": self.embedder.dim},
            "papers": [
                {k: v for k, v in asdict(p).items() if k != "latex"} for p in self.papers.values()
            ],
            "statements": [asdict(s) for s in self.statements.values()],
            "slogans": self.slogans,
            "store": self.store.to_dict(),
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> LocalIndex:
        data = json.loads(Path(path).read_text())
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported index format {data.get('format_version')}")
        if data["embedder"]["kind"] != "hashing":
            raise ValueError(f"{path}: unknown embedder {data['embedder']['kind']!r}")
        papers = {p["paper_id"]: SourcePaper(latex="", **p) for p in data["papers"]}
        statements = {s["statement_id"]: Statement(**s) for s in data["statements"]}
        return cls(
            papers=papers,
            statements=statements,
            slogans=data["slogans"],
            store=InMemoryVectorStore.from_dict(data["store"]),
            embedder=HashingEmbedder(dim=data["embedder"]["dim"]),
        )
