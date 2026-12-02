"""Build a LocalIndex: papers -> statements -> slogans -> vectors -> store.

Each step is a component from interfaces.py, so any step can be upgraded alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from checker.index.context import first_section
from checker.index.local_index import LocalIndex
from checker.index.models import SourcePaper, Statement
from checker.index.store import InMemoryVectorStore
from checker.interfaces import Embedder, SloganWriter, TheoremExtractor


@dataclass
class BuildReport:
    papers: int = 0
    papers_without_statements: list[str] = field(default_factory=list)
    statements: int = 0


class IndexBuilder:
    def __init__(
        self,
        extractor: TheoremExtractor,
        slogan_writer: SloganWriter,
        embedder: Embedder,
        batch_size: int = 64,
    ) -> None:
        self.extractor = extractor
        self.slogan_writer = slogan_writer
        self.embedder = embedder
        self.batch_size = batch_size

    def build(self, papers: Iterable[SourcePaper]) -> tuple[LocalIndex, BuildReport]:
        report = BuildReport()
        paper_map: dict[str, SourcePaper] = {}
        statements: dict[str, Statement] = {}
        slogans: dict[str, str] = {}

        for paper in papers:
            report.papers += 1
            paper_map[paper.paper_id] = paper
            found = self.extractor.extract(paper)
            if not found:
                report.papers_without_statements.append(paper.paper_id)
                continue
            context = first_section(paper.latex)
            for s in found:
                statements[s.statement_id] = s
                slogans[s.statement_id] = self.slogan_writer.write(s, context)

        store = InMemoryVectorStore()
        ids = list(statements)
        for start in range(0, len(ids), self.batch_size):
            batch = ids[start : start + self.batch_size]
            store.add(batch, self.embedder.embed([slogans[i] for i in batch], kind="document"))
        report.statements = len(statements)
        return LocalIndex(paper_map, statements, slogans, store, self.embedder), report
