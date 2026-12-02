"""Every implementation satisfies its Protocol.

The typed assignments below are checked by mypy (`mypy src tests`): if an implementation's
methods drift from interfaces.py, type checking fails. The runtime test checks method
names so the suite catches it too.
"""

import inspect

import pytest

from checker import interfaces as i
from checker.index.embed import HashingEmbedder
from checker.index.extract import LatexTheoremExtractor
from checker.index.local_index import LocalIndex
from checker.index.slogans import LLMSloganWriter, PlainSloganWriter
from checker.index.sources import DirectoryPaperSource
from checker.index.store import InMemoryVectorStore
from checker.judge.judge import LLMJudge
from checker.offline import FakeHttp, FakeLLM
from checker.queries import LLMQueryGenerator, StatementOnlyQueries
from checker.retrieval.citations import CitationRetriever
from checker.retrieval.search import SearchRetriever
from checker.sources.openalex import OpenAlexCitations
from checker.sources.theorem_search import TheoremSearchIndex


def _typed_assignments() -> None:  # never called; read by mypy
    http: i.HttpClient = FakeHttp()
    llm: i.LLMClient = FakeLLM()
    index: i.TheoremIndex = TheoremSearchIndex(http)
    local: i.TheoremIndex = LocalIndex.load("x.json")
    cites: i.CitationSource = OpenAlexCitations(http)
    r1: i.Retriever = SearchRetriever(index)
    r2: i.Retriever = CitationRetriever(cites, local)
    judge: i.Judge = LLMJudge(llm)
    q1: i.QueryGenerator = LLMQueryGenerator(llm)
    q2: i.QueryGenerator = StatementOnlyQueries()
    src: i.PaperSource = DirectoryPaperSource(".")
    ext: i.TheoremExtractor = LatexTheoremExtractor()
    s1: i.SloganWriter = PlainSloganWriter()
    s2: i.SloganWriter = LLMSloganWriter(llm)
    emb: i.Embedder = HashingEmbedder()
    store: i.VectorStore = InMemoryVectorStore()
    del (http, llm, index, local, cites, r1, r2, judge, q1, q2, src, ext, s1, s2, emb, store)


CASES = [
    (i.TheoremIndex, TheoremSearchIndex), (i.TheoremIndex, LocalIndex),
    (i.CitationSource, OpenAlexCitations), (i.Retriever, SearchRetriever),
    (i.Retriever, CitationRetriever), (i.Judge, LLMJudge), (i.QueryGenerator, LLMQueryGenerator),
    (i.PaperSource, DirectoryPaperSource), (i.TheoremExtractor, LatexTheoremExtractor),
    (i.SloganWriter, PlainSloganWriter), (i.SloganWriter, LLMSloganWriter),
    (i.Embedder, HashingEmbedder), (i.VectorStore, InMemoryVectorStore),
    (i.HttpClient, FakeHttp), (i.LLMClient, FakeLLM),
]


@pytest.mark.parametrize("protocol,impl", CASES, ids=lambda x: getattr(x, "__name__", ""))
def test_implementation_has_protocol_methods(protocol, impl):
    wanted = {n for n, v in vars(protocol).items() if inspect.isfunction(v)}
    missing = {n for n in wanted if not callable(getattr(impl, n, None))}
    assert not missing, f"{impl.__name__} lacks {missing}"
