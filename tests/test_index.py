"""Our own index: extraction, context, slogans, embeddings, vector store, local index.

The last tests show the point of the interfaces: the same pipeline runs on our own index
instead of the Theorem Search API, with no other change.
"""

import pytest

from checker.cli import main
from checker.index.build import IndexBuilder
from checker.index.context import first_section
from checker.index.embed import HashingEmbedder
from checker.index.extract import LatexTheoremExtractor, kind_of, strip_comments
from checker.index.local_index import LocalIndex
from checker.index.models import SourcePaper, Statement
from checker.index.slogans import LLMSloganWriter, PlainSloganWriter, latex_to_plain
from checker.index.sources import DirectoryPaperSource
from checker.index.store import InMemoryVectorStore, cosine, to_bits
from checker.models import Conjecture, Label, RetrievalResult, Status, Verdict
from checker.pipeline import Pipeline
from checker.queries import StatementOnlyQueries
from checker.retrieval.citations import CitationRetriever
from checker.retrieval.search import SearchRetriever
from checker.settings import Settings
from checker.wiring import build_pipeline
from tests.conftest import FIXTURES

LATEX_DIR = FIXTURES / "latex"


def papers():
    return list(DirectoryPaperSource(LATEX_DIR).papers())


class ScriptedSlogans:
    """Stands in for LLMSloganWriter: a good slogan for the notation-heavy main theorem."""

    def write(self, statement, context):
        if statement.statement_id == "2208.10936#1":
            return "Every planar graph can be properly coloured with four colours."
        return PlainSloganWriter().write(statement, context)


def built_index(slogans=None):
    builder = IndexBuilder(LatexTheoremExtractor(), slogans or PlainSloganWriter(),
                           HashingEmbedder())
    return builder.build(papers())


# ------------------------------------------------------------------ sources and extraction


def test_directory_source_reads_title_year_and_arxiv_id():
    by_id = {p.paper_id: p for p in papers()}
    p = by_id["2208.10936"]
    assert p.title.startswith("Another proof of the four colour theorem")
    assert p.year == 2022 and p.arxiv_id == "2208.10936"
    assert p.link == "https://arxiv.org/abs/2208.10936"
    assert by_id["goldbach-demo"].arxiv_id is None


def test_extractor_finds_results_and_skips_definitions_comments_fragments():
    paper = next(p for p in papers() if p.paper_id == "2208.10936")
    found = LatexTheoremExtractor().extract(paper)
    assert [(s.kind, s.name) for s in found] == [
        ("theorem", "Main Theorem (Four colour theorem)"),
        ("lemma", "Lemma"),
        ("corollary", "Corollary"),
    ]
    assert found[1].label == "lem:degree" and "\\label" not in found[1].body
    assert [s.statement_id for s in found] == ["2208.10936#1", "2208.10936#2", "2208.10936#3"]


def test_extractor_default_environments_and_optional_names():
    paper = SourcePaper("p", "T", r"""
        \begin{theorem*}Every bounded monotone sequence converges.\end{theorem*}
        \begin{proposition}[Sieve bound] At least c N over log squared N.\end{proposition}
        \begin{remark}Not a result, skipped.\end{remark}""")
    found = LatexTheoremExtractor().extract(paper)
    assert [(s.kind, s.name) for s in found] == [("theorem", "Theorem"),
                                                 ("proposition", "Proposition (Sieve bound)")]


@pytest.mark.parametrize("env,display,kind", [
    ("thm", "Theorem", "theorem"), ("lem", "Lemma", "lemma"),
    ("mainthm", "Main Theorem", "theorem"), ("conj", "Conjecture", "conjecture"),
    ("defn", "Definition", None), ("rem", "Remark", None),
])
def test_kind_of(env, display, kind):
    assert kind_of(env, display) == kind


def test_strip_comments_keeps_escaped_percent():
    assert strip_comments("50\\% of graphs % a comment") == "50\\% of graphs "


def test_first_section_is_the_introduction():
    paper = next(p for p in papers() if p.paper_id == "2208.10936")
    context = first_section(paper.latex)
    assert context.startswith("\\section{Introduction}") and "chromatic number" in context
    assert "Reducible configurations" not in context
    assert first_section(r"\begin{abstract}Just this.\end{abstract}") == "Just this."


# ------------------------------------------------------------------ slogans and embeddings


def test_latex_to_plain():
    plain = latex_to_plain(r"Every planar graph $G$ satisfies $\chi(G) \leq 4$ and \emph{more}.")
    assert plain == "Every planar graph G satisfies (G) <= 4 and more."


def test_llm_slogan_writer_sends_context_and_falls_back_when_empty():
    seen = {}

    class LLM:
        model = "x"

        def complete(self, system, prompt, max_tokens=1024):
            seen["prompt"] = prompt
            return reply

    s = Statement("p#1", "p", "lemma", r"$G$ has a vertex of degree at most $5$.")
    reply = "  Every planar graph has a vertex of small degree.  "
    assert LLMSloganWriter(LLM()).write(s, "We write chi for...") == (
        "Every planar graph has a vertex of small degree.")
    assert "We write chi for" in seen["prompt"] and "Lemma:" in seen["prompt"]
    reply = ""
    assert LLMSloganWriter(LLM()).write(s, "") == "G has a vertex of degree at most 5 ."


def test_hashing_embedder_is_deterministic_unit_length_and_meaningful():
    e = HashingEmbedder(dim=256)
    a, b, c = e.embed(["planar graph four colours", "four colours planar graph",
                       "groups of odd order are solvable"])
    assert e.embed(["planar graph four colours"])[0] == a
    assert abs(cosine(a, a) - 1.0) < 1e-9
    assert cosine(a, b) > cosine(a, c)


# ------------------------------------------------------------------ vector store


def test_vector_store_shortlist_then_cosine():
    store = InMemoryVectorStore(shortlist_factor=1, min_shortlist=2)
    store.add(["x", "y", "z"], [[1.0, 0.0], [0.6, 0.8], [-1.0, 0.0]])
    assert [i for i, _ in store.search([1.0, 0.0], k=2)] == ["x", "y"]
    assert store.search([1.0, 0.0], k=0) == [] and InMemoryVectorStore().search([1.0], 3) == []
    assert to_bits([0.5, -0.1, 0.2]) == 0b101
    with pytest.raises(ValueError):
        store.add(["a"], [])


# ------------------------------------------------------------------ local index


def test_build_report_and_search():
    index, report = built_index()
    assert report.papers == 2 and report.statements == 5
    top = index.search("planar graph has a vertex of degree at most five", n_results=1)[0]
    assert top.theorem_id == "2208.10936#2" and top.theorem_type == "lemma"
    assert top.paper.title.startswith("Another proof") and top.paper.year == 2022
    assert top.link == "https://arxiv.org/abs/2208.10936"


def test_search_drops_results_with_nothing_in_common():
    index, _ = built_index()
    results = index.search("vertex of degree at most five", n_results=5)
    assert results and all(c.score > 0 for c in results)
    assert index.search("zzzz qqqq", n_results=5) == []


def test_why_slogans_matter():
    """The main theorem says chi(G) <= 4 in symbols. A plain-text 'slogan' can't connect
    that to a query about four colours; a written slogan can. This is the paper's main
    finding (slogans vs raw LaTeX) in miniature."""
    query = "planar graph four colours"
    plain, _ = built_index()
    written, _ = built_index(ScriptedSlogans())
    assert plain.search(query, 1)[0].theorem_id != "2208.10936#1"
    assert written.search(query, 1)[0].theorem_id == "2208.10936#1"


def test_find_papers_and_statements_of():
    index, _ = built_index()
    (ref,) = index.find_papers("On the Representation of Large Even Integers")
    assert ref.id == "goldbach-demo"
    cands = index.statements_of(ref.id, "citation:W1")
    assert len(cands) == 2 and all(c.retrieved_by == ["citation:W1"] for c in cands)


def test_save_and_load_round_trip(tmp_path):
    index, _ = built_index()
    path = tmp_path / "index.json"
    index.save(path)
    loaded = LocalIndex.load(path)
    q = "large even integer prime plus two prime factors"
    assert [c.theorem_id for c in loaded.search(q, 3)] == [c.theorem_id for c in index.search(q, 3)]
    bad = tmp_path / "bad.json"
    bad.write_text('{"format_version": 99}')
    with pytest.raises(ValueError, match="unsupported index format"):
        LocalIndex.load(bad)


# ------------------------------------------------------------------ swapping the index


class KeywordJudge:
    """A Judge that needs no LLM: 'proves' if the theorem bounds the chromatic number by 4."""

    def judge(self, conjecture, candidate):
        if r"\leq 4" in candidate.body:
            return Verdict(candidate.theorem_id, Label.PROVES, "chi <= 4", r"\leq 4", 0.9, "kw")
        return Verdict(candidate.theorem_id, Label.UNRELATED, "", "", 0.9, "kw")


def test_same_pipeline_runs_on_our_own_index():
    index, _ = built_index(ScriptedSlogans())
    pipeline = Pipeline(StatementOnlyQueries(), [SearchRetriever(index)], KeywordJudge())
    report = pipeline.run(Conjecture("Every planar graph can be coloured with four colours")).report
    assert report.status is Status.RESOLVED
    paper = report.evidence[0].candidate.paper
    assert paper is not None and paper.source == "local"


def test_citation_path_works_with_our_own_index():
    index, _ = built_index()

    class Citations:
        def find_work(self, source):
            from checker.models import Work

            return Work("W0", "Goldbach letter")

        def citing_works(self, work, limit, order):
            from checker.models import Work

            return [Work("W1", "On the representation of large even integers")], 1

    result: RetrievalResult = CitationRetriever(Citations(), index).retrieve(
        Conjecture("Goldbach", source="letter"), [])
    assert {c.theorem_id for c in result.candidates} == {"goldbach-demo#1", "goldbach-demo#2"}


def test_cli_builds_index_and_checks_with_it(tmp_path, capsys):
    out = tmp_path / "idx.json"
    assert main(["index", "build", str(LATEX_DIR), "--out", str(out)]) == 0
    assert "Indexed 5 statements from 2 papers" in capsys.readouterr().err
    pipeline = build_pipeline(Settings(), offline=True, index_file=out)
    assert pipeline.retrievers[0].index.name == "local_index"  # type: ignore[attr-defined]
    assert main(["search", "planar four colours", "--index-file", str(out), "-n", "1"]) == 0
    assert "Another proof" in capsys.readouterr().out
