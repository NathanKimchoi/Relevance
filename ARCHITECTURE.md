# Architecture

How the code is organised, and how to add the parts we skipped by using the Theorem
Search API. Read `src/checker/interfaces.py` next: it lists every swappable part.

## The one rule

**Components talk only through the interfaces in `interfaces.py`, and only `wiring.py`
chooses which implementation is used.** So replacing a part means writing one class and
changing one line in `wiring.py`; the pipeline, report, CLI, web page and evaluation stay
the same.

## Layers

```
cli.py, web/app.py, eval/run_eval.py      entry points: parse input, print output
          |
wiring.py                                 builds a Pipeline from Settings (the only place
          |                               that picks implementations)
pipeline.py                               queries -> retrieve -> merge -> gate -> judge -> status
          |
queries.py  retrieval/  judge/  status.py stages, each depending only on interfaces
          |
sources/                                  adapters for outside services (APIs)
index/                                    our own index (replaces sources/theorem_search.py)
          |
models.py  interfaces.py  text.py  cache.py  http.py  settings.py  llm/   shared basics
```

Lower layers never import higher ones. `models.py` holds every data type passed between
components; nothing passes raw API JSON beyond `sources/`.

## One run, step by step

| Step | Code | Interface | Today's implementation |
| --- | --- | --- | --- |
| 1. Search queries from the conjecture | `queries.py` | `QueryGenerator` | `LLMQueryGenerator` |
| 2a. Text search | `retrieval/search.py` | `Retriever` over a `TheoremIndex` | Theorem Search API |
| 2b. Papers citing the source | `retrieval/citations.py` | `Retriever` over `CitationSource` + `TheoremIndex` | OpenAlex + Theorem Search |
| 3. Expand (optional) | `retrieval/dependencies.py` | `CandidateExpander` over a `StatementGraph` | off by default |
| 4. Merge duplicates | `retrieval/merge.py` | — | — |
| 5. Pick what to judge | `judge/gate.py` | — | both-path first, then search and citation queues alternate; citing papers ranked by title (proof/counterexample/conjecture words) and take turns, main theorems before lemmas, ≤3 per paper |
| 6. Judge each candidate | `judge/judge.py` | `Judge` | `LLMJudge` + `prompts/v2.md` |
| 7. Overall status | `status.py` | — | proved / disproved / conflicting / partial / no evidence / incomplete / check failed |
| 8. Report | `report.py` | — | Markdown / JSON, problems banner, papers to check by hand |

`Pipeline.run` returns a `RunResult`: the user-facing `Report`, plus every candidate, the
gate's order and every verdict (including "unrelated") for evaluation and debugging. It also
takes a `progress` callback, which the web page uses to show the current stage.

## Error handling

Nothing that goes wrong inside a stage stops the run, and a run where something failed can
never be reported as "no evidence found".

- Retrievers isolate failures per query and per citing paper; a retriever is "failed" only
  when nothing worked (`RetrievalResult.failed`). Partial failures go in `errors`.
- Unusable judge output raises `JudgeError` (counted as `rejected_verdicts`); any other judge
  exception (network, provider) is caught per candidate (counted as `judge_errors`).
- `RunStats.complete` is false when a source failed or a candidate went unjudged;
  `status.decide_status` then returns `incomplete` or `check_failed` instead of "no evidence".
- HTTP: 429/5xx and connection errors are retried 3 times with growing waits; 404 becomes
  `NotFound` (treated as "not found", not as a failure).
- Cost: `Budget` caps real LLM calls per run; the CLI and evaluation refuse to start when
  the worst case is above the limit.
- Setup problems (missing key) raise `RuntimeError` with a message saying what to set.

## Adding the parts we skipped (the API does them today)

Each recipe is self-contained. Write the class, add tests next to the existing ones in
`tests/`, add it to `tests/test_interfaces.py`, then switch it on in `wiring.py` or
`cli.py`.

| To add | Write a class implementing | Put it in | First version already there |
| --- | --- | --- | --- |
| arXiv bulk reader | `PaperSource.papers()` | `index/sources.py` | `DirectoryPaperSource` (.tex folder) |
| Better theorem extraction (plasTeX) | `TheoremExtractor.extract()` | `index/extract.py` | `LatexTheoremExtractor` (regex) |
| LLM slogans at scale | `SloganWriter.write()` | `index/slogans.py` | `LLMSloganWriter`, `PlainSloganWriter` |
| Real embedding model (Qwen3-Embedding) | `Embedder.embed()` | `index/embed.py` | `HashingEmbedder` (toy) |
| pgvector store | `VectorStore.add()/search()` | `index/store.py` | `InMemoryVectorStore` |
| Dependency graph (own index) | `StatementGraph.neighbours()` on `LocalIndex` | `index/local_index.py` | `DependencyExpander` + Theorem Search version exist |
| Second citation source (Semantic Scholar) | `CitationSource` | `sources/` | `OpenAlexCitations` |
| A different judge (e.g. two models voting) | `Judge.judge()` | `judge/` | `LLMJudge` |
| Judge prompt v2 | add `judge/prompts/v2.md` | — | set `CHECKER_JUDGE_PROMPT=v2` |

Then: `checker index build <folder> --out index.json` and `checker check ... --index-file
index.json` run the whole tool on our own index. `tests/test_index.py` shows this working
offline, including the paper's main lesson: plain-text slogans miss notation-heavy
theorems that written slogans catch (`test_why_slogans_matter`).

Persisting an index with a real embedder: `LocalIndex.save/load` currently stores the
`HashingEmbedder` settings only. When adding a model embedder, add its name and settings to
the saved `"embedder"` block and to `LocalIndex.load`.

## Checks

```
pytest        # 157 tests, no network
ruff check .  # style and common bugs
mypy          # types, including that every implementation matches its interface
```

CI runs all three on every push.
