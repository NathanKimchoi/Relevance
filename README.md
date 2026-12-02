# Conjecture checker (MVP)

Type a math conjecture; get back whether the literature appears to settle it, with the exact
theorems and papers as evidence.

```
conjecture ──► query generator (LLM) ──► Theorem Search API ─┐
          └──► source paper ──► OpenAlex citing papers ───────┴─► merge ─► relevance gate
                                                                       ─► LLM judge ─► report
```

- **Two retrieval paths.** Search finds theorems that *resemble* the conjecture; citation
  tracking finds papers that *cite* the paper that stated it, however they phrase the result.
- **A judge with receipts.** Each candidate is labelled `proves`, `disproves`, `implies`,
  `partial` or `unrelated`, and must quote the theorem verbatim, or the verdict is thrown out.
- **Honest "no".** Weak evidence gives "no evidence found", never a guess.

## Quick start (no keys needed)

```bash
pip install -e ".[dev]"
pytest                                   # 39 tests, no network
checker check --offline "Every planar graph can be properly colored with four colors."
checker check --offline "Every even integer greater than 2 is the sum of two primes." \
    --source "[demo] Letter on sums of primes"
python -m eval.run_eval --split dev --offline
CHECKER_OFFLINE=1 python -m checker.web.app   # then open http://127.0.0.1:5000
```

`--offline` uses a tiny built-in demo world (`src/checker/offline.py`); its paper titles are
marked `[demo]` and are not real citations.

## Running for real

1. `cp .env.example .env` and fill in an LLM key (`ANTHROPIC_API_KEY`, or
   `CHECKER_LLM_PROVIDER=openai` with `OPENAI_API_KEY` and `OPENAI_MODEL`) and
   `OPENALEX_EMAIL`.
2. Check a conjecture:
   ```bash
   checker check "Every sufficiently large even number is the sum of two primes" \
       --source "10.xxxx/your-doi-or-paper-title" --out reports/goldbach.md
   ```
3. Raw search results only: `checker search "planar graphs are 4-colorable"`.

Every API response is cached in `.cache/`, so reruns are free and results reproducible.
The tool prints an upper bound on LLM calls before running and refuses runs above
`CHECKER_MAX_LLM_CALLS` (default 500).

**Before running at scale:** the Theorem Search API docs don't state rate limits or terms
of use. Email the authors (UW Math AI Lab) first.

## Layout

| Path | What it does |
| --- | --- |
| `src/checker/models.py` | Data classes: Conjecture, Candidate, Verdict, Report |
| `src/checker/retrieval/theorem_search.py` | Theorem Search API client (M1) |
| `src/checker/queries.py` | LLM turns the conjecture into slogan-style queries (M1) |
| `src/checker/retrieval/citations.py` | OpenAlex citation tracker (M2) |
| `src/checker/judge/` | Judge and versioned prompts (M3) |
| `src/checker/pipeline.py`, `report.py`, `cli.py` | Pipeline, status rules, report, CLI (M4) |
| `eval/` | Benchmark format and evaluation harness (M5) |
| `src/checker/web/` | One-page web demo (M6) |
| `src/checker/offline.py` | Fake APIs and demo data for tests and `--offline` |

## Status rules

- **Likely resolved:** a `proves` or `disproves` verdict with confidence ≥ 0.7
  (both present → flagged as conflicting, needs human review).
- **Partial results found:** any non-unrelated verdict with confidence ≥ 0.5.
- **No evidence found:** otherwise. This does not mean the conjecture is open.

Thresholds live in `PipelineConfig` in `pipeline.py`.

## Known limitations

- Partly checked against the live APIs (see `LIVE_TEST_NOTES.md`): response layouts for
  Theorem Search's `/graph/embedding`, `/paper-search` and `/graph/paper` and OpenAlex's
  search and citation queries are verified and recorded in `tests/fixtures/`. Not yet run live:
  `POST /search`, the LLM calls, and a full pipeline run.
- Theorem Search covers mostly arXiv; journal-only results can be missed.
- Citation tracking works best with a DOI; title search can match the wrong paper.
- The judge sees one theorem at a time, so results needing several lemmas combined are missed.
- Verdicts are LLM judgements. Check the evidence.
