# Conjecture checker (MVP)

Type a math conjecture; get back whether the literature appears to settle it, with the exact
theorems and papers as evidence.

```
conjecture ──► query generator (LLM) ──► theorem index (Theorem Search API) ─┐
          └──► source paper ──► OpenAlex citing papers ──► their statements ─┴─► merge
             ─► [dependency expansion] ─► relevance gate ─► LLM judge ─► status ─► report
```

After an outside review graded the first version D+, every fixable finding was addressed:
see **REVIEW_RESPONSE.md**.

- **Two retrieval paths.** Search finds theorems that *resemble* the conjecture; citation
  tracking finds papers that *cite* the paper that stated it, however they word the result.
- **A judge with receipts.** Each candidate is labelled `proves`, `disproves`, `implies`,
  `partial` or `unrelated`, and must quote the theorem verbatim, or the verdict is dropped.
- **Honest "no".** Weak evidence gives "no evidence found", never a guess.
- **Built to grow.** Every part sits behind an interface (`src/checker/interfaces.py`), and
  first versions of our own index (extraction, slogans, embeddings, vector store) already
  plug in where the Theorem Search API does. See **ARCHITECTURE.md**.

## Quick start (no keys needed)

```bash
pip install -e ".[dev]"
pytest && ruff check . && mypy          # 157 tests, no network
checker check --offline "Every planar graph can be properly colored with four colors."
checker check --offline "Every even integer greater than 2 is the sum of two primes." \
    --source "[demo] Letter on sums of primes"
python -m eval.run_eval --split dev --offline
CHECKER_OFFLINE=1 python -m checker.web.app   # then open http://127.0.0.1:5000
```

`--offline` uses a tiny built-in demo world (`src/checker/offline.py`): fake APIs and a
scripted judge. Its paper titles are marked `[demo]` and are not real citations. The scripted
judge only knows the demo world's theorems, so combining `--offline` with `--index-file`
labels everything "unrelated"; that is expected.

## Running for real

1. `cp .env.example .env`, then set an LLM key (`ANTHROPIC_API_KEY`, or
   `CHECKER_LLM_PROVIDER=openai` with `OPENAI_API_KEY` and `OPENAI_MODEL`) and `OPENALEX_EMAIL`.
2. Check a conjecture (the source can be a DOI, an arXiv ID or a title):
   ```bash
   checker check "For every finite set X and every nontrivial increasing family F of subsets \
   of X, the threshold of F is at most K q(F) log l(F) for a universal constant K." \
       --source "Thresholds and Expectation Thresholds" --out reports/kahn-kalai.md
   ```
3. Raw search results only: `checker search "planar graphs are 4-colorable"`.

Every API and LLM response is cached in `.cache/`, so reruns are free and reproducible
(citation lists are refetched after 30 days). The tool prints the worst-case number of LLM
calls first and refuses runs above `CHECKER_MAX_LLM_CALLS` (default 500).

**Before running at scale:** the Theorem Search API docs state no rate limits or terms of
use. Email the authors (UW Math AI Lab) first.

## Our own index (first version)

```bash
checker index build path/to/tex-files --out index.json            # plain-text slogans, free
checker index build path/to/tex-files --out index.json --slogans llm   # LLM slogans
checker search "vertex of degree at most five" --index-file index.json
checker check "..." --index-file index.json
```

One `.tex` file per paper; the file name is the paper ID (use the arXiv ID when there is one).
The embedder is a toy (word hashing), so this is for testing the pipeline, not for quality
yet. ARCHITECTURE.md lists how to swap in a real embedding model and pgvector.

## Statuses

| Status | Meaning |
| --- | --- |
| Appears proved / Appears disproved | a `proves` / `disproves` verdict with confidence ≥ 0.7 |
| Conflicting evidence | confident verdicts both ways: a person must check |
| Partial results found | special cases, weaker forms or steps towards it (confidence ≥ 0.5) |
| No evidence found | every source worked and nothing relevant was found (not "open", not "new") |
| Check incomplete | nothing found, but some source or judgement failed: rerun |
| Check failed | no source could be searched |

Any problem during a check is listed in a "Problems with this check" box at the top of the
report. The CLI exits 0 when the check ran, 2 for bad input or setup, and 3 when it failed
or was incomplete. Reports also list **papers to check by hand**: papers citing the source
that aren't in the theorem index (often journal-only), most cited first.

Thresholds are in `status.py`; tune them on the benchmark's dev split.

## Web page and API

`python -m checker.web.app` serves a page where checks run in the background with live
progress, maths is rendered, and each verdict has "Is this verdict right?" buttons (saved to
`feedback/feedback.jsonl`). For scripts and AI agents:

```
POST /api/check  {"statement": "...", "source": "..."}   -> report JSON (waits)
POST /api/jobs   same body                              -> {"job": id}
GET  /api/jobs/<id>                                     -> {"done", "stage", "report"}
```

## Testing on real conjectures

1. Verify `eval/drafts/first_test_set.json` (8 conjectures chosen to probe different failure
   modes), with two people per item, and copy verified items into `eval/benchmark/`.
2. Set `CHECKER_LLM_CUTOFF` to the judge model's training cutoff.
3. `python -m eval.run_eval --split dev`, then `python -m eval.review export ...` to review
   verdicts in a spreadsheet. See `eval/README.md` for the metrics.

## Known limitations

- Partly checked against the live APIs (`LIVE_TEST_NOTES.md`): Theorem Search's
  `/graph/embedding`, `/paper-search`, `/graph/paper` and OpenAlex search and citations are
  verified and recorded in `tests/fixtures/`. Not yet run live: `POST /search`, the LLM calls
  and a full pipeline run.
- Theorem Search covers mostly arXiv; journal-only papers are listed as leads, not read.
- The judge sees one theorem at a time. Optional dependency expansion
  (`CHECKER_EXPAND_DEPENDENCIES=1`) helps with combined lemmas but is not yet checked live.
- Confidence is the model's own number, not calibrated.
- Theorem text from papers goes into the judge's prompt. The verbatim-quote rule limits what
  a malicious paper could do, but verdicts should still be checked by a person.
- Verdicts are LLM judgements. Check the evidence.
