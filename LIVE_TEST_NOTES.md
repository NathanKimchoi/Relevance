# Live API checks, 2026-12-01

Done by reading the APIs directly (GET requests only). No API keys were used and the full
pipeline was not run: the build environment has no direct internet access, and POST
requests and LLM calls were not possible from it.

## Theorem Search

| Endpoint | Result | Change made |
| --- | --- | --- |
| `GET /graph/embedding?query=...&n_results=3` | Works. Flat layout: `statement_id`, `kind`, `url`, `title`, `year`, `citation_count`, `external_id`, `categories` | Parser accepts this layout; it is now the default search mode (`THEOREM_SEARCH_MODE=graph`) |
| `GET /paper-search?q=...` | Works. `{"papers": [{paper_id, title, external_id, source}]}`. Empty for papers not on arXiv (e.g. Appel & Haken 1976) | None needed |
| `GET /graph/paper/{id}` | Works. Paper has `url`, `external_id`, `updated_at` but **no `year` or citation count**; statements have `statement_id`, `kind`, `body`, `slogan`, `proof`, `formality` | Year taken from `updated_at`; theorem link falls back to the paper's `url`; formal (Lean) statements skipped |
| Later new queries | **Server errors** on several new requests within minutes | Added retries with growing waits for 429/5xx and connection errors |
| `POST /search` | Not tested (GET only) | Still supported as `THEOREM_SEARCH_MODE=search` |

Paper titles contain line breaks and double spaces (`"...Discharging a\n  minimal..."`);
they are now collapsed.

## OpenAlex

| Query | Result |
| --- | --- |
| `works?search=Every planar map is four colorable` | Found W2148360835 (1976, 703 citations). Fields as expected |
| `works?filter=cites:W2148360835` | 661 citing works. Taking only the newest would miss older landmark papers |
| arXiv papers | Appear with DOIs like `10.48550/arxiv.2611.04297` |

Changes made: citing works are now fetched as the most-cited half plus the newest half;
citing papers are matched to Theorem Search by arXiv ID (from the DOI, `ids.arxiv`, or an
arxiv.org location) before falling back to title; sources can be given as arXiv IDs.

## Kahn–Kalai test (citation path)

- Source: "Thresholds and Expectation Thresholds" (2007), OpenAlex W1991001643, 125 citing works.
- Sorted by citation count, "A proof of the Kahn–Kalai conjecture" (Park & Pham, 2023,
  J. Amer. Math. Soc.) is 5th, so the citation path would reach the resolving paper.
- Not confirmed: whether Theorem Search has that paper (it was returning server errors),
  and what the judge would say.

## Still to do in a live run

1. `checker check "<Kahn–Kalai statement>" --source "Thresholds and Expectation Thresholds"`
   with an LLM key, and confirm the report says "Likely resolved" citing Park & Pham.
2. Run 3 to 5 more known cases, then save the cached responses as new test fixtures.
