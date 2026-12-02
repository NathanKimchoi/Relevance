# Response to the outside review (2026-12-01)

The review graded the MVP D+ (4.5/10), no-go for outside users. Each finding, and what was
done. "Test" names the test that reproduces the problem and now passes.

## Critical

| Finding | Fix | Test |
| --- | --- | --- |
| Gate starved the judge: citation statements filled every slot in citing-paper order; the Kahn–Kalai resolution (5th citing paper) and all search hits would go unjudged | Gate rewritten (`judge/gate.py`): both-path candidates first, then alternate search and citation queues; citation statements ranked by word overlap with the conjecture; at most 3 per citing paper | `test_gate_no_longer_starves_search_or_late_citing_papers` (reviewer's exact scenario) |
| Total failure looked like "No evidence found" with exit code 0 | New statuses `incomplete` and `check_failed`; a run where sources failed can never be "no evidence"; "Problems with this check" banner at the top of every report and page; exit code 3 | `test_total_failure_is_check_failed_not_no_evidence`, `test_cli_exit_code_3_when_check_failed`, `test_web_shows_failure_banner` |
| One judge HTTP error crashed the run | Every judge exception is caught per candidate and counted (`judge_errors`); the run continues | `test_judge_network_error_skips_one_candidate_instead_of_crashing` |
| No benchmark exists | Not something Claude may write (it would grade itself). Added an **unverified** 8-item draft in `eval/drafts/first_test_set.json` (the reviewer's suggested set) plus labelling tools; the group verifies and copies items into `eval/benchmark/` | `test_draft_test_set_is_valid_but_marked_unverified` |
| Failed runs scored as correct on "no evidence" items | Failed runs are excluded from status accuracy and counted separately | `test_failed_runs_are_excluded_from_status_accuracy` |
| Failure details hidden in collapsed Run details | Banner above the evidence, outside the collapsed section | `test_web_shows_failure_banner` |

## Major

| Finding | Fix |
| --- | --- |
| Never run live; LLM clients untested | LLM request building and parsing tested with mocked HTTP (Anthropic, OpenAI, overload retry, caching, budget). A live run still needs a key: see "Still to do" |
| One failing query or citing paper killed a whole retrieval path | Failures isolated per query and per citing paper; a path is "failed" only when nothing worked. Theorem Search gets 5 attempts with longer waits |
| Journal-only citing papers silently dropped | Returned as leads and listed under "Papers to check by hand" (title, year, venue, citations, link), most cited first |
| Quote rule weak ("For all" passed) and fragile (raw `\binom` broke JSON; trailing text rejected) | Quotes must have 12+ non-space characters unless they are the whole theorem; JSON read with trailing text ignored and a LaTeX-safe second reading; prompt v2 asks for doubled backslashes and a claim-carrying quote |
| "Resolved" didn't say proved or disproved; conflicting returned "resolved" | Statuses `proved`, `disproved`, `conflicting`; the benchmark rejects the ambiguous `resolved` |
| Judge accuracy needed Theorem Search UUIDs | Gold answers are papers (arXiv ID, DOI or title); judge accuracy is per gold paper |
| No recall@k, MRR, per-path recall; recall measured before the gate | Paper recall, recall@1/5/10/30 in judge order, MRR, recall by path (search, citation, dependency) |
| `resolved_on` unused | Contamination split by `CHECKER_LLM_CUTOFF` |
| No paper-quality signal | Each evidence item shows arXiv ID or source, journal-published or preprint, citation count |
| Confidence is self-reported | Shown as high/medium/low with the number, and the disclaimer says it isn't calibrated |
| Web page blocked for minutes with no progress | Checks run as background jobs; the page shows the current stage and refreshes itself; queued jobs say so |
| Combined lemmas missed by design | Optional dependency-graph expansion (`CHECKER_EXPAND_DEPENDENCIES=1`), off by default until the endpoint is checked live |
| No agent interface | JSON API: `POST /api/check`, `POST /api/jobs`, `GET /api/jobs/<id>` |

## Minor

| Finding | Fix |
| --- | --- |
| `--max-candidates -5` accepted | Rejected (must be at least 1) |
| `index build` on an empty folder exited 0 | Exits 1 and writes nothing; a missing folder exits 2 |
| Raw LaTeX shown | MathJax renders maths on the web page |
| API links put in `href` unchecked | Only http(s) links are shown |
| No human review workflow or agreement measure | `python -m eval.review export` (CSV for reviewers) and `agreement` (Cohen's kappa) |
| Eval lost everything on a crash | Each result appended to a `.jsonl` as it finishes; `--resume` continues |
| No feedback loop | "Is this verdict right? Yes / No" buttons save to `feedback/feedback.jsonl` |

## Not done (needs people, keys or hosting)

- A live end-to-end run (needs an LLM key and a machine with internet access).
- Verifying the draft test set and writing the real benchmark (needs two people per item).
- Calibrated confidence (needs labelled data first).
- A hosted instance, Semantic Scholar as a second citation source, terms clearance from the
  Theorem Search authors.
- The toy embedder in our own index (unchanged; ARCHITECTURE.md lists the upgrade path).
