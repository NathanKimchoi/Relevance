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

## Round 2 (after the re-review: C+, 6.5/10)

| Finding | Fix | Test |
| --- | --- | --- |
| Gate still ranked a LaTeX-heavy resolving theorem out when 30 on-topic papers cite the source | Gate v3: citing papers ranked by title signals (proof, counterexample, resolution, "conjecture", shared words) and take turns; main theorems before lemmas | `test_gate_finds_resolving_theorem_among_thirty_on_topic_citing_papers` (resolver now 2nd of 30, all 10 search hits still judged) |
| Survivorship bias: failed runs dropped out of status accuracy | Status accuracy is over all runs, failures count as wrong; completed-only shown separately | `test_failed_runs_count_against_status_accuracy` |
| Theorem Search outage: 9 minutes, then `incomplete` | Circuit breaker stops calling a service after 2 failed calls; citation path marked failed when every lookup fails, so a total outage is `check_failed` | `test_circuit_breaker_stops_calling_a_dead_service`, `test_citation_path_is_failed_when_every_lookup_fails` |
| Dead LLM key reported as `incomplete` after many retries | 401/403 fail at once (no retries); a rejected key stops the run and gives `check_failed` with "check the API key" | `test_bad_key_fails_at_once_without_retrying`, `test_rejected_llm_key_is_check_failed_not_no_evidence` |
| A confident `implies` could never give `proved` | `implies` at ≥ 0.7 counts as proved; below that it is partial | `test_status_rules_when_everything_worked` |
| Confidence words didn't match the thresholds | high ≥ 0.7, medium ≥ 0.5, the same cut-offs as the status rules | — |
| "Found but none judged" looked like a normal incomplete | Its own summary: candidates were found but none could be judged | `test_fatal_error_is_check_failed_and_found_but_unjudged_is_explained` |
| DOI gold entries never matched; leads never credited | DOI matching; a gold paper among the leads is credited as path `lead` with its own recall figure | `test_gold_matched_by_doi_and_credited_when_only_a_lead` |
| Failures list flagged items with no gold paper | Only flags a missed gold paper when the item has one | `test_failed_runs_count_against_status_accuracy` |
| `--resume` could mix two different setups | Each row stores a settings fingerprint; a mismatch is refused unless `--force-resume` | `test_eval_saves_incrementally_and_resumes` |
| No way to score human labels | `python -m eval.review compare review.csv`: accuracy, kappa, confusion table, disagreements | `test_compare_human_labels` |
| JSON list or non-text body gave a 500 | 400 with a clear message | `test_web_rejects_bad_json_shapes` |
| Unbounded jobs; pruning could drop queued jobs | At most 20 waiting/running jobs (503 after that); only finished jobs are pruned | `test_web_caps_pending_jobs_and_keeps_unfinished_ones` |
| Empty feedback records accepted | Needs a theorem ID, a valid label and yes/no | `test_feedback_rejects_empty_or_bad_records` |
| MathJax ran without its safe extension | `ui/safe` loaded, so TeX from papers can't add javascript: links | — |

## Not done (needs people, keys or hosting)

- A live end-to-end run (needs an LLM key and a machine with internet access).
- Verifying the draft test set and writing the real benchmark (needs two people per item).
- Calibrated confidence (needs labelled data first).
- A hosted instance, Semantic Scholar as a second citation source, terms clearance from the
  Theorem Search authors.
- The toy embedder in our own index (unchanged; ARCHITECTURE.md lists the upgrade path).
