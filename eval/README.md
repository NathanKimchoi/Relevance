# Benchmark and evaluation

The benchmark is labelled by people. Claude must not create or edit files in `benchmark/`,
except `demo.json`, which exists so the harness can be tested offline.

`drafts/first_test_set.json` is an **unverified** starting point (8 conjectures chosen to
probe different failure modes). Two people check each item against the papers, then copy it
into `benchmark/`.

## File format

Each `benchmark/*.json` file holds `{"items": [...]}`. One item per conjecture:

| Field | Meaning |
| --- | --- |
| `id` | Unique, stable ID, e.g. `kahn-kalai` |
| `split` | `dev` (for tuning) or `test` (only for final numbers) |
| `statement` | The conjecture in plain English, as a user would type it |
| `source` | DOI, arXiv ID or title of the paper that stated it, or `null` |
| `expected_status` | `proved`, `disproved`, `conflicting`, `partially_resolved` or `no_evidence_found` |
| `gold` | Papers that bear on it: `{"paper": {"arxiv_id", "doi", "title"}, "label"}` with label `proves`, `disproves`, `implies` or `partial`. Give an arXiv ID whenever there is one; titles must match exactly (after removing case and punctuation) |
| `resolved_on` | Date the resolution first appeared (YYYY-MM-DD), for the contamination split |
| `labellers` | Initials of the two people who labelled it |

The loader rejects the old ambiguous status `resolved` and gold entries without any paper
identifier.

## Labelling rules

1. Two people label each item independently, then run
   `python -m eval.review agreement a.json b.json` and discuss every disagreement.
2. Include still-open conjectures and partial results, not only solved ones, and some false
   conjectures (expected `disproved`).
3. Prefer conjectures resolved after the judge model's training cutoff (set
   `CHECKER_LLM_CUTOFF`), so the model can't answer from memory. The report splits accuracy
   into before/after the cutoff.

## Running

```
python -m eval.run_eval --split dev                 # live; refuses if over the cost limit
python -m eval.run_eval --split dev --offline       # demo world
python -m eval.run_eval --resume eval/results/X.jsonl   # continue a stopped run
python -m eval.review export eval/results/X.json --out review.csv   # verdicts for human review
```

Every conjecture's result is appended to `results/<time>-live.jsonl` as soon as it finishes.

## Metrics

All rates have 95% Wilson confidence intervals: with 20 items an interval is about ±20
points, so compare versions only when intervals clearly separate.

- **Status accuracy:** right overall status over **all** runs; a run that failed or was
  incomplete counts as wrong, so an outage can't make the score look better. The same figure
  for completed runs only is shown next to it.
- **Paper recall:** a gold paper was among all candidates (did retrieval find it at all?).
  "Incl. leads" also credits a gold paper that only appeared under "papers to check by hand".
  Gold papers match by arXiv ID, DOI, title or theorem ID.
- **Recall@k, MRR:** how early the first gold paper appears in the order sent to the judge
  (did the gate put it in front of the judge?).
- **Recall by path:** found by `search`, `citation`, `dependency`, or only as a `lead`.
- **Judge accuracy:** for gold papers that were judged, the best verdict among that paper's
  statements matches the gold label. "Gold papers found but not judged" counts those the gate
  or an error kept from the judge.
- **Contamination split:** status accuracy before vs after the judge's training cutoff.

## Resuming and reviewing

- `--resume <log>.jsonl` refuses to continue a log made with different settings (model,
  prompt version, search mode, index...). Start a new run, or pass `--force-resume`.
- `python -m eval.review export <run>.json --out review.csv`, fill in `human_label`, then
  `python -m eval.review compare review.csv` for judge accuracy, Cohen's kappa, a confusion
  table and the list of disagreements.
