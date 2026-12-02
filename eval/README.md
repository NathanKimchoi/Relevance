# Benchmark and evaluation

The benchmark is labelled by people. Claude must not create or edit files here, except
that `demo.json` exists so the harness can be tested offline.

## File format

Each `eval/benchmark/*.json` file holds `{"items": [...]}`. One item per conjecture:

| Field | Meaning |
| --- | --- |
| `id` | Unique, stable ID, e.g. `erdos-123` |
| `split` | `dev` (for tuning) or `test` (only for final numbers) |
| `statement` | The conjecture in plain English, as a user would type it |
| `source` | Title or DOI of the paper that stated it, or `null` |
| `expected_status` | `resolved`, `partially_resolved` or `no_evidence_found` |
| `gold` | Theorems that bear on it: `theorem_id` (Theorem Search ID if known), `paper_title`, `label` (`proves`, `disproves`, `implies`, `partial`) |
| `resolved_on` | Optional date the resolution appeared, to check for LLM training-data contamination |
| `labellers` | Optional initials of the two people who labelled it |

## Labelling rules

1. Two people label each item independently, then compare. Record disagreements.
2. Include still-open conjectures (`no_evidence_found`) and partial results, not only solved ones.
3. Prefer conjectures resolved after the LLM's training cutoff, so the model can't answer from memory.

## Metrics reported by `python -m eval.run_eval`

- **Status accuracy:** share of conjectures whose overall status is right.
- **Retrieval recall:** share of conjectures with gold theorems where at least one gold theorem
  (or a theorem from a gold paper) was among the candidates.
- **Judge accuracy:** for gold theorems that reached the judge, share labelled correctly,
  plus precision and recall per label.

Every rate has a 95% Wilson confidence interval: with small benchmarks the interval is wide,
so compare versions only when intervals clearly separate.
