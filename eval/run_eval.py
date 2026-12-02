"""Score the pipeline on the human-labelled benchmark.

    python -m eval.run_eval --split dev            # live APIs
    python -m eval.run_eval --split dev --offline  # demo world, no network
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from checker.config import build_pipeline
from checker.models import Conjecture, Label
from checker.retrieval.citations import normalise_title

BENCH_DIR = Path(__file__).parent / "benchmark"
RESULTS_DIR = Path(__file__).parent / "results"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(successes: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(successes, n)
    return {"value": successes / n if n else None, "n": n, "ci95": [round(lo, 3), round(hi, 3)]}


def load_items(
    split: str, files: list[str] | None = None, offline: bool = False
) -> list[dict[str, Any]]:
    """Load benchmark items. demo.json is only used offline; real files only live."""
    if files:
        paths = [Path(f) for f in files]
    else:
        paths = [
            p for p in sorted(BENCH_DIR.glob("*.json"))
            if (p.name == "demo.json") == offline
        ]
    items = []
    for p in paths:
        for item in json.loads(p.read_text())["items"]:
            if split == "all" or item.get("split") == split:
                items.append(item)
    return items


def _gold_hit(gold: dict[str, Any], theorem_ids: set[str], titles: set[str]) -> bool:
    if gold.get("theorem_id") and gold["theorem_id"] in theorem_ids:
        return True
    return bool(gold.get("paper_title")) and normalise_title(gold["paper_title"]) in titles


def evaluate(items: list[dict[str, Any]], offline: bool) -> dict[str, Any]:
    pipeline = build_pipeline(offline=offline)
    status_ok = 0
    retrieval_hits = retrieval_n = 0
    judge_ok = judge_n = 0
    predicted: Counter[str] = Counter()
    gold_counts: Counter[str] = Counter()
    correct_by_label: Counter[str] = Counter()
    rows = []

    for item in items:
        report = pipeline.run(Conjecture(item["statement"], source=item.get("source"),
                                         id=item["id"]))
        cands = pipeline.last_candidates
        ids = {c.theorem_id for c in cands}
        titles = {normalise_title(c.paper.title) for c in cands if c.paper}
        # judged candidates missing here were labelled unrelated
        verdicts = {e.candidate.theorem_id: e.verdict.label.value for e in report.evidence}

        ok = report.status.value == item["expected_status"]
        status_ok += ok
        gold = item.get("gold", [])
        found_any = None
        if gold:
            retrieval_n += 1
            found_any = any(_gold_hit(g, ids, titles) for g in gold)
            retrieval_hits += found_any
        for g in gold:
            tid = g.get("theorem_id")
            if not tid or tid not in ids:
                continue
            judge_n += 1
            got = verdicts.get(tid, Label.UNRELATED.value)
            predicted[got] += 1
            gold_counts[g["label"]] += 1
            if got == g["label"]:
                judge_ok += 1
                correct_by_label[got] += 1
        rows.append({
            "id": item["id"],
            "expected_status": item["expected_status"],
            "got_status": report.status.value,
            "status_correct": ok,
            "gold_retrieved": found_any,
            "verdicts": verdicts,
            "llm_calls": report.stats.llm_calls,
            "errors": report.stats.errors,
        })

    per_label = {}
    for label in sorted(set(predicted) | set(gold_counts)):
        per_label[label] = {
            "precision": rate(correct_by_label[label], predicted[label]),
            "recall": rate(correct_by_label[label], gold_counts[label]),
        }
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "offline": offline,
        "n_conjectures": len(items),
        "status_accuracy": rate(status_ok, len(items)),
        "retrieval_recall": rate(retrieval_hits, retrieval_n),
        "judge_accuracy": rate(judge_ok, judge_n),
        "judge_per_label": per_label,
        "items": rows,
    }


def summary_markdown(results: dict[str, Any]) -> str:
    def fmt(r: dict[str, Any]) -> str:
        if r["value"] is None:
            return "n/a (no items)"
        lo, hi = r["ci95"]
        return f"{r['value']:.0%} (n={r['n']}, 95% CI {lo:.0%}–{hi:.0%})"

    lines = [
        f"# Evaluation {results['created_at']}" + (" (offline demo)" if results["offline"] else ""),
        "",
        f"- Status accuracy: {fmt(results['status_accuracy'])}",
        f"- Retrieval recall: {fmt(results['retrieval_recall'])}",
        f"- Judge accuracy: {fmt(results['judge_accuracy'])}",
        "",
        "## Failures",
        "",
    ]
    failures = [r for r in results["items"]
                if not r["status_correct"] or r["gold_retrieved"] is False]
    if not failures:
        lines.append("None.")
    for r in failures:
        lines.append(f"- **{r['id']}**: expected {r['expected_status']}, got {r['got_status']}; "
                     f"gold retrieved: {r['gold_retrieved']}; verdicts: {r['verdicts']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--files", nargs="*", help="benchmark files (default: all)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    items = load_items(args.split, args.files, offline=args.offline)
    if not items:
        print("No benchmark items for that split.", file=sys.stderr)
        return 1
    results = evaluate(items, offline=args.offline)
    summary = summary_markdown(results)
    print(summary)
    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = results["created_at"].replace(":", "").replace("+0000", "Z")
        tag = "offline" if args.offline else "live"
        (RESULTS_DIR / f"{stamp}-{tag}.json").write_text(json.dumps(results, indent=2))
        (RESULTS_DIR / f"{stamp}-{tag}.md").write_text(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
