"""Score the pipeline on the human-labelled benchmark.

    python -m eval.run_eval --split dev                       # live APIs
    python -m eval.run_eval --split dev --offline             # demo world, no network
    python -m eval.run_eval --split dev --index-file idx.json # our own index

Before a live run it prints the worst-case number of LLM calls and refuses if that is
above --max-llm-calls (default: CHECKER_MAX_LLM_CALLS), so an evaluation never stops
halfway through with silently broken numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from checker.models import Conjecture
from checker.pipeline import Pipeline
from checker.settings import Settings, load_dotenv
from checker.text import normalise_title
from checker.wiring import build_pipeline

BENCH_DIR = Path(__file__).parent / "benchmark"
RESULTS_DIR = Path(__file__).parent / "results"


# ------------------------------------------------------------------ statistics


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better than p ± 1.96·SE for small n)."""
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


# ------------------------------------------------------------------ benchmark


def load_items(
    split: str, files: list[str] | None = None, offline: bool = False
) -> list[dict[str, Any]]:
    """Benchmark items for a split. demo.json is used only offline, real files only live."""
    if files:
        paths = [Path(f) for f in files]
    else:
        paths = [p for p in sorted(BENCH_DIR.glob("*.json")) if (p.name == "demo.json") == offline]
    items = []
    for path in paths:
        for item in json.loads(path.read_text())["items"]:
            if split == "all" or item.get("split") == split:
                items.append(item)
    return items


def gold_found(gold: dict[str, Any], theorem_ids: set[str], titles: set[str]) -> bool:
    """A gold theorem counts as retrieved if its ID, or any statement of its paper, was."""
    if gold.get("theorem_id") and gold["theorem_id"] in theorem_ids:
        return True
    return bool(gold.get("paper_title")) and normalise_title(gold["paper_title"]) in titles


# ------------------------------------------------------------------ scoring


@dataclass
class Tally:
    status_ok: int = 0
    retrieval_hits: int = 0
    retrieval_n: int = 0
    judge_ok: int = 0
    judge_n: int = 0
    gold_retrieved_not_judged: int = 0  # retrieved but cut by the gate or a judge error
    predicted: Counter = field(default_factory=Counter)
    gold_labels: Counter = field(default_factory=Counter)
    correct: Counter = field(default_factory=Counter)


def score_item(pipeline: Pipeline, item: dict[str, Any], t: Tally) -> dict[str, Any]:
    conjecture = Conjecture(item["statement"], source=item.get("source"), id=item["id"])
    result = pipeline.run(conjecture)
    ids = {c.theorem_id for c in result.candidates}
    titles = {normalise_title(c.paper.title) for c in result.candidates if c.paper}
    verdicts = {e.candidate.theorem_id: e.verdict.label.value for e in result.judged}

    status_ok = result.report.status.value == item["expected_status"]
    t.status_ok += status_ok
    gold = item.get("gold") or []
    retrieved = None
    if gold:
        t.retrieval_n += 1
        retrieved = any(gold_found(g, ids, titles) for g in gold)
        t.retrieval_hits += retrieved
    for g in gold:
        tid = g.get("theorem_id")
        if not tid or tid not in ids:
            continue
        if tid not in verdicts:
            t.gold_retrieved_not_judged += 1
            continue
        t.judge_n += 1
        t.predicted[verdicts[tid]] += 1
        t.gold_labels[g["label"]] += 1
        if verdicts[tid] == g["label"]:
            t.judge_ok += 1
            t.correct[g["label"]] += 1

    return {
        "id": item["id"],
        "expected_status": item["expected_status"],
        "got_status": result.report.status.value,
        "status_correct": status_ok,
        "gold_retrieved": retrieved,
        "verdicts": verdicts,
        "llm_calls": result.report.stats.llm_calls,
        "errors": result.report.stats.errors,
    }


def evaluate(items: list[dict[str, Any]], pipeline: Pipeline, offline: bool) -> dict[str, Any]:
    tally = Tally()
    rows = [score_item(pipeline, item, tally) for item in items]
    labels = sorted(set(tally.predicted) | set(tally.gold_labels))
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "offline": offline,
        "n_conjectures": len(items),
        "status_accuracy": rate(tally.status_ok, len(items)),
        "retrieval_recall": rate(tally.retrieval_hits, tally.retrieval_n),
        "judge_accuracy": rate(tally.judge_ok, tally.judge_n),
        "gold_retrieved_not_judged": tally.gold_retrieved_not_judged,
        "judge_per_label": {
            label: {
                "precision": rate(tally.correct[label], tally.predicted[label]),
                "recall": rate(tally.correct[label], tally.gold_labels[label]),
            }
            for label in labels
        },
        "items": rows,
    }


def summary_markdown(results: dict[str, Any]) -> str:
    def fmt(r: dict[str, Any]) -> str:
        if r["value"] is None:
            return "n/a (no items)"
        lo, hi = r["ci95"]
        return f"{r['value']:.0%} (n={r['n']}, 95% CI {lo:.0%}–{hi:.0%})"

    mode = " (offline demo)" if results["offline"] else ""
    lines = [
        f"# Evaluation {results['created_at']}{mode}",
        "",
        f"- Status accuracy: {fmt(results['status_accuracy'])}",
        f"- Retrieval recall: {fmt(results['retrieval_recall'])}",
        f"- Judge accuracy: {fmt(results['judge_accuracy'])}",
        f"- Gold theorems retrieved but not judged: {results['gold_retrieved_not_judged']}",
        "",
        "## Failures",
        "",
    ]
    failures = [r for r in results["items"]
                if not r["status_correct"] or r["gold_retrieved"] is False]
    lines += [
        f"- **{r['id']}**: expected {r['expected_status']}, got {r['got_status']}; "
        f"gold retrieved: {r['gold_retrieved']}; verdicts: {r['verdicts']}"
        for r in failures
    ] or ["None."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--index-file")
    parser.add_argument("--files", nargs="*", help="benchmark files (default: all)")
    parser.add_argument("--max-llm-calls", type=int, default=settings.max_llm_calls)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    items = load_items(args.split, args.files, offline=args.offline)
    if not items:
        print("No benchmark items for that split.", file=sys.stderr)
        return 1
    pipeline = build_pipeline(settings, offline=args.offline, index_file=args.index_file)
    worst_case = len(items) * pipeline.estimate_llm_calls()
    print(f"{len(items)} conjectures; up to {worst_case} LLM calls (cached calls are free).",
          file=sys.stderr)
    if not args.offline and worst_case > args.max_llm_calls:
        print(f"Above --max-llm-calls={args.max_llm_calls}. Re-run with a higher value once "
              "you have checked the cost.", file=sys.stderr)
        return 2

    results = evaluate(items, pipeline, offline=args.offline)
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
