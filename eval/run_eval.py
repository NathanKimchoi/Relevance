"""Score the pipeline on the human-labelled benchmark.

    python -m eval.run_eval --split dev                       # live APIs
    python -m eval.run_eval --split dev --offline             # demo world, no network
    python -m eval.run_eval --split dev --index-file idx.json # our own index
    python -m eval.run_eval --resume eval/results/<run>.jsonl # continue a stopped run

Before a live run it prints the worst-case number of LLM calls and refuses if that is above
--max-llm-calls. Each conjecture's result is appended to a .jsonl file as soon as it is done,
so a crash or a stop loses nothing; --resume skips what is already there.

Metrics (all with 95% Wilson intervals; see eval/README.md):
  status accuracy      right overall status (proved and disproved are different answers),
                       over ALL runs: a failed run counts as wrong, so outages can't flatter
                       the score. Also reported for completed runs only.
  paper recall         a gold paper was among the candidates at all
  recall@k             a gold paper was in the first k sent to the judge (k = 1, 5, 10, 30)
  MRR                  mean of 1/rank of the first gold paper in the judge order
  recall by path       which retrieval path (search, citations, dependencies) found a gold paper;
                       "lead" = only listed under "papers to check by hand"
  judge accuracy       for gold papers that were judged: best verdict label == gold label
  contamination split  status accuracy for conjectures resolved before/after the judge
                       model's training cutoff (CHECKER_LLM_CUTOFF), when both are known
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from checker.models import Candidate, Conjecture, Evidence, Status, Work
from checker.pipeline import LABEL_ORDER, Pipeline, PipelineConfig
from checker.settings import Settings, load_dotenv
from checker.text import normalise_title, parse_arxiv_id, parse_doi
from checker.wiring import build_pipeline

BENCH_DIR = Path(__file__).parent / "benchmark"
RESULTS_DIR = Path(__file__).parent / "results"
KS = (1, 5, 10, 30)
VALID_STATUSES = {s.value for s in Status} - {Status.INCOMPLETE.value, Status.CHECK_FAILED.value}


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


def validate_item(item: dict[str, Any], where: str) -> None:
    status = item.get("expected_status")
    if status == "resolved":
        raise ValueError(f"{where}: 'resolved' is ambiguous; use 'proved' or 'disproved'")
    if status not in VALID_STATUSES:
        raise ValueError(f"{where}: expected_status must be one of {sorted(VALID_STATUSES)}")
    for g in item.get("gold") or []:
        paper = g.get("paper") or {}
        if not (paper.get("arxiv_id") or paper.get("doi") or paper.get("title")
                or g.get("paper_title") or g.get("theorem_id")):
            raise ValueError(f"{where}: each gold entry needs a paper arxiv_id, doi or title")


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
        for n, item in enumerate(json.loads(path.read_text())["items"]):
            validate_item(item, f"{path.name} item {n} ({item.get('id')})")
            if split == "all" or item.get("split") == split:
                items.append(item)
    return items


def gold_paper(g: dict[str, Any]) -> dict[str, str | None]:
    """A gold entry's paper identifiers, accepting the old flat 'paper_title' form."""
    paper = g.get("paper") or {}
    doi = paper.get("doi")
    return {
        "arxiv_id": parse_arxiv_id(paper.get("arxiv_id") or "") or None,
        "doi": parse_doi(doi) if doi else None,
        "title": normalise_title(paper.get("title") or g.get("paper_title") or "") or None,
        "theorem_id": g.get("theorem_id"),
    }


def matches(c: Candidate, gold: dict[str, str | None]) -> bool:
    """Does this candidate come from the gold paper (or is it the gold theorem)?"""
    if gold["theorem_id"] and c.theorem_id == gold["theorem_id"]:
        return True
    p = c.paper
    if p is None:
        return False
    if gold["arxiv_id"] and p.arxiv_id and p.arxiv_id == gold["arxiv_id"]:
        return True
    if gold["doi"] and p.link and gold["doi"].lower() in p.link.lower():
        return True
    return bool(gold["title"]) and normalise_title(p.title) == gold["title"]


def lead_matches(w: Work, gold: dict[str, str | None]) -> bool:
    """Is this lead (a citing paper we couldn't open) the gold paper?"""
    if gold["doi"] and w.doi and parse_doi(w.doi) == gold["doi"]:
        return True
    if gold["arxiv_id"] and w.arxiv_id and w.arxiv_id == gold["arxiv_id"]:
        return True
    return bool(gold["title"]) and normalise_title(w.title) == gold["title"]


def config_fingerprint(settings: Settings, offline: bool, index_file: str | None) -> str:
    """Short hash of everything that changes results, so --resume can't mix two setups."""
    parts = {
        "offline": offline, "index_file": index_file or "",
        "model": {"anthropic": settings.anthropic_model, "openai": settings.openai_model,
                  "local": f"{settings.local_model} thinking={settings.local_thinking}"}.get(
            settings.llm_provider, ""),
        "provider": settings.llm_provider, "prompt": settings.judge_prompt_version,
        "mode": settings.theorem_search_mode, "n_queries": settings.n_queries,
        "max_citing": settings.max_citing_papers, "deps": settings.expand_dependencies,
    }
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def _path(c: Candidate) -> list[str]:
    return sorted({t.split(":", 1)[0] for t in c.retrieved_by})


def _best_label(evidence: list[Evidence]) -> str | None:
    if not evidence:
        return None
    best = min(evidence, key=lambda e: (LABEL_ORDER[e.verdict.label], -e.verdict.confidence))
    return best.verdict.label.value


# ------------------------------------------------------------------ one item


def score_item(
    pipeline: Pipeline, item: dict[str, Any], cutoff: str = "", config: str = ""
) -> dict[str, Any]:
    """Run one conjecture and record everything needed for the metrics (no aggregation)."""
    conjecture = Conjecture(item["statement"], source=item.get("source"), id=item["id"])
    started = time.monotonic()
    result = pipeline.run(conjecture)
    seconds = time.monotonic() - started
    report = result.report
    golds = [gold_paper(g) for g in item.get("gold") or []]
    gold_labels = [g.get("label") for g in item.get("gold") or []]

    first_rank = None
    for rank, c in enumerate(result.ranked, 1):
        if any(matches(c, g) for g in golds):
            first_rank = rank
            break
    paths_found = {p for c in result.candidates for p in _path(c)
                   if any(matches(c, g) for g in golds)}
    gold_in_leads = any(lead_matches(w, g) for w in report.leads for g in golds)
    if gold_in_leads:
        paths_found.add("lead")

    judge_pairs = []  # (gold label, best predicted label or None if never judged)
    for g, label in zip(golds, gold_labels, strict=True):
        if not any(matches(c, g) for c in result.candidates):
            continue
        judged = [e for e in result.judged if matches(e.candidate, g)]
        judge_pairs.append([label, _best_label(judged)])

    resolved_on = item.get("resolved_on") or ""
    group = None
    if cutoff and resolved_on:
        group = "after_cutoff" if resolved_on > cutoff else "before_cutoff"

    return {
        "id": item["id"],
        "expected_status": item["expected_status"],
        "got_status": report.status.value,
        "status_correct": report.status.value == item["expected_status"],
        "run_failed": report.status.is_failure,  # incomplete or check_failed: no conclusion
        "run_complete": report.stats.complete,  # False: some source or verdict failed
        "has_gold": bool(golds),
        "gold_found": any(matches(c, g) for c in result.candidates for g in golds),
        "gold_in_leads": gold_in_leads,
        "first_gold_rank": first_rank,
        "paths_found": sorted(paths_found),
        "judge_pairs": judge_pairs,
        "group": group,
        "judged": [
            {"theorem_id": e.candidate.theorem_id,
             "paper": e.candidate.paper.title if e.candidate.paper else None,
             "arxiv_id": e.candidate.paper.arxiv_id if e.candidate.paper else None,
             "label": e.verdict.label.value, "confidence": e.verdict.confidence,
             "quote": e.verdict.quote, "body": e.candidate.body}
            for e in result.judged
        ],
        "llm_calls": report.stats.llm_calls,
        "seconds": round(seconds, 1),
        "candidates_judged": report.stats.candidates_judged,
        "rejected_verdicts": report.stats.rejected_verdicts,
        "judge_errors": report.stats.judge_errors,
        "rejected_replies": report.stats.rejected_replies,
        "errors": report.stats.errors,
        "config": config,
    }


# ------------------------------------------------------------------ aggregation


def aggregate(rows: list[dict[str, Any]], offline: bool) -> dict[str, Any]:
    # Older logs have no run_complete; treat them as complete unless they failed
    ok_rows = [r for r in rows if r.get("run_complete", not r["run_failed"])]
    gold_rows = [r for r in rows if r["has_gold"]]
    pairs = [p for r in rows for p in r["judge_pairs"]]
    judged_pairs = [p for p in pairs if p[1] is not None]
    predicted = Counter(p[1] for p in judged_pairs)
    expected = Counter(p[0] for p in judged_pairs)
    correct = Counter(p[0] for p in judged_pairs if p[0] == p[1])
    ranks = [r["first_gold_rank"] for r in gold_rows]
    paths = sorted({p for r in gold_rows for p in r["paths_found"]})

    out: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "offline": offline,
        "n_conjectures": len(rows),
        "runs_failed": sum(r["run_failed"] for r in rows),
        "runs_incomplete": len(rows) - len(ok_rows),
        "status_accuracy": rate(sum(r["status_correct"] for r in rows), len(rows)),
        "status_accuracy_completed": rate(sum(r["status_correct"] for r in ok_rows),
                                          len(ok_rows)),
        "paper_recall": rate(sum(r["gold_found"] for r in gold_rows), len(gold_rows)),
        "paper_recall_with_leads": rate(
            sum(r["gold_found"] or r.get("gold_in_leads", False) for r in gold_rows),
            len(gold_rows)),
        "recall_at_k": {
            str(k): rate(sum(1 for x in ranks if x is not None and x <= k), len(gold_rows))
            for k in KS
        },
        "mrr": round(sum(1 / x for x in ranks if x) / len(gold_rows), 3) if gold_rows else None,
        "recall_by_path": {
            p: rate(sum(p in r["paths_found"] for r in gold_rows), len(gold_rows)) for p in paths
        },
        "judge_accuracy": rate(sum(correct.values()), len(judged_pairs)),
        "gold_found_not_judged": sum(1 for p in pairs if p[1] is None),
        "judge_per_label": {
            label: {"precision": rate(correct[label], predicted[label]),
                    "recall": rate(correct[label], expected[label])}
            for label in sorted(set(predicted) | set(expected))
        },
        "contamination": {
            group: rate(sum(r["status_correct"] for r in rows if r["group"] == group),
                        sum(1 for r in rows if r["group"] == group))
            for group in ("before_cutoff", "after_cutoff")
            if any(r["group"] == group for r in rows)
        },
        "items": rows,
    }
    return out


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
        f"- Conjectures: {results['n_conjectures']}; runs with no conclusion: "
        f"{results['runs_failed']}; runs with some failure: {results['runs_incomplete']}",
        f"- Status accuracy (all runs; failures count as wrong): "
        f"{fmt(results['status_accuracy'])}",
        f"- Status accuracy (completed runs only): {fmt(results['status_accuracy_completed'])}",
        f"- Paper recall (gold paper among candidates): {fmt(results['paper_recall'])}",
        f"- Paper recall incl. leads to check by hand: "
        f"{fmt(results['paper_recall_with_leads'])}",
    ]
    lines += [f"- Recall@{k} (gold paper in first {k} judged): {fmt(r)}"
              for k, r in results["recall_at_k"].items()]
    lines += [f"- MRR of first gold paper: {results['mrr']}"]
    lines += [f"- Found via {p}: {fmt(r)}" for p, r in results["recall_by_path"].items()]
    lines += [
        f"- Judge accuracy (gold papers judged): {fmt(results['judge_accuracy'])}",
        f"- Gold papers found but not judged: {results['gold_found_not_judged']}",
    ]
    lines += [f"- Status accuracy, resolved {g.replace('_', ' ')}: {fmt(r)}"
              for g, r in results["contamination"].items()]
    lines += ["", "## Failures", ""]
    failures = [r for r in results["items"]
                if r["run_failed"] or not r["status_correct"]
                or (r["has_gold"] and not r["gold_found"])]
    lines += [
        f"- **{r['id']}**: expected {r['expected_status']}, got {r['got_status']}"
        + (" (run had failures)" if not r.get("run_complete", not r["run_failed"]) else "")
        + (" (gold paper missed)" if r["has_gold"] and not r["gold_found"] else "")
        + (f"; first gold rank {r['first_gold_rank']}" if r["has_gold"] else "")
        + (f"; errors: {r['errors'][:2]}" if r["errors"] else "")
        for r in failures
    ] or ["None."]
    return "\n".join(lines) + "\n"


def evaluate(
    items: list[dict[str, Any]], pipeline: Pipeline, offline: bool,
    log: Path | None = None, cutoff: str = "", done: list[dict[str, Any]] | None = None,
    config: str = "", stop_at: float | None = None,
) -> dict[str, Any]:
    """stop_at: a time.monotonic() value after which no new conjecture is started."""
    rows = list(done or [])
    finished = {r["id"] for r in rows}
    for item in items:
        if item["id"] in finished:
            continue
        if stop_at is not None and time.monotonic() >= stop_at:
            print(f"Time limit reached; stopping before {item['id']}. Continue later with "
                  "--resume.", file=sys.stderr)
            break
        print(f"[{len(rows) + 1}/{len(items)}] {item['id']}", file=sys.stderr, flush=True)
        row = score_item(pipeline, item, cutoff, config)
        rows.append(row)
        if log:
            with log.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return aggregate(rows, offline)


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
    parser.add_argument("--resume", help="a .jsonl log from an earlier run to continue")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=30,
                        help="most theorems judged per conjecture (fewer = faster)")
    parser.add_argument("--max-minutes", type=float,
                        help="start no new conjecture after this many minutes")
    parser.add_argument("--force-resume", action="store_true",
                        help="resume even if the settings differ from the earlier run")
    args = parser.parse_args(argv)

    try:
        items = load_items(args.split, args.files, offline=args.offline)
    except ValueError as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    if not items:
        print("No benchmark items for that split.", file=sys.stderr)
        return 1
    if args.max_candidates < 1:
        print("--max-candidates must be at least 1.", file=sys.stderr)
        return 2
    config = config_fingerprint(settings, args.offline, args.index_file) + (
        f"-k{args.max_candidates}" if args.max_candidates != 30 else "")
    done: list[dict[str, Any]] = []
    if args.resume:
        done = [json.loads(line) for line in Path(args.resume).read_text().splitlines() if line]
        earlier = {r.get("config", "") for r in done} - {config}
        if earlier and not args.force_resume:
            print(f"{args.resume} was made with different settings (fingerprint {earlier} vs "
                  f"{config}: model, prompt, mode or index changed). Start a new run, or pass "
                  "--force-resume to mix them anyway.", file=sys.stderr)
            return 2
    todo = [i for i in items if i["id"] not in {r["id"] for r in done}]

    pipeline = build_pipeline(settings, offline=args.offline, index_file=args.index_file,
                              config=PipelineConfig(max_candidates=args.max_candidates))
    worst_case = len(todo) * pipeline.estimate_llm_calls()
    print(f"{len(todo)} conjectures to run ({len(done)} already done); up to {worst_case} LLM "
          "calls (cached calls are free).", file=sys.stderr)
    if not args.offline and worst_case > args.max_llm_calls:
        print(f"Above --max-llm-calls={args.max_llm_calls}. Re-run with a higher value once "
              "you have checked the cost.", file=sys.stderr)
        return 2

    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    tag = "offline" if args.offline else "live"
    log = None
    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        log = Path(args.resume) if args.resume else RESULTS_DIR / f"{stamp}-{tag}.jsonl"
        print(f"Saving each result to {log} as it finishes.", file=sys.stderr)
    stop_at = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    results = evaluate(items, pipeline, args.offline, log, settings.llm_cutoff, done, config,
                       stop_at)
    summary = summary_markdown(results)
    print(summary)
    if log:
        log.with_suffix(".json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        log.with_suffix(".md").write_text(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
