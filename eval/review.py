"""Tools for the people who label the benchmark and review verdicts.

    python -m eval.review export eval/results/<run>.json --out review.csv
        One row per judged theorem, with empty columns for a reviewer's label and notes.
        Open in a spreadsheet, fill in `human_label`, use disagreements to improve the judge.

    python -m eval.review agreement labeller_a.json labeller_b.json
        Two people label the same conjectures independently; this reports how often their
        expected_status agrees and Cohen's kappa (agreement beyond chance). Discuss every
        disagreement before the item goes into eval/benchmark/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

FIELDS = ["item_id", "theorem_id", "paper", "arxiv_id", "label", "confidence", "quote",
          "theorem", "human_label", "notes"]


def export_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in results["items"]:
        for j in item.get("judged", []):
            rows.append({
                "item_id": item["id"], "theorem_id": j["theorem_id"], "paper": j["paper"],
                "arxiv_id": j.get("arxiv_id"), "label": j["label"],
                "confidence": j["confidence"], "quote": j["quote"], "theorem": j.get("body", ""),
                "human_label": "", "notes": "",
            })
    return rows


def cohens_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement beyond chance between two labellers (1 = perfect, 0 = chance level)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def agreement(file_a: Path, file_b: Path) -> dict[str, Any]:
    a = {i["id"]: i["expected_status"] for i in json.loads(file_a.read_text())["items"]}
    b = {i["id"]: i["expected_status"] for i in json.loads(file_b.read_text())["items"]}
    shared = sorted(set(a) & set(b))
    la, lb = [a[i] for i in shared], [b[i] for i in shared]
    return {
        "items_compared": len(shared),
        "agree": sum(x == y for x, y in zip(la, lb, strict=True)),
        "kappa": cohens_kappa(la, lb),
        "disagreements": [{"id": i, "a": a[i], "b": b[i]} for i in shared if a[i] != b[i]],
        "only_in_one_file": sorted(set(a) ^ set(b)),
    }


VALID_LABELS = {"proves", "disproves", "implies", "partial", "related", "unrelated"}


def compare(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Judge label vs human label for every reviewed row of an exported CSV."""
    reviewed, bad = [], []
    for n, row in enumerate(rows, 2):  # row 1 is the header
        given = (row.get("human_label") or "").strip().lower()
        if not given:
            continue
        if given not in VALID_LABELS:
            bad.append(f"line {n}: unknown human_label {given!r}")
            continue
        reviewed.append((row, given))
    judge = [r["label"] for r, _ in reviewed]
    human = [h for _, h in reviewed]
    agree = sum(a == b for a, b in zip(judge, human, strict=True))
    confusion: dict[str, Counter[str]] = {}
    for a, b in zip(judge, human, strict=True):
        confusion.setdefault(b, Counter())[a] += 1
    return {
        "reviewed": len(reviewed),
        "judge_accuracy": agree / len(reviewed) if reviewed else None,
        "kappa": cohens_kappa(judge, human),
        "confusion_human_to_judge": {k: dict(v) for k, v in sorted(confusion.items())},
        "disagreements": [
            {"item_id": r["item_id"], "theorem_id": r["theorem_id"], "judge": r["label"],
             "human": h, "notes": r.get("notes", "")}
            for r, h in reviewed if r["label"] != h
        ],
        "invalid_rows": bad,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("results")
    ex.add_argument("--out", required=True)
    ag = sub.add_parser("agreement")
    ag.add_argument("a")
    ag.add_argument("b")
    cmp = sub.add_parser("compare")
    cmp.add_argument("csv")
    args = parser.parse_args(argv)

    if args.cmd == "compare":
        with open(args.csv, newline="") as f:
            print(json.dumps(compare(list(csv.DictReader(f))), indent=2))
        return 0

    if args.cmd == "export":
        rows = export_rows(json.loads(Path(args.results).read_text()))
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} verdicts written to {args.out}", file=sys.stderr)
        return 0
    print(json.dumps(agreement(Path(args.a), Path(args.b)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
