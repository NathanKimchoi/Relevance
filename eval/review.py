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
    args = parser.parse_args(argv)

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
