"""Build MORNING.md for an overnight run folder (written by scripts/overnight.ps1).

    python -m eval.morning eval/results/overnight_<date> --test-set eval/drafts/first_test_set.json

Reads <dir>/pass1_nothink.jsonl and <dir>/pass2_think.jsonl (either may be missing or
partial) and writes <dir>/MORNING.md:
  1. one row per conjecture: expected answer, each pass's answer, gold paper found,
     rejected judge answers, minutes taken;
  2. why judge answers were rejected (grouped reasons, then a few raw replies) — this tells
     "Qwen broke the format" apart from "Qwen judged wrongly";
  3. each pass's full metrics (the .md the evaluation wrote).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PASSES = [("pass1_nothink", "Thinking off", "Off"), ("pass2_think", "Thinking on", "On")]
EXAMPLES_PER_PASS = 6
REPLY_CHARS = 400


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def _answer(row: dict[str, Any] | None) -> str:
    if row is None:
        return "not run"
    return f"{row['got_status']} ({'right' if row['status_correct'] else 'wrong'})"


def _gold(row: dict[str, Any] | None) -> str:
    if row is None or not row.get("has_gold"):
        return "-"
    if row["gold_found"]:
        return "yes"
    return "lead only" if row.get("gold_in_leads") else "no"


def _reason_group(reason: str) -> str:
    """Collapse a rejection message into a short category ("quote not in theorem", ...)."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"|\d+(\.\d+)?", "…", reason)
    return text[:80]


def build(directory: Path, test_set: Path, model: str = "") -> str:
    passes = {name: read_rows(directory / f"{name}.jsonl") for name, _, _ in PASSES}
    items = json.loads(test_set.read_text(encoding="utf-8"))["items"]

    lines = [f"# Overnight run {directory.name}", ""]
    lines.append(f"Model: {model or 'see overnight.log'}. Test set: {test_set.as_posix()} "
                 "(expected answers are UNVERIFIED drafts).")
    lines += ["", "## Results by conjecture", ""]
    header = ["Conjecture", "Expected"]
    for _, _, short in PASSES:
        header += [f"{short}: answer", f"{short}: gold found", f"{short}: rejected / judged",
                   f"{short}: min"]
    lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for item in items:
        cells = [item["id"], item["expected_status"]]
        for name, _, _ in PASSES:
            row = passes[name].get(item["id"])
            rejected = (f"{row.get('rejected_verdicts', '?')} / "
                        f"{row.get('candidates_judged', '?')}") if row else "-"
            minutes = f"{row['seconds'] / 60:.1f}" if row and "seconds" in row else "-"
            cells += [_answer(row), _gold(row), rejected, minutes]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")

    lines += ["", "Off = Qwen thinking off, On = thinking on. "
              "How to read it: \"gold found = no\" is a retrieval miss (search/citations). "
              "Gold found but a wrong answer is a judging miss. Many rejected answers mean the "
              "model broke the answer format, not that it judged wrongly.", ""]

    lines += ["## Why judge answers were rejected", ""]
    any_rejected = False
    for name, label, _ in PASSES:
        failed: list[tuple[str, dict[str, str]]] = [
            (row["id"], r) for row in passes[name].values()
            for r in row.get("rejected_replies", [])]
        if not failed:
            continue
        any_rejected = True
        lines += [f"### {label}: {len(failed)} rejected", ""]
        for reason, n in Counter(_reason_group(r["reason"]) for _, r in failed).most_common(8):
            lines.append(f"- {n} × {reason}")
        lines += ["", "Examples of raw replies:", ""]
        for item_id, r in failed[:EXAMPLES_PER_PASS]:
            reply = r.get("reply", "").strip().replace("```", "'''")[:REPLY_CHARS]
            lines += [f"- **{item_id} / {r['theorem_id']}**: {r['reason']}", "",
                      "    ```", *[f"    {x}" for x in (reply or "(empty reply)").splitlines()],
                      "    ```", ""]
    if not any_rejected:
        lines += ["None: every judge answer was usable.", ""]

    lines += ["Full logs: overnight.log. Per-pass metrics follow.", ""]
    for name, label, _ in PASSES:
        md = directory / f"{name}.md"
        if md.exists():
            lines += ["---", "", f"## {label} ({name})", "", md.read_text(encoding="utf-8")]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--model", default="")
    args = parser.parse_args(argv)
    directory = Path(args.directory)
    out = directory / "MORNING.md"
    out.write_text(build(directory, Path(args.test_set), args.model), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
