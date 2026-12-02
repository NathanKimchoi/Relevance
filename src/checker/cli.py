"""Command line: `checker check "..."` and `checker search "..."`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from checker.config import build_pipeline, load_dotenv
from checker.models import Conjecture
from checker.pipeline import PipelineConfig
from checker.report import to_json, to_markdown


def _cmd_check(args: argparse.Namespace) -> int:
    config = PipelineConfig(max_candidates=args.max_candidates)
    pipeline = build_pipeline(offline=args.offline, config=config)
    estimate = pipeline.estimate_llm_calls()
    limit = int(os.environ.get("CHECKER_MAX_LLM_CALLS", "500"))
    print(f"Up to {estimate} LLM calls for this conjecture (cached calls are free).",
          file=sys.stderr)
    if estimate > limit:
        print(f"That exceeds CHECKER_MAX_LLM_CALLS={limit}. Lower --max-candidates "
              "or raise the limit deliberately.", file=sys.stderr)
        return 2

    report = pipeline.run(Conjecture(args.statement, source=args.source))
    text = to_json(report) if args.json else to_markdown(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"Report written to {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    pipeline = build_pipeline(offline=args.offline)
    retriever = pipeline.retrievers[0]
    for c in retriever.retrieve(Conjecture(args.query), [args.query]):
        paper = c.paper.title if c.paper else "?"
        print(f"{c.score:.3f}  {c.theorem_id}  {paper}\n       {c.body[:160]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="checker", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="check whether a conjecture has been settled")
    check.add_argument("statement", help="the conjecture, in plain English")
    check.add_argument("--source", help="title or DOI of the paper that stated it")
    check.add_argument("--offline", action="store_true", help="use the built-in demo data")
    check.add_argument("--json", action="store_true", help="output JSON instead of Markdown")
    check.add_argument("--out", help="write the report to this file")
    check.add_argument("--max-candidates", type=int, default=30)
    check.set_defaults(func=_cmd_check)

    search = sub.add_parser("search", help="raw Theorem Search results for a query")
    search.add_argument("query")
    search.add_argument("--offline", action="store_true")
    search.set_defaults(func=_cmd_search)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
