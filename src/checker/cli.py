"""Command line.

    checker check "<conjecture>" [--source DOI|arXiv|title] [--offline] [--index-file F]
    checker search "<query>" [--offline] [--index-file F]
    checker index build <folder of .tex files> --out index.json [--slogans plain|llm]

Exit codes: 0 = the check ran (any verdict), 2 = bad input or setup, 3 = the check failed or
was incomplete (some sources or judgements failed), so the answer can't be relied on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from checker.models import Conjecture
from checker.pipeline import PipelineConfig
from checker.report import STATUS_TEXT, to_json, to_markdown
from checker.settings import Settings, load_dotenv
from checker.wiring import build_pipeline, make_index

MAX_STATEMENT_CHARS = 2000
EXIT_INCOMPLETE = 3


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def _cmd_check(args: argparse.Namespace, settings: Settings) -> int:
    statement = args.statement.strip()
    if not statement or len(statement) > MAX_STATEMENT_CHARS:
        _err(f"The conjecture must be 1 to {MAX_STATEMENT_CHARS} characters.")
        return 2
    if args.max_candidates < 1:
        _err("--max-candidates must be at least 1.")
        return 2
    pipeline = build_pipeline(
        settings,
        offline=args.offline,
        index_file=args.index_file,
        config=PipelineConfig(max_candidates=args.max_candidates),
    )
    estimate = pipeline.estimate_llm_calls()
    _err(f"Up to {estimate} LLM calls for this conjecture (cached calls are free).")
    if estimate > settings.max_llm_calls:
        _err(f"That exceeds CHECKER_MAX_LLM_CALLS={settings.max_llm_calls}. Lower "
             "--max-candidates or raise the limit deliberately.")
        return 2

    def progress(message: str) -> None:
        if args.verbose:
            _err(f"... {message}")

    result = pipeline.run(Conjecture(statement, source=args.source), progress)
    report = result.report
    text = to_json(report) if args.json else to_markdown(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        _err(f"Report written to {args.out}")
    else:
        print(text)
    if not report.stats.complete or report.status.is_failure:
        _err(f"Warning: {STATUS_TEXT[report.status.value]}. Some sources or judgements "
             "failed; see 'Problems' in the report.")
        return EXIT_INCOMPLETE
    return 0


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    from checker.interfaces import HttpClient

    http: HttpClient
    if args.offline or args.index_file:
        from checker.offline import FakeHttp

        http = FakeHttp()
    else:
        from checker.cache import DiskCache
        from checker.http import CachedHttpClient

        http = CachedHttpClient(DiskCache(settings.cache_dir), "theorem_search")
    index = make_index(settings, http, args.index_file)
    for c in index.search(args.query, n_results=args.n):
        paper = c.paper.title if c.paper else "?"
        print(f"{c.score:.3f}  {c.theorem_type or '':<11} {paper}\n       {c.body[:160]}")
    return 0


def _cmd_index_build(args: argparse.Namespace, settings: Settings) -> int:
    from checker.index.build import IndexBuilder
    from checker.index.embed import HashingEmbedder
    from checker.index.extract import LatexTheoremExtractor
    from checker.index.slogans import LLMSloganWriter, PlainSloganWriter
    from checker.index.sources import DirectoryPaperSource
    from checker.interfaces import SloganWriter

    writer: SloganWriter
    if args.slogans == "llm":
        from checker.cache import DiskCache
        from checker.llm.budget import Budget
        from checker.wiring import make_llm

        writer = LLMSloganWriter(make_llm(settings, DiskCache(settings.cache_dir), Budget(10**9)))
    else:
        writer = PlainSloganWriter()
    builder = IndexBuilder(LatexTheoremExtractor(), writer, HashingEmbedder(dim=args.dim))
    folder = Path(args.folder)
    if not folder.is_dir():
        _err(f"Not a folder: {folder}")
        return 2
    index, report = builder.build(DirectoryPaperSource(folder).papers())
    if report.statements == 0:
        _err(f"No theorem statements found in {report.papers} .tex files in {folder}; "
             "nothing written.")
        return 1
    index.save(args.out)
    _err(f"Indexed {report.statements} statements from {report.papers} papers -> {args.out}")
    if report.papers_without_statements:
        _err(f"No statements found in: {', '.join(report.papers_without_statements)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="checker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="check whether a conjecture has been settled")
    check.add_argument("statement", help="the conjecture, in plain English")
    check.add_argument("--source", help="DOI, arXiv ID or title of the paper that stated it")
    check.add_argument("--offline", action="store_true", help="use the built-in demo data")
    check.add_argument("--index-file", help="use our own index (built with `index build`)")
    check.add_argument("--json", action="store_true", help="output JSON instead of Markdown")
    check.add_argument("--out", help="write the report to this file")
    check.add_argument("--max-candidates", type=int, default=30)
    check.add_argument("-v", "--verbose", action="store_true", help="show progress")
    check.set_defaults(func=_cmd_check)

    search = sub.add_parser("search", help="raw theorem search results for a query")
    search.add_argument("query")
    search.add_argument("-n", type=int, default=10)
    search.add_argument("--offline", action="store_true")
    search.add_argument("--index-file")
    search.set_defaults(func=_cmd_search)

    index = sub.add_parser("index", help="build our own index")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    build = index_sub.add_parser("build", help="index every .tex file in a folder")
    build.add_argument("folder")
    build.add_argument("--out", required=True)
    build.add_argument("--slogans", choices=["plain", "llm"], default="plain")
    build.add_argument("--dim", type=int, default=512)
    build.set_defaults(func=_cmd_index_build)

    args = parser.parse_args(argv)
    try:
        return args.func(args, settings)
    except RuntimeError as exc:  # setup problems, e.g. a missing API key
        _err(f"Error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
