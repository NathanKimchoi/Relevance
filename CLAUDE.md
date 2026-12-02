# Conjecture checker

Given a math conjecture, find theorems in the literature that may settle it and judge each one.
Read ARCHITECTURE.md and src/checker/interfaces.py before changing structure.

## Rules
- Python 3.11+, type hints everywhere. `pytest`, `ruff check .` and `mypy` must all pass.
- Components talk only through the Protocols in `interfaces.py`. Only `wiring.py` (and the
  CLI's `index build`) chooses implementations. New implementations go in `tests/test_interfaces.py`.
- Data passed between components uses the dataclasses in `models.py`; raw API JSON never
  leaves `sources/`.
- Runtime dependencies stay minimal: `requests`, `flask`. LLM providers are called over HTTP
  in `llm/client.py`.
- Every external call goes through `http.CachedHttpClient` or an `llm/` client, so it is
  cached (`cache.py`) and retried (`http.with_retries`). Tests never hit the network: use
  `checker.offline` fakes or `tests/conftest.RoutedHttp`.
- When a live API response shape is checked, save a sample in `tests/fixtures/` with a
  `_note` saying where and when it came from, and test the parser against it.
- Judge prompts live in `judge/prompts/` as versioned files (v1, v2...). Never edit an old
  version; add a new one.
- Every verdict must quote the theorem verbatim (enforced in `judge/judge.py`).
- Weak evidence gives "no evidence found", never a guess.
- Never commit secrets. Keys come from environment variables listed in `.env.example` and
  are read only in `settings.py`.
- Cost guard: stop and ask before any run that could exceed `CHECKER_MAX_LLM_CALLS` (500)
  LLM calls. The CLI and eval enforce this; keep it that way.
- Never create or edit files in `eval/benchmark/` except `demo.json` (human-labelled data).
  Suggestions go in `eval/drafts/` marked `"needs_verification": true`.
- A run where something failed must never be reported as "no evidence found" (see status.py).

## Commands
- All checks: `pytest && ruff check . && mypy`
- Check a conjecture: `checker check "..." [--source DOI|arXiv|title]`
- Offline demo: `checker check --offline "..."`
- Own index: `checker index build <folder of .tex> --out index.json`, then `--index-file index.json`
- Evaluate: `python -m eval.run_eval --split dev [--offline]`
- Web page: `python -m checker.web.app`

## Definition of done for any task
All checks pass, README/ARCHITECTURE updated if behaviour or structure changed, one commit per task.
