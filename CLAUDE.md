# Conjecture checker

Given a math conjecture, find theorems in the literature that may settle it and judge each one.

## Rules
- Python 3.11+, type hints everywhere, pytest for tests, ruff for lint.
- Runtime dependencies are kept minimal: `requests` for HTTP, `flask` for the web page.
  LLM providers are called over plain HTTP in `src/checker/llm/`.
- Every external API call goes through `retrieval/` or `llm/` and is cached by `retrieval/cache.py`.
  Tests never hit the network; mock all APIs (see `tests/fakes.py`).
- Retrieval sources implement the `Retriever` interface in `retrieval/base.py`,
  so sources can be swapped without touching the pipeline.
- Judge prompts live in `judge/prompts/` as versioned files (v1, v2...).
  Never edit an old version; add a new one.
- Every verdict must include the exact theorem text and link it rests on.
  The judge's quote must be a verbatim substring of the theorem text, or the verdict is rejected.
- If evidence is weak, the status is "no evidence found", never a guess.
- Never commit secrets. Keys come from environment variables listed in `.env.example`.
- Cost guard: stop and ask before any run that would make more than 500 LLM calls
  (`CHECKER_MAX_LLM_CALLS`, enforced in `llm/budget.py`).
- Never edit files in `eval/benchmark/` (human-labelled data).

## Commands
- Tests: `pytest`
- Lint: `ruff check .`
- Check a conjecture: `python -m checker.cli check "..."`
- Offline demo (fake APIs): `python -m checker.cli check --offline "..."`
- Evaluate: `python -m eval.run_eval --split dev`
- Web page: `python -m checker.web.app`

## Definition of done for any task
Tests pass, lint passes, README updated if behaviour changed, one commit per task.
