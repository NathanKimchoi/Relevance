"""Shared test helpers. No test touches the network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from checker.models import Conjecture

FIXTURES = Path(__file__).parent / "fixtures"

PLANAR = Conjecture("Every planar graph can be properly colored with four colors.")
GOLDBACH = Conjecture(
    "Every even integer greater than 2 is the sum of two primes.",
    source="[demo] Letter on sums of primes",
)
UNKNOWN = Conjecture("Every widget is a gadget.")


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


class RoutedHttp:
    """Fake HttpClient: the first route whose key is in the URL answers.

    A route's value is a dict (returned as is) or a function (url, params) -> dict.
    Every request is recorded in `.requests`.
    """

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[tuple[str, str, Any]] = []

    def _answer(self, method: str, url: str, payload: Any) -> dict:
        self.requests.append((method, url, payload))
        for key, answer in self.routes.items():
            if key in url:
                return answer(url, payload) if callable(answer) else answer
        raise AssertionError(f"unexpected {method} {url}")

    def get_json(self, url: str, params: dict | None = None) -> dict:
        return self._answer("GET", url, params or {})

    def post_json(self, url: str, body: dict) -> dict:
        return self._answer("POST", url, body)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """Each test gets its own cache folder and no real keys from the environment."""
    monkeypatch.setenv("CHECKER_CACHE_DIR", str(tmp_path / "cache"))
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CHECKER_MAX_LLM_CALLS",
                "THEOREM_SEARCH_MODE", "CHECKER_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # so a developer's .env is never read by tests
