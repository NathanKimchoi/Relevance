"""Minimal LLM clients over HTTP, with caching and the cost guard.

Only `complete(system, prompt)` is needed by the pipeline, so providers stay swappable.
"""

from __future__ import annotations

import os
from typing import Protocol

import requests

from checker.llm.budget import Budget
from checker.retrieval.cache import DiskCache


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str: ...


class _CachedLLM:
    provider = "base"

    def __init__(self, model: str, cache: DiskCache, budget: Budget, timeout: float = 120) -> None:
        self.model = model
        self.cache = cache
        self.budget = budget
        self.timeout = timeout

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        request = {
            "provider": self.provider,
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
        }

        def call() -> str:
            self.budget.charge()  # only real calls count toward the limit
            return self._call(system, prompt, max_tokens)

        return self.cache.fetch("llm", request, call)

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        raise NotImplementedError


class AnthropicClient(_CachedLLM):
    provider = "anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = requests.post(
            self.url,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class OpenAIClient(_CachedLLM):
    provider = "openai"
    url = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def make_llm_client(cache: DiskCache, budget: Budget) -> LLMClient:
    """Build the client named by CHECKER_LLM_PROVIDER from environment variables."""
    provider = os.environ.get("CHECKER_LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Set ANTHROPIC_API_KEY (see .env.example), or use --offline.")
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        return AnthropicClient(api_key=key, model=model, cache=cache, budget=budget)
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        model = os.environ.get("OPENAI_MODEL")
        if not key or not model:
            raise RuntimeError("Set OPENAI_API_KEY and OPENAI_MODEL (see .env.example).")
        return OpenAIClient(api_key=key, model=model, cache=cache, budget=budget)
    raise RuntimeError(f"Unknown CHECKER_LLM_PROVIDER: {provider}")
