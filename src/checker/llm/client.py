"""LLM clients over plain HTTP. Both implement interfaces.LLMClient.

Every request is cached on disk (same prompt -> no new call, no new cost) and only real
calls are charged to the run's Budget. Temperature is 0 so cached answers stay valid.
"""

from __future__ import annotations

import requests

from checker.cache import DiskCache
from checker.http import CircuitBreaker, with_retries
from checker.llm.budget import Budget


class _CachedLLM:
    provider = "base"

    def __init__(self, model: str, cache: DiskCache, budget: Budget, timeout: float = 120) -> None:
        self.model = model
        self.cache = cache
        self.budget = budget
        self.timeout = timeout
        self.breaker = CircuitBreaker(threshold=3)

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        request = {
            "provider": self.provider,
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
        }

        def call() -> str:
            self.breaker.check(f"the {self.provider} API")
            self.budget.charge()  # only real calls count toward the limit
            try:
                text = self._call(system, prompt, max_tokens)
            except Exception:
                self.breaker.record(ok=False)
                raise
            self.breaker.record(ok=True)
            return text

        return self.cache.fetch("llm", request, call)

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        raise NotImplementedError


class AnthropicClient(_CachedLLM):
    provider = "anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._api_key = api_key

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = with_retries(
            lambda: requests.post(
                self.url,
                headers={
                    "x-api-key": self._api_key,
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
        )
        blocks = resp.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class OpenAIClient(_CachedLLM):
    provider = "openai"
    url = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._api_key = api_key

    def _call(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = with_retries(
            lambda: requests.post(
                self.url,
                headers={"Authorization": f"Bearer {self._api_key}"},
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
        )
        return resp.json()["choices"][0]["message"]["content"]
