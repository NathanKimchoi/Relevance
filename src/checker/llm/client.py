"""LLM clients over plain HTTP. All implement interfaces.LLMClient.

Every request is cached on disk (same prompt -> no new call, no new cost) and only real
calls are charged to the run's Budget. Temperature is 0 so cached answers stay valid.
"""

from __future__ import annotations

import re

import requests

from checker.cache import DiskCache
from checker.http import CircuitBreaker, ServiceDown, with_retries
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
        return self._complete(system, prompt, max_tokens, json_mode=False)

    def _complete(self, system: str, prompt: str, max_tokens: int, json_mode: bool) -> str:
        request = {
            "provider": self.provider,
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
        }
        if json_mode:
            request["json_mode"] = True  # a different request: cached separately

        def call() -> str:
            self.breaker.check(f"the {self.provider} API")
            self.budget.charge()  # only real calls count toward the limit
            try:
                text = self._call(system, prompt, max_tokens, json_mode)
            except Exception:
                self.breaker.record(ok=False)
                raise
            self.breaker.record(ok=True)
            return text

        return self.cache.fetch("llm", request, call)

    def _call(self, system: str, prompt: str, max_tokens: int, json_mode: bool = False) -> str:
        raise NotImplementedError


class AnthropicClient(_CachedLLM):
    provider = "anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._api_key = api_key

    def _call(self, system: str, prompt: str, max_tokens: int, json_mode: bool = False) -> str:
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

    def _call(self, system: str, prompt: str, max_tokens: int, json_mode: bool = False) -> str:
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


THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove a reasoning model's <think>...</think> section, which may contain braces that
    would confuse the JSON parsing. An unclosed <think> (output cut off) leaves nothing usable."""
    text = THINK_BLOCK.sub("", text)
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


class LocalClient(_CachedLLM):
    """A model running on your own machine behind an OpenAI-compatible server: Ollama,
    LM Studio, llama.cpp's llama-server or vLLM all provide one. No key, no cost.

    Qwen3 thinks out loud by default. With thinking off (the default here) we add Qwen3's
    "/no_think" switch, which makes it answer directly: much faster on a laptop, and enough
    for short JSON answers. Either way any <think> section is removed before parsing.

    complete_json() asks the server for JSON mode (`response_format: json_object`), which
    makes the model's output a valid JSON object: small models often break the format
    otherwise. Used by the judge, only with thinking off (thinking text isn't JSON). If the
    server refuses JSON mode, we note it and ask normally from then on.
    """

    provider = "local"

    def __init__(self, base_url: str, thinking: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.thinking = thinking
        self.json_supported = True

    def _prepare(self, prompt: str, max_tokens: int) -> tuple[str, int]:
        if self.thinking:
            return prompt, max(max_tokens, 4096)  # room to think before answering
        return f"{prompt}\n\n/no_think", max_tokens

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        prompt, max_tokens = self._prepare(prompt, max_tokens)
        return self._complete(system, prompt, max_tokens, json_mode=False)

    def complete_json(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        prompt, max_tokens = self._prepare(prompt, max_tokens)
        use_json = self.json_supported and not self.thinking
        return self._complete(system, prompt, max_tokens, json_mode=use_json)

    def _call(self, system: str, prompt: str, max_tokens: int, json_mode: bool = False) -> str:
        try:
            return self._post(system, prompt, max_tokens, json_mode)
        except requests.ConnectionError as exc:  # nothing listening: say how to fix it
            raise ServiceDown(
                f"no local model server at {self.url}. Start it (Ollama: `ollama serve`, then "
                f"`ollama pull {self.model}`; LM Studio: load the model and start the server) "
                "or set LOCAL_LLM_URL."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if json_mode and status in (400, 422):  # server doesn't do JSON mode
                self.json_supported = False
                return self._post(system, prompt, max_tokens, json_mode=False)
            raise

    def _post(self, system: str, prompt: str, max_tokens: int, json_mode: bool) -> str:
        body: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = with_retries(
            lambda: requests.post(self.url, json=body, timeout=self.timeout),
            attempts=2,  # a local server is either up or not; don't wait long
        )
        message = resp.json()["choices"][0]["message"]
        return strip_thinking(message.get("content") or "")
