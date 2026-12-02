"""JSON over HTTP with retries and caching. Implements interfaces.HttpClient."""

from __future__ import annotations

import time
from collections.abc import Callable

import requests

from checker.cache import DiskCache

RETRY_STATUS = {429, 500, 502, 503, 504, 529}  # 529: Anthropic "overloaded"


class NotFound(Exception):
    """The service answered 404: the thing asked for doesn't exist there."""


def with_retries(
    send: Callable[[], requests.Response],
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] | None = None,
) -> requests.Response:
    """Retry rate limits, server errors and connection failures, waiting longer each time.

    Seen live on 2026-12-01: Theorem Search intermittently returned server errors.
    404 raises NotFound; other client errors (400, 401...) raise at once, since retrying
    won't help.
    """
    wait = sleep or time.sleep  # looked up at call time, so tests can replace time.sleep
    for attempt in range(1, attempts + 1):
        try:
            resp = send()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
        else:
            if resp.status_code == 404:
                raise NotFound(getattr(resp, "url", ""))
            if resp.status_code not in RETRY_STATUS or attempt == attempts:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait(min(float(retry_after), 60.0))
                continue
        wait(base_delay * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


class CachedHttpClient:
    """Retries transient failures; caches every successful response on disk."""

    def __init__(
        self,
        cache: DiskCache,
        namespace: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        attempts: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        self.cache = cache
        self.namespace = namespace
        self.headers = headers or {}
        self.timeout = timeout
        self.attempts = attempts
        self.base_delay = base_delay

    def get_json(self, url: str, params: dict | None = None) -> dict:
        request = {"method": "GET", "url": url, "params": params or {}}

        def call() -> dict:
            resp = with_retries(
                lambda: requests.get(
                    url, params=params, headers=self.headers, timeout=self.timeout
                ),
                self.attempts,
                self.base_delay,
            )
            return resp.json()

        return self.cache.fetch(self.namespace, request, call)

    def post_json(self, url: str, body: dict) -> dict:
        request = {"method": "POST", "url": url, "body": body}

        def call() -> dict:
            resp = with_retries(
                lambda: requests.post(url, json=body, headers=self.headers, timeout=self.timeout),
                self.attempts,
                self.base_delay,
            )
            return resp.json()

        return self.cache.fetch(self.namespace, request, call)
