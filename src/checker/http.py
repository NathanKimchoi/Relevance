"""JSON over HTTP with retries and caching. Implements interfaces.HttpClient."""

from __future__ import annotations

import time
from collections.abc import Callable

import requests

from checker.cache import DiskCache

RETRY_STATUS = {429, 500, 502, 503, 504, 529}  # 529: Anthropic "overloaded"


class NotFound(Exception):
    """The service answered 404: the thing asked for doesn't exist there."""


class AuthError(RuntimeError):
    """401/403: the key is missing, wrong or not allowed. Retrying won't help; stop the run."""


class ServiceDown(RuntimeError):
    """The circuit breaker is open: the service failed repeatedly, so calls fail at once."""


def with_retries(
    send: Callable[[], requests.Response],
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] | None = None,
) -> requests.Response:
    """Retry rate limits, server errors and connection failures, waiting longer each time.

    Seen live on 2026-12-01: Theorem Search intermittently returned server errors.
    404 raises NotFound, 401/403 raise AuthError; other client errors raise at once, since
    retrying won't help.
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
            if resp.status_code in (401, 403):
                raise AuthError(f"{resp.status_code} from {getattr(resp, 'url', 'the service')}: "
                                "check the API key")
            if resp.status_code not in RETRY_STATUS or attempt == attempts:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait(min(float(retry_after), 60.0))
                continue
        wait(base_delay * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


class CircuitBreaker:
    """After `threshold` calls in a row fail (each after its own retries), fail at once for
    `cooldown` seconds instead of waiting through more retries.

    Seen in review: with Theorem Search down, a run made 93 calls and waited 9 minutes before
    reporting. With the breaker it gives up after a couple of failed calls.
    """

    def __init__(self, threshold: int = 2, cooldown: float = 120.0) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.open_until = 0.0

    def check(self, name: str) -> None:
        if time.monotonic() < self.open_until:
            raise ServiceDown(f"{name} is failing repeatedly; skipped (circuit breaker open)")

    def record(self, ok: bool) -> None:
        if ok:
            self.failures = 0
            return
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.monotonic() + self.cooldown


class CachedHttpClient:
    """Retries transient failures, stops calling a service that keeps failing, and caches
    every successful response on disk."""

    def __init__(
        self,
        cache: DiskCache,
        namespace: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        attempts: int = 3,
        base_delay: float = 1.0,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.cache = cache
        self.namespace = namespace
        self.headers = headers or {}
        self.timeout = timeout
        self.attempts = attempts
        self.base_delay = base_delay
        self.breaker = breaker or CircuitBreaker()

    def _send(self, send: Callable[[], requests.Response]) -> dict:
        self.breaker.check(self.namespace)
        try:
            resp = with_retries(send, self.attempts, self.base_delay)
        except (NotFound, AuthError):
            self.breaker.record(ok=True)  # the service answered; it isn't down
            raise
        except Exception:
            self.breaker.record(ok=False)
            raise
        self.breaker.record(ok=True)
        return resp.json()

    def get_json(self, url: str, params: dict | None = None) -> dict:
        request = {"method": "GET", "url": url, "params": params or {}}
        return self.cache.fetch(self.namespace, request, lambda: self._send(
            lambda: requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
        ))

    def post_json(self, url: str, body: dict) -> dict:
        request = {"method": "POST", "url": url, "body": body}
        return self.cache.fetch(self.namespace, request, lambda: self._send(
            lambda: requests.post(url, json=body, headers=self.headers, timeout=self.timeout)
        ))
