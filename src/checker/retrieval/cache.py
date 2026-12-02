"""Disk cache for every external API response.

Why: reruns and debugging cost nothing, experiments can be reproduced, and if a
provider changes terms or shuts down, the responses we already used are kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests


class DiskCache:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory or os.environ.get("CHECKER_CACHE_DIR", ".cache"))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(namespace: str, payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(raw.encode()).hexdigest()[:32]
        return f"{namespace}-{digest}"

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text())["response"]

    def set(self, key: str, request: Any, response: Any) -> None:
        record = {
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request": request,
            "response": response,
        }
        self._path(key).write_text(json.dumps(record, ensure_ascii=False, indent=1))

    def fetch(self, namespace: str, request: Any, call: Callable[[], Any]) -> Any:
        """Return the cached response for `request`, or run `call` and cache its result."""
        key = self.key(namespace, request)
        cached = self.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        response = call()
        self.set(key, request, response)
        return response


RETRY_STATUS = {429, 500, 502, 503, 504}


def with_retries(
    send: Callable[[], requests.Response],
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Retry on rate limits, server errors and connection failures, waiting longer each time.

    Seen live on 2026-12-01: Theorem Search intermittently returned server errors.
    Errors other than 429/5xx (e.g. 400, 404) are raised at once: retrying won't help.
    """
    for attempt in range(1, attempts + 1):
        try:
            resp = send()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
        else:
            if resp.status_code not in RETRY_STATUS or attempt == attempts:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                sleep(min(float(retry_after), 60.0))
                continue
        sleep(base_delay * 2 ** (attempt - 1))
    raise RuntimeError("unreachable")


class CachedHttpClient:
    """JSON-over-HTTP client: retries transient failures, caches every response on disk."""

    def __init__(
        self,
        cache: DiskCache,
        namespace: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        attempts: int = 3,
    ) -> None:
        self.cache = cache
        self.namespace = namespace
        self.headers = headers or {}
        self.timeout = timeout
        self.attempts = attempts

    def get_json(self, url: str, params: dict | None = None) -> dict:
        request = {"method": "GET", "url": url, "params": params or {}}

        def call() -> dict:
            return with_retries(
                lambda: requests.get(url, params=params, headers=self.headers,
                                     timeout=self.timeout),
                self.attempts,
            ).json()

        return self.cache.fetch(self.namespace, request, call)

    def post_json(self, url: str, body: dict) -> dict:
        request = {"method": "POST", "url": url, "body": body}

        def call() -> dict:
            return with_retries(
                lambda: requests.post(url, json=body, headers=self.headers,
                                      timeout=self.timeout),
                self.attempts,
            ).json()

        return self.cache.fetch(self.namespace, request, call)
