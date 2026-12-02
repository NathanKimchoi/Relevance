"""Disk cache for every external response (APIs and LLM calls).

Why: reruns and debugging cost nothing, experiments can be reproduced, and if a provider
changes its terms or shuts down, the responses we already used are kept.

Each namespace can have a maximum age (e.g. citation lists go stale; LLM answers don't).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# Request fields that identify the caller rather than the question; left out of cache keys
# so that, e.g., changing the OpenAlex contact email doesn't invalidate the cache.
IGNORED_KEY_FIELDS = {"mailto", "api_key"}


def _strip_ignored(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {k: _strip_ignored(v) for k, v in payload.items() if k not in IGNORED_KEY_FIELDS}
    if isinstance(payload, list):
        return [_strip_ignored(v) for v in payload]
    return payload


class DiskCache:
    def __init__(
        self,
        directory: str | Path | None = None,
        max_age_days: dict[str, float] | None = None,
    ) -> None:
        self.directory = Path(directory or os.environ.get("CHECKER_CACHE_DIR", ".cache"))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_age_days = max_age_days or {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(namespace: str, request: Any) -> str:
        raw = json.dumps(_strip_ignored(request), sort_keys=True, ensure_ascii=False)
        return f"{namespace}-{hashlib.sha256(raw.encode()).hexdigest()[:32]}"

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, namespace: str, request: Any) -> Any | None:
        path = self._path(self.key(namespace, request))
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        max_age = self.max_age_days.get(namespace)
        if max_age is not None:
            saved = datetime.fromisoformat(record["saved_at"])
            if datetime.now(UTC) - saved > timedelta(days=max_age):
                return None
        return record["response"]

    def set(self, namespace: str, request: Any, response: Any) -> None:
        record = {
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request": _strip_ignored(request),
            "response": response,
        }
        path = self._path(self.key(namespace, request))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1))
        tmp.replace(path)  # atomic: a crash never leaves a half-written cache file

    def fetch(self, namespace: str, request: Any, call: Callable[[], Any]) -> Any:
        """The cached response for `request`, or run `call` and cache its result.

        Failed calls raise and are not cached.
        """
        cached = self.get(namespace, request)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        response = call()
        self.set(namespace, request, response)
        return response
