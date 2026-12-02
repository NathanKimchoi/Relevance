"""Cost guard: cap the number of real (uncached) LLM calls per pipeline run."""

from __future__ import annotations

import os


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Counts real LLM calls. The pipeline resets it at the start of each run."""

    def __init__(self, max_calls: int | None = None) -> None:
        if max_calls is None:
            max_calls = int(os.environ.get("CHECKER_MAX_LLM_CALLS", "500"))
        self.max_calls = max_calls
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def charge(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"Stopped after {self.calls} LLM calls (limit {self.max_calls}). "
                "Raise CHECKER_MAX_LLM_CALLS only after checking the expected cost."
            )
        self.calls += 1


class CountingLLM:
    """Wraps an LLM client and counts every request, cached or not (for run statistics)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.model = getattr(inner, "model", "unknown")
        self.calls = 0

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        self.calls += 1
        return self.inner.complete(system, prompt, max_tokens)

    def complete_json(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        """JSON mode when the wrapped client has one, else a normal completion."""
        self.calls += 1
        if hasattr(self.inner, "complete_json"):
            return self.inner.complete_json(system, prompt, max_tokens)
        return self.inner.complete(system, prompt, max_tokens)
