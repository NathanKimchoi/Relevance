"""Cost guard: cap the number of real (uncached) LLM calls in one run."""

from __future__ import annotations

import os


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, max_calls: int | None = None) -> None:
        if max_calls is None:
            max_calls = int(os.environ.get("CHECKER_MAX_LLM_CALLS", "500"))
        self.max_calls = max_calls
        self.calls = 0

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls

    def charge(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"Stopped after {self.calls} LLM calls (limit {self.max_calls}). "
                "Raise CHECKER_MAX_LLM_CALLS only after checking the expected cost."
            )
        self.calls += 1
