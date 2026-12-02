"""LLM access over plain HTTP, cached, with a per-run cost guard.

- client.AnthropicClient / client.OpenAIClient implement interfaces.LLMClient
- budget.Budget caps real calls per run; budget.CountingLLM counts all calls for stats
"""

from checker.llm.budget import Budget, BudgetExceeded, CountingLLM
from checker.llm.client import AnthropicClient, OpenAIClient

__all__ = ["AnthropicClient", "Budget", "BudgetExceeded", "CountingLLM", "OpenAIClient"]
