"""Every setting in one place, read from environment variables (and a .env file).

See .env.example for the variable names. Keys are excluded from repr() so they never end
up in logs or error messages.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file without overriding the real environment."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "anthropic"
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_model: str = "claude-sonnet-5-5"
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = ""
    local_url: str = "http://localhost:11434/v1"  # Ollama's default; LM Studio uses :1234
    local_model: str = "qwen3:8b"
    local_thinking: bool = False
    local_timeout: float = 600.0  # seconds per call; a laptop can be slow
    openalex_email: str = ""
    theorem_search_url: str = "https://api.theoremsearch.com"
    theorem_search_mode: str = "graph"
    max_llm_calls: int = 500
    cache_dir: str = ".cache"
    openalex_cache_days: float = 30.0  # citation lists go stale; refetch after this
    judge_prompt_version: str = "v2"
    n_queries: int = 4
    max_citing_papers: int = 30
    expand_dependencies: bool = False  # follow /graph/statement links (not yet checked live)
    llm_cutoff: str = ""  # YYYY-MM-DD training cutoff of the judge model, for evaluation
    feedback_file: str = "feedback/feedback.jsonl"  # where "this verdict is wrong" goes

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        d = cls()
        return cls(
            llm_provider=e.get("CHECKER_LLM_PROVIDER", d.llm_provider).lower(),
            anthropic_api_key=e.get("ANTHROPIC_API_KEY", ""),
            anthropic_model=e.get("ANTHROPIC_MODEL") or d.anthropic_model,
            openai_api_key=e.get("OPENAI_API_KEY", ""),
            openai_model=e.get("OPENAI_MODEL", ""),
            local_url=e.get("LOCAL_LLM_URL") or d.local_url,
            local_model=e.get("LOCAL_LLM_MODEL") or d.local_model,
            local_thinking=e.get("LOCAL_LLM_THINKING", "") in ("1", "true", "yes"),
            local_timeout=float(e.get("LOCAL_LLM_TIMEOUT") or d.local_timeout),
            openalex_email=e.get("OPENALEX_EMAIL", ""),
            theorem_search_url=e.get("THEOREM_SEARCH_URL") or d.theorem_search_url,
            theorem_search_mode=(e.get("THEOREM_SEARCH_MODE") or d.theorem_search_mode).lower(),
            max_llm_calls=int(e.get("CHECKER_MAX_LLM_CALLS") or d.max_llm_calls),
            cache_dir=e.get("CHECKER_CACHE_DIR") or d.cache_dir,
            openalex_cache_days=float(
                e.get("CHECKER_OPENALEX_CACHE_DAYS") or d.openalex_cache_days
            ),
            judge_prompt_version=e.get("CHECKER_JUDGE_PROMPT") or d.judge_prompt_version,
            n_queries=int(e.get("CHECKER_N_QUERIES") or d.n_queries),
            max_citing_papers=int(e.get("CHECKER_MAX_CITING_PAPERS") or d.max_citing_papers),
            expand_dependencies=e.get("CHECKER_EXPAND_DEPENDENCIES", "") in ("1", "true", "yes"),
            llm_cutoff=e.get("CHECKER_LLM_CUTOFF", ""),
            feedback_file=e.get("CHECKER_FEEDBACK_FILE") or d.feedback_file,
        )
