"""Build a ready-to-run pipeline, either live (real APIs) or offline (fakes)."""

from __future__ import annotations

import os
from pathlib import Path

from checker.llm.budget import Budget
from checker.llm.client import make_llm_client
from checker.offline import FakeHttp, FakeLLM
from checker.pipeline import Pipeline, PipelineConfig
from checker.retrieval.cache import CachedHttpClient, DiskCache
from checker.retrieval.citations import CitationRetriever, OpenAlexClient
from checker.retrieval.theorem_search import TheoremSearchClient, TheoremSearchRetriever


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


def build_pipeline(offline: bool = False, config: PipelineConfig | None = None) -> Pipeline:
    if offline:
        http = FakeHttp()
        ts = TheoremSearchClient(http, base_url="https://api.theoremsearch.com")
        retrievers = [
            TheoremSearchRetriever(ts),
            CitationRetriever(OpenAlexClient(http, email=""), ts),
        ]
        return Pipeline(FakeLLM(), retrievers, config)

    load_dotenv()
    cache = DiskCache()
    budget = Budget()
    ts_http = CachedHttpClient(cache, "theorem_search")
    oa_http = CachedHttpClient(cache, "openalex")
    ts = TheoremSearchClient(ts_http)
    retrievers = [TheoremSearchRetriever(ts), CitationRetriever(OpenAlexClient(oa_http), ts)]
    return Pipeline(make_llm_client(cache, budget), retrievers, config)
