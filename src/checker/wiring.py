"""The one place that decides which implementation of each component is used.

Everything else depends only on the Protocols in interfaces.py. To swap a component
(our own index, a second citation source, a different judge), change it here.

    build_pipeline(settings)                       live APIs
    build_pipeline(settings, offline=True)         demo world, no network, no keys
    build_pipeline(settings, index_file="x.json")  our own index instead of Theorem Search
"""

from __future__ import annotations

from pathlib import Path

from checker.cache import DiskCache
from checker.http import CachedHttpClient
from checker.interfaces import (
    CandidateExpander,
    CitationSource,
    HttpClient,
    LLMClient,
    Retriever,
    TheoremIndex,
)
from checker.judge.judge import LLMJudge
from checker.llm.budget import Budget, CountingLLM
from checker.llm.client import AnthropicClient, LocalClient, OpenAIClient
from checker.offline import FakeHttp, FakeLLM
from checker.pipeline import Pipeline, PipelineConfig
from checker.queries import LLMQueryGenerator
from checker.retrieval.citations import CitationRetriever
from checker.retrieval.dependencies import DependencyExpander
from checker.retrieval.search import SearchRetriever
from checker.settings import Settings
from checker.sources.openalex import OpenAlexCitations
from checker.sources.theorem_search import TheoremSearchIndex


def make_llm(settings: Settings, cache: DiskCache, budget: Budget) -> LLMClient:
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY (see .env.example), or use --offline.")
        return AnthropicClient(
            api_key=settings.anthropic_api_key, model=settings.anthropic_model,
            cache=cache, budget=budget,
        )
    if settings.llm_provider == "openai":
        if not (settings.openai_api_key and settings.openai_model):
            raise RuntimeError("Set OPENAI_API_KEY and OPENAI_MODEL (see .env.example).")
        return OpenAIClient(
            api_key=settings.openai_api_key, model=settings.openai_model,
            cache=cache, budget=budget,
        )
    if settings.llm_provider == "local":
        return LocalClient(
            base_url=settings.local_url, model=settings.local_model,
            thinking=settings.local_thinking, cache=cache, budget=budget,
            timeout=settings.local_timeout,
        )
    raise RuntimeError(f"Unknown CHECKER_LLM_PROVIDER: {settings.llm_provider!r} "
                       "(use anthropic, openai or local)")


def make_index(settings: Settings, http: HttpClient, index_file: str | Path | None) -> TheoremIndex:
    if index_file:
        from checker.index.local_index import LocalIndex  # only needed for our own index

        return LocalIndex.load(index_file)
    return TheoremSearchIndex(
        http, base_url=settings.theorem_search_url, mode=settings.theorem_search_mode
    )


def build_pipeline(
    settings: Settings | None = None,
    offline: bool = False,
    index_file: str | Path | None = None,
    config: PipelineConfig | None = None,
) -> Pipeline:
    settings = settings or Settings.from_env()
    budget = Budget(settings.max_llm_calls)

    ts_http: HttpClient
    oa_http: HttpClient
    raw_llm: LLMClient
    if offline:
        ts_http = oa_http = FakeHttp()
        raw_llm = FakeLLM()
        email = ""
    else:
        cache = DiskCache(
            settings.cache_dir, max_age_days={"openalex": settings.openalex_cache_days}
        )
        # Theorem Search returned intermittent server errors live: 4 attempts (waits 1+2+4 s),
        # and the circuit breaker stops after 2 failed calls in a row so an outage fails fast.
        ts_http = CachedHttpClient(cache, "theorem_search", attempts=4, base_delay=1.0)
        oa_http = CachedHttpClient(cache, "openalex")
        raw_llm = make_llm(settings, cache, budget)
        email = settings.openalex_email

    llm = CountingLLM(raw_llm)
    index = make_index(settings, ts_http, index_file)
    citations: CitationSource = OpenAlexCitations(oa_http, email=email)
    retrievers: list[Retriever] = [
        SearchRetriever(index),
        CitationRetriever(citations, index, max_citing_papers=settings.max_citing_papers),
    ]
    expanders: list[CandidateExpander] = []
    if settings.expand_dependencies and isinstance(index, TheoremSearchIndex):
        expanders.append(DependencyExpander(index))
    return Pipeline(
        queries=LLMQueryGenerator(llm, n=settings.n_queries),
        retrievers=retrievers,
        judge=LLMJudge(llm, settings.judge_prompt_version),
        config=config,
        budget=budget,
        llm_meter=llm,
        expanders=expanders,
    )
