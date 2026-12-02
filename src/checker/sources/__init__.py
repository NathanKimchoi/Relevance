"""Adapters for external services. Each one implements a Protocol from interfaces.py.

- theorem_search.TheoremSearchIndex  -> TheoremIndex   (Theorem Search API)
- openalex.OpenAlexCitations         -> CitationSource (OpenAlex API)

To add a service (e.g. Semantic Scholar as a second CitationSource), add a module here
that implements the Protocol, then choose it in wiring.py.
"""
