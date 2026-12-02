"""Our own theorem index: the parts the Theorem Search API does for us today.

Status: first working versions, small-scale and tested offline. They follow the design in
the Theorem Search paper (arXiv:2602.05216) so each can be upgraded in place:

    sources.py      DirectoryPaperSource     .tex files -> SourcePaper        (PaperSource)
    extract.py      LatexTheoremExtractor    paper -> theorem statements      (TheoremExtractor)
    context.py      first_section            paper -> context for slogans
    slogans.py      PlainSloganWriter        statement -> plain text          (SloganWriter)
                    LLMSloganWriter          statement -> LLM-written slogan  (SloganWriter)
    embed.py        HashingEmbedder          text -> vector (toy, no model)   (Embedder)
    store.py        InMemoryVectorStore      binary shortlist + cosine rerank (VectorStore)
    local_index.py  LocalIndex               search + paper lookup            (TheoremIndex)
    build.py        IndexBuilder             runs the steps above

Upgrade path, one file at a time (the rest keeps working):
  - embed.py: add a Qwen3-Embedding class with the same `embed` method.
  - store.py: add a pgvector class with the same `add`/`search` methods.
  - extract.py: add plasTeX-based extraction ahead of the regex fallback.
  - sources.py: add an arXiv bulk-source reader.
Then build the index with `checker index build` and run with `--index-file`.
"""
