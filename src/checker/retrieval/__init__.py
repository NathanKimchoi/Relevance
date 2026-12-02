"""Retrievers: the ways the pipeline finds candidate theorems.

- search.SearchRetriever      runs the generated queries through a TheoremIndex
- citations.CitationRetriever reads papers that cite the conjecture's source paper
- merge.merge_candidates      de-duplicates what all retrievers found

Both retrievers take a TheoremIndex, so they work the same with the Theorem Search API or
with our own index (index.local_index.LocalIndex).
"""
