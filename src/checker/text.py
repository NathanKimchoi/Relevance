"""Small text helpers shared across sources: titles, DOIs, arXiv IDs."""

from __future__ import annotations

import re
import unicodedata

DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)
ARXIV_ID_RE = re.compile(
    r"^(?:arxiv:|https?://arxiv\.org/(?:abs|pdf)/)?"
    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?(?:\.pdf)?$",
    re.IGNORECASE,
)
_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(.+)$", re.IGNORECASE)
_ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?$", re.IGNORECASE)


def normalise_title(title: str) -> str:
    """Lower case, accents removed, punctuation and whitespace collapsed.

    "Szemerédi's Theorem -- Part 2" and "Szemeredi's theorem: part 2" compare equal.
    """
    text = unicodedata.normalize("NFKD", title)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_arxiv_version(arxiv_id: str | None) -> str | None:
    """'2208.10936v3' -> '2208.10936'. Old-style IDs like 'solv-int/9901001' are unchanged."""
    if not arxiv_id:
        return None
    return re.sub(r"v\d+$", "", arxiv_id.strip().lower())


def parse_doi(text: str) -> str | None:
    m = DOI_RE.match(text.strip())
    return m.group(1) if m else None


def parse_arxiv_id(text: str) -> str | None:
    """An arXiv ID typed by a user ('arXiv:2208.10936', a URL, or the bare ID)."""
    m = ARXIV_ID_RE.match(text.strip())
    return strip_arxiv_version(m.group(1)) if m else None


def arxiv_id_from_link(value: str | None) -> str | None:
    """An arXiv ID inside a DOI (10.48550/arxiv.X) or an arxiv.org URL, else None."""
    if not value:
        return None
    m = _ARXIV_DOI_RE.search(value) or _ARXIV_URL_RE.search(value)
    return strip_arxiv_version(m.group(1)) if m else None


_STOPWORDS = frozenset(
    "a an the of is are be and or to in for with that this any every each let then if on at "
    "by as its it we there such which where when all some not no from has have can".split()
)


def content_words(text: str) -> set[str]:
    """Lower-case words of 2+ letters, without stopwords or LaTeX command names."""
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    return {w for w in re.findall(r"[a-z][a-z0-9]+", text.lower()) if w not in _STOPWORDS}


def word_overlap(a: str, b: str) -> float:
    """Cheap similarity in [0, 1]: shared content words, normalised (cosine on word sets)."""
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / (len(wa) * len(wb)) ** 0.5
