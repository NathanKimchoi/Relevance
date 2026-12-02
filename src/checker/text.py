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
