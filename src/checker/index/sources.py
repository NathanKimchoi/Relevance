"""Where papers come from when building our own index.

DirectoryPaperSource reads one paper per .tex file. Later: an arXiv bulk-source reader
(S3 tarballs or a pre-parsed Hugging Face copy) with the same `papers()` method.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from checker.index.models import SourcePaper
from checker.text import collapse_whitespace, parse_arxiv_id

_TITLE = re.compile(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_YEAR = re.compile(r"%\s*year:\s*(\d{4})", re.IGNORECASE)


class DirectoryPaperSource:
    """Implements interfaces.PaperSource: every *.tex file in a folder is one paper.

    The file name (without .tex) is the paper ID; if it is an arXiv ID (e.g. 2208.10936.tex)
    it is also recorded as such. The title comes from \\title{...}; an optional comment
    line '% year: 2022' gives the year.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def papers(self) -> Iterator[SourcePaper]:
        for path in sorted(self.directory.glob("*.tex")):
            latex = path.read_text(errors="replace")
            title_match = _TITLE.search(latex)
            year_match = _YEAR.search(latex)
            arxiv = parse_arxiv_id(path.stem)
            yield SourcePaper(
                paper_id=path.stem,
                title=collapse_whitespace(title_match.group(1)) if title_match else path.stem,
                latex=latex,
                year=int(year_match.group(1)) if year_match else None,
                arxiv_id=arxiv,
                link=f"https://arxiv.org/abs/{arxiv}" if arxiv else None,
            )
