"""Context given to the slogan writer.

The Theorem Search paper found the paper's first section (usually the introduction) the
best extra context: it's where notation is defined. Their ablation: Hit@20 73.7% with the
statement alone, 76.3% with the first section.
"""

from __future__ import annotations

import re

from checker.index.extract import strip_comments
from checker.text import collapse_whitespace

_SECTION = re.compile(r"\\section\*?\{")
_ABSTRACT = re.compile(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", re.DOTALL)


def first_section(latex: str, max_chars: int = 6000) -> str:
    """The text of the first \\section, else the abstract, else ''. Capped in length."""
    latex = strip_comments(latex)
    starts = [m.start() for m in _SECTION.finditer(latex)]
    if starts:
        end = starts[1] if len(starts) > 1 else latex.find(r"\end{document}")
        text = latex[starts[0] : end if end > 0 else None]
    else:
        m = _ABSTRACT.search(latex)
        text = m.group(1) if m else ""
    return collapse_whitespace(text)[:max_chars]
