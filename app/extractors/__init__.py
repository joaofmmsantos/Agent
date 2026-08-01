"""Format-specific text extraction.

Every extractor turns a file into an ordered list of `Block`s. A block is a
paragraph, slide, table, or page fragment plus whatever provenance we can
recover (page number, heading, slide title). The chunker downstream merges
blocks into retrieval units and inherits that provenance, which is what lets the
UI say "page 12" or "Slide 4: Roadmap" next to a search hit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Block:
    text: str
    section: str | None = None
    page: int | None = None


@dataclass
class ExtractResult:
    title: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


class UnsupportedFormat(Exception):
    pass


class ExtractionError(Exception):
    pass


Extractor = Callable[[Path], ExtractResult]

# Populated at import time by the modules below.
_REGISTRY: dict[str, Extractor] = {}


def register(extensions: list[str], fn: Extractor) -> None:
    for ext in extensions:
        _REGISTRY[ext.lower().lstrip(".")] = fn


def supported_extensions() -> list[str]:
    return sorted(_REGISTRY)


def extract(path: Path, display_name: str | None = None) -> ExtractResult:
    """Extract `path`. `display_name` is the name the user uploaded it under.

    Files are stored on disk under an opaque id, so an extractor that falls back
    to the filename for a title would otherwise surface that id in the UI.
    """
    ext = path.suffix.lower().lstrip(".")
    fn = _REGISTRY.get(ext)
    if fn is None:
        raise UnsupportedFormat(
            f"'.{ext}' is not a supported file type "
            f"(supported: {', '.join('.' + e for e in supported_extensions())})"
        )
    result = fn(path)

    if display_name and result.title in {path.stem, path.name, ""}:
        result.title = Path(display_name).stem or display_name

    result.blocks = [
        Block(text=b.text.strip(), section=b.section, page=b.page)
        for b in result.blocks
        if b.text and b.text.strip()
    ]
    return result


# Importing the modules registers them. Kept at the bottom to avoid a cycle.
from . import docx as _docx  # noqa: E402,F401
from . import html as _html  # noqa: E402,F401
from . import pdf as _pdf  # noqa: E402,F401
from . import pptx as _pptx  # noqa: E402,F401
from . import text as _text  # noqa: E402,F401
