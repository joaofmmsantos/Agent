"""PDF extraction via pypdf, one block per paragraph with the page number kept."""

from __future__ import annotations

import re
from pathlib import Path

from . import Block, ExtractionError, ExtractResult, register

_PARA_SPLIT = re.compile(r"\n\s*\n+")
# A hyphen at end of line followed by a lowercase word: PDF line-wrap artifact.
_DEHYPHENATE = re.compile(r"(\w)-\n(\w)")


def _clean_page(raw: str) -> str:
    text = _DEHYPHENATE.sub(r"\1\2", raw)
    # Collapse single newlines inside a paragraph but keep blank-line breaks.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def extract_pdf(path: Path) -> ExtractResult:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ExtractionError(
            "PDF support needs 'pypdf' (pip install pypdf)"
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError(f"could not open PDF: {exc}") from exc

    title = ""
    try:
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title).strip()
    except Exception:
        title = ""

    blocks: list[Block] = []
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = _clean_page(raw)
        if not cleaned:
            continue
        for para in _PARA_SPLIT.split(cleaned):
            para = para.strip()
            if para:
                blocks.append(Block(text=para, page=page_no))

    if not blocks:
        raise ExtractionError(
            "no extractable text — this looks like a scanned PDF; "
            "run OCR on it first"
        )

    return ExtractResult(title=title or path.stem, blocks=blocks)


register(["pdf"], extract_pdf)
