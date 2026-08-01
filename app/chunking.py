"""Turn extracted blocks into overlapping retrieval chunks.

Chunks are contiguous character ranges of the document's full text. Keeping real
offsets (rather than re-joining fragments) is what lets the reader view scroll to
and highlight the exact passage a search hit came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import settings
from .extractors import Block

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")

BLOCK_SEPARATOR = "\n\n"


@dataclass
class Chunk:
    ordinal: int
    text: str
    start_char: int
    end_char: int
    section: str | None = None
    page: int | None = None


@dataclass
class _Span:
    start: int
    end: int
    section: str | None
    page: int | None


def _layout(blocks: list[Block]) -> tuple[str, list[_Span]]:
    """Join blocks into one string and record where each landed."""
    parts: list[str] = []
    spans: list[_Span] = []
    cursor = 0
    for index, block in enumerate(blocks):
        if index:
            cursor += len(BLOCK_SEPARATOR)
            parts.append(BLOCK_SEPARATOR)
        start = cursor
        parts.append(block.text)
        cursor += len(block.text)
        spans.append(_Span(start, cursor, block.section, block.page))
    return "".join(parts), spans


def _split_long(text: str, span: _Span, limit: int) -> list[_Span]:
    """Break an oversized block on sentence, then word, then hard boundaries."""
    out: list[_Span] = []
    body = text[span.start : span.end]
    cursor = span.start
    remaining = body

    while remaining:
        if len(remaining) <= limit:
            out.append(_Span(cursor, cursor + len(remaining), span.section, span.page))
            break

        window = remaining[:limit]
        cut = -1
        for match in _SENTENCE_END.finditer(window):
            cut = match.end()
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit

        out.append(_Span(cursor, cursor + cut, span.section, span.page))
        cursor += cut
        remaining = remaining[cut:]
        # Drop leading whitespace so a chunk never starts mid-gap.
        stripped = len(remaining) - len(remaining.lstrip())
        if stripped:
            cursor += stripped
            remaining = remaining[stripped:]

    return out


def _snap_forward(text: str, floor: int, limit: int) -> int:
    """First position at or after `floor` that starts a word, capped at `limit`.

    Used to place the start of a chunk's overlap window: we want roughly `lap`
    characters of preceding context, but never to begin mid-word.
    """
    if floor >= limit:
        return limit
    for i in range(floor, min(limit, len(text))):
        if text[i].isspace():
            j = i
            while j < limit and text[j].isspace():
                j += 1
            return j
    return floor


def chunk_blocks(
    blocks: list[Block],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> tuple[str, list[Chunk]]:
    """Return the document's full text and its chunks."""
    size = chunk_size or settings.chunk_size
    lap = overlap if overlap is not None else settings.chunk_overlap
    lap = max(0, min(lap, size // 2))

    full_text, spans = _layout(blocks)
    if not full_text.strip():
        return full_text, []

    # Pre-split blocks that are longer than one chunk on their own.
    units: list[_Span] = []
    for span in spans:
        if span.end - span.start > size:
            units.extend(_split_long(full_text, span, size))
        else:
            units.append(span)

    chunks: list[Chunk] = []
    index = 0
    while index < len(units):
        first = units[index]
        start = first.start
        end = first.end
        index += 1
        # Greedily pack following units until the chunk is full.
        while index < len(units) and units[index].end - start <= size:
            end = units[index].end
            index += 1

        context_start = start
        if chunks and lap:
            context_start = _snap_forward(full_text, max(0, start - lap), start)

        text = full_text[context_start:end].strip()
        if not text:
            continue

        # Re-derive exact offsets after stripping so highlights stay aligned.
        leading = len(full_text[context_start:end]) - len(
            full_text[context_start:end].lstrip()
        )
        real_start = context_start + leading
        real_end = real_start + len(text)

        chunks.append(
            Chunk(
                ordinal=len(chunks),
                text=text,
                start_char=real_start,
                end_char=real_end,
                section=first.section,
                page=first.page,
            )
        )

    return full_text, chunks
