"""HTML extraction using the standard library's parser (no extra dependency)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from . import Block, ExtractResult, register

_SKIP = {"script", "style", "noscript", "head", "svg", "canvas"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "li", "tr", "br", "blockquote", "pre",
    "td", "th", "figcaption",
}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.blocks: list[Block] = []
        self._skip_depth = 0
        self._in_title = False
        self._section: str | None = None
        self._heading: str | None = None
        self._buffer: list[str] = []

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buffer)).strip()
        self._buffer = []
        if not text:
            return
        if self._heading:
            self._section = text
            level = min(int(self._heading[1]), 6)
            self.blocks.append(Block(text=f"{'#' * level} {text}", section=text))
            if self._heading == "h1" and not self.title:
                self.title = text
        else:
            self.blocks.append(Block(text=text, section=self._section))

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        elif tag in _HEADINGS:
            self._flush()
            self._heading = tag
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
        elif tag in _HEADINGS:
            self._flush()
            self._heading = None
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title = (self.title + data).strip()
            return
        self._buffer.append(data)

    def close(self):  # type: ignore[override]
        super().close()
        self._flush()


def extract_html(path: Path) -> ExtractResult:
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("latin-1", errors="replace")

    parser = _Extractor()
    parser.feed(content)
    parser.close()
    return ExtractResult(title=parser.title or path.stem, blocks=parser.blocks)


register(["html", "htm", "xhtml"], extract_html)
