"""Plain text, Markdown, CSV, and source files.

Markdown gets heading tracking so chunks know which section they came from.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from . import Block, ExtractResult, register

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_PARA_SPLIT = re.compile(r"\n\s*\n+")

CODE_EXTS = [
    "py", "js", "ts", "tsx", "jsx", "java", "go", "rs", "rb", "php", "c", "h",
    "cpp", "hpp", "cs", "sh", "sql", "yaml", "yml", "toml", "ini", "json",
]


def _read(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_markdown(path: Path) -> ExtractResult:
    content = _read(path)
    title = ""
    section: str | None = None
    blocks: list[Block] = []
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        nonlocal buffer
        joined = "\n".join(buffer).strip()
        if joined:
            for para in _PARA_SPLIT.split(joined):
                para = para.strip()
                if para:
                    blocks.append(Block(text=para, section=section))
        buffer = []

    for line in content.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buffer.append(line)
            continue
        if not in_fence:
            match = _HEADING.match(line)
            if match:
                flush()
                section = match.group(2)
                if not title and len(match.group(1)) == 1:
                    title = section
                blocks.append(Block(text=line.strip(), section=section))
                continue
        buffer.append(line)
    flush()

    return ExtractResult(title=title or path.stem, blocks=blocks)


def extract_text(path: Path) -> ExtractResult:
    content = _read(path)
    blocks = [
        Block(text=para.strip())
        for para in _PARA_SPLIT.split(content)
        if para.strip()
    ]
    if not blocks and content.strip():
        blocks = [Block(text=content.strip())]
    return ExtractResult(title=path.stem, blocks=blocks)


def extract_csv(path: Path) -> ExtractResult:
    content = _read(path)
    try:
        dialect = csv.Sniffer().sniff(content[:4096])
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(content), dialect)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return ExtractResult(title=path.stem, blocks=[])

    header, *body = rows
    blocks: list[Block] = [Block(text="Columns: " + ", ".join(header))]

    # Group rows into readable batches; a record-per-line rendering keeps the
    # column names next to the values so a retrieved chunk is self-describing.
    batch: list[str] = []
    for index, row in enumerate(body, start=1):
        pairs = [
            f"{header[i] if i < len(header) else f'col{i}'}: {value}"
            for i, value in enumerate(row)
            if value.strip()
        ]
        batch.append(f"Row {index} — " + "; ".join(pairs))
        if len(batch) >= 25:
            blocks.append(Block(text="\n".join(batch)))
            batch = []
    if batch:
        blocks.append(Block(text="\n".join(batch)))

    return ExtractResult(title=path.stem, blocks=blocks)


def extract_code(path: Path) -> ExtractResult:
    content = _read(path)
    return ExtractResult(
        title=path.name,
        blocks=[Block(text=content)] if content.strip() else [],
    )


register(["md", "markdown", "mdx"], extract_markdown)
register(["txt", "text", "log", "rst"], extract_text)
register(["csv", "tsv"], extract_csv)
register(CODE_EXTS, extract_code)
