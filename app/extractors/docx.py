"""Word (.docx) extraction: paragraphs and tables, tracking the current heading."""

from __future__ import annotations

from pathlib import Path

from . import Block, ExtractionError, ExtractResult, register


def _table_to_markdown(table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        rows.append([cell.text.strip().replace("\n", " ") for cell in row.cells])
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_docx(path: Path) -> ExtractResult:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ExtractionError(
            "DOCX support needs 'python-docx' (pip install python-docx)"
        ) from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"could not open DOCX: {exc}") from exc

    title = ""
    try:
        if document.core_properties.title:
            title = str(document.core_properties.title).strip()
    except Exception:
        title = ""

    blocks: list[Block] = []
    section: str | None = None

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "") if para.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            section = text
            level = "#" * (2 if style == "Title" else 3)
            blocks.append(Block(text=f"{level} {text}", section=section))
            if style == "Title" and not title:
                title = text
            continue
        blocks.append(Block(text=text, section=section))

    for table in document.tables:
        markdown = _table_to_markdown(table)
        if markdown:
            blocks.append(Block(text=markdown, section=section))

    if not blocks:
        raise ExtractionError("document contains no extractable text")

    return ExtractResult(title=title or path.stem, blocks=blocks)


register(["docx"], extract_docx)
