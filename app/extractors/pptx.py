"""PowerPoint (.pptx) extraction: one block per slide, plus speaker notes."""

from __future__ import annotations

from pathlib import Path

from . import Block, ExtractionError, ExtractResult, register


def _shape_text(shape) -> str:
    parts: list[str] = []
    if getattr(shape, "has_text_frame", False):
        for para in shape.text_frame.paragraphs:
            line = "".join(run.text for run in para.runs).strip()
            if line:
                indent = "  " * max(0, getattr(para, "level", 0) or 0)
                parts.append(f"{indent}{line}")
    if getattr(shape, "has_table", False):
        for row in shape.table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                parts.append("| " + " | ".join(cells) + " |")
    return "\n".join(parts)


def _slide_title(slide) -> str | None:
    try:
        if slide.shapes.title is not None:
            title = slide.shapes.title.text.strip()
            return title or None
    except Exception:
        pass
    return None


def extract_pptx(path: Path) -> ExtractResult:
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ExtractionError(
            "PPTX support needs 'python-pptx' (pip install python-pptx)"
        ) from exc

    try:
        presentation = Presentation(str(path))
    except Exception as exc:
        raise ExtractionError(f"could not open PPTX: {exc}") from exc

    title = ""
    try:
        if presentation.core_properties.title:
            title = str(presentation.core_properties.title).strip()
    except Exception:
        title = ""

    blocks: list[Block] = []
    for index, slide in enumerate(presentation.slides, start=1):
        slide_title = _slide_title(slide)
        section = f"Slide {index}" + (f": {slide_title}" if slide_title else "")
        if index == 1 and slide_title and not title:
            title = slide_title

        body: list[str] = []
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            text = _shape_text(shape)
            if text:
                body.append(text)

        header = f"## {section}"
        content = "\n".join(body).strip()
        blocks.append(
            Block(
                text=f"{header}\n{content}" if content else header,
                section=section,
                page=index,
            )
        )

        # Speaker notes often carry the actual argument; index them separately.
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    blocks.append(
                        Block(
                            text=f"Speaker notes ({section}):\n{notes}",
                            section=section,
                            page=index,
                        )
                    )
        except Exception:
            pass

    if not blocks:
        raise ExtractionError("presentation contains no extractable text")

    return ExtractResult(title=title or path.stem, blocks=blocks)


register(["pptx"], extract_pptx)
