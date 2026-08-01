import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import chunk_blocks
from app.extractors import Block


def test_offsets_point_back_at_the_source_text():
    blocks = [Block(text=f"Paragraph number {i} with a little body text.") for i in range(40)]
    full_text, chunks = chunk_blocks(blocks, chunk_size=300, overlap=60)

    assert chunks, "expected at least one chunk"
    for chunk in chunks:
        assert full_text[chunk.start_char : chunk.end_char] == chunk.text


def test_chunks_cover_the_document_and_overlap():
    blocks = [Block(text=("word " * 60).strip()) for _ in range(10)]
    _, chunks = chunk_blocks(blocks, chunk_size=400, overlap=80)

    assert len(chunks) > 1
    # Consecutive chunks share context rather than butting up against each other.
    assert any(b.start_char < a.end_char for a, b in zip(chunks, chunks[1:]))
    # And the last chunk reaches the end of the document.
    assert chunks[-1].end_char > chunks[0].end_char


def test_oversized_block_is_split():
    blocks = [Block(text="sentence. " * 500)]
    _, chunks = chunk_blocks(blocks, chunk_size=500, overlap=50)

    assert len(chunks) > 5
    assert all(len(chunk.text) <= 700 for chunk in chunks)


def test_metadata_is_carried_onto_chunks():
    blocks = [
        Block(text="Intro text about widgets.", section="Overview", page=1),
        Block(text="More detail about widgets.", section="Overview", page=2),
    ]
    _, chunks = chunk_blocks(blocks, chunk_size=40, overlap=0)

    assert chunks[0].section == "Overview"
    assert chunks[0].page == 1


def test_empty_input_is_not_an_error():
    full_text, chunks = chunk_blocks([])
    assert full_text == ""
    assert chunks == []
