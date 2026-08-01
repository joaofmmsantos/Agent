"""Ingestion runs on a worker pool, so several documents write at once.

This reproduced a real failure: with a plain deferred `BEGIN`, a worker whose
transaction started as a reader fails outright with "database is locked" when it
upgrades to a writer after another connection committed — the busy timeout does
not apply to that case. It showed up as documents landing in `failed` status
under nothing more exotic than a multi-file drag-and-drop.
"""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DOC_COUNT = 24


def _body(index: int) -> bytes:
    return (
        f"# Operations Guide {index}\n\n"
        + "\n\n".join(
            f"## Section {n}\n\nThe billing subsystem governs the retry budget "
            f"under load profile {index}-{n}. Operators should review the "
            f"dashboard before changing the quota."
            for n in range(60)
        )
    ).encode()


@pytest.fixture()
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    for module in [m for m in list(sys.modules) if m == "app" or m.startswith("app.")]:
        del sys.modules[module]

    from app import db, index
    from app.config import settings

    settings.data_dir = tmp_path / "data"
    settings.ensure_dirs()
    db.init_db()
    yield db, index
    index.shutdown()


def test_parallel_ingestion_has_no_write_conflicts(library):
    db, index = library

    for i in range(DOC_COUNT):
        index.add_document(f"guide-{i}.md", _body(i))

    deadline = time.time() + 120
    while time.time() < deadline:
        pending = db.query_one(
            "SELECT COUNT(*) AS n FROM documents WHERE status = 'processing'"
        )["n"]
        if not pending:
            break
        time.sleep(0.1)

    failures = db.query(
        "SELECT filename, error FROM documents WHERE status = 'failed'"
    )
    assert not failures, [(r["filename"], r["error"]) for r in failures]

    ready = db.query_one("SELECT COUNT(*) AS n FROM documents WHERE status='ready'")["n"]
    assert ready == DOC_COUNT

    # Every chunk of every document must have made it into both indexes.
    orphans = db.query_one(
        "SELECT COUNT(*) AS n FROM chunks c "
        "LEFT JOIN vectors v ON v.chunk_id = c.id WHERE v.chunk_id IS NULL"
    )["n"]
    assert orphans == 0
    assert (
        db.query_one("SELECT COUNT(*) AS n FROM chunks_fts")["n"]
        == db.query_one("SELECT COUNT(*) AS n FROM chunks")["n"]
    )
