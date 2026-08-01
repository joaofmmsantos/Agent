"""Ingestion pipeline: store → extract → chunk → embed → index."""

from __future__ import annotations

import hashlib
import mimetypes
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import db, vectors
from .chunking import chunk_blocks
from .config import settings
from .embeddings import get_embedder
from .extractors import ExtractionError, UnsupportedFormat, extract, supported_extensions

# Small pool: ingestion is CPU-light but IO-heavy, and a bounded pool keeps a
# bulk drag-and-drop from thrashing the box.
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")

EMBEDDING_SIGNATURE_KEY = "embedding_signature"


class IngestError(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(filename: str) -> str:
    name = Path(filename or "upload").name.strip() or "upload"
    return name[:255]


def document_row_to_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "title": row["title"],
        "ext": row["ext"],
        "mime": row["mime"],
        "size_bytes": row["size_bytes"],
        "status": row["status"],
        "error": row["error"],
        "n_chunks": row["n_chunks"],
        "n_chars": row["n_chars"],
        "tags": [t for t in (row["tags"] or "").split(",") if t],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def stored_path(row: Any) -> Path:
    return settings.files_dir / row["stored_name"]


def add_document(
    filename: str,
    data: bytes,
    tags: list[str] | None = None,
    queue: bool = True,
) -> dict:
    """Persist an upload and queue it for indexing. Returns the document row.

    `queue=False` stores the file without scheduling it — the caller is then
    responsible for calling `process_document`, which is what the CLI importer
    does so it can report per-file progress synchronously.
    """
    settings.ensure_dirs()
    filename = _safe_name(filename)
    ext = Path(filename).suffix.lower().lstrip(".")

    if not data:
        raise IngestError("file is empty")
    if len(data) > settings.max_upload_bytes:
        raise IngestError(
            f"file is larger than the {settings.max_upload_mb} MB limit"
        )
    if ext not in supported_extensions():
        raise IngestError(
            f"'.{ext}' is not supported. Supported types: "
            + ", ".join("." + e for e in supported_extensions())
        )

    digest = hashlib.sha256(data).hexdigest()
    existing = db.query_one("SELECT * FROM documents WHERE sha256 = ?", (digest,))
    if existing is not None:
        raise IngestError(
            f"identical file already in the library as '{existing['filename']}'"
        )

    doc_id = uuid.uuid4().hex
    stored_name = f"{doc_id}.{ext}" if ext else doc_id
    (settings.files_dir / stored_name).write_bytes(data)

    now = _now()
    db.execute(
        "INSERT INTO documents(id, filename, title, ext, mime, size_bytes, sha256,"
        " stored_name, status, n_chunks, n_chars, tags, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?,?,?,'processing',0,0,?,?,?)",
        (
            doc_id,
            filename,
            Path(filename).stem,
            ext,
            mimetypes.guess_type(filename)[0] or "application/octet-stream",
            len(data),
            digest,
            stored_name,
            ",".join(sorted({t.strip() for t in (tags or []) if t.strip()})),
            now,
            now,
        ),
    )

    if queue:
        _pool.submit(_process_safely, doc_id)
    row = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    return document_row_to_dict(row)


def _clean_error(message: str, path: Path, filename: str) -> str:
    """Keep library paths out of messages the browser will display.

    Third-party parsers happily embed the absolute path they were handed, which
    would expose the server's directory layout — and the opaque stored name is
    meaningless to the person who uploaded the file anyway.
    """
    return (
        message.replace(str(path), filename)
        .replace(str(path.parent), "")
        .replace(path.name, filename)
    )


def _process_safely(doc_id: str) -> None:
    try:
        process_document(doc_id)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user via status
        db.execute(
            "UPDATE documents SET status='failed', error=?, updated_at=? WHERE id=?",
            (str(exc), _now(), doc_id),
        )


def process_document(doc_id: str) -> dict:
    """Extract, chunk, embed, and index one already-stored document."""
    row = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    if row is None:
        raise IngestError("document not found")

    path = stored_path(row)
    if not path.exists():
        raise IngestError("stored file is missing from disk")

    db.execute(
        "UPDATE documents SET status='processing', error=NULL, updated_at=? WHERE id=?",
        (_now(), doc_id),
    )

    try:
        result = extract(path, display_name=row["filename"])
    except (UnsupportedFormat, ExtractionError) as exc:
        raise IngestError(_clean_error(str(exc), path, row["filename"])) from exc

    full_text, chunks = chunk_blocks(result.blocks)
    if not chunks:
        raise IngestError("no text could be extracted from this file")

    embedder = get_embedder()
    embeddings = embedder.embed_documents([c.text for c in chunks])

    conn = db.get_conn()
    try:
        # IMMEDIATE, not the default deferred BEGIN. A deferred transaction
        # starts as a reader and fails outright with "database is locked" if it
        # has to upgrade to a writer after another connection committed — the
        # busy timeout does not cover that case. Two documents indexing in
        # parallel hit it reliably.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM vectors WHERE document_id = ?", (doc_id,))
        conn.execute(
            "INSERT INTO document_text(document_id, content) VALUES(?, ?) "
            "ON CONFLICT(document_id) DO UPDATE SET content = excluded.content",
            (doc_id, full_text),
        )

        chunk_ids: list[int] = []
        for chunk in chunks:
            cur = conn.execute(
                "INSERT INTO chunks(document_id, ordinal, text, section, page,"
                " start_char, end_char) VALUES(?,?,?,?,?,?,?)",
                (
                    doc_id,
                    chunk.ordinal,
                    chunk.text,
                    chunk.section,
                    chunk.page,
                    chunk.start_char,
                    chunk.end_char,
                ),
            )
            chunk_ids.append(int(cur.lastrowid))

        conn.executemany(
            "INSERT INTO vectors(chunk_id, document_id, dim, data) VALUES(?,?,?,?)",
            [
                (cid, doc_id, len(vec), vectors.pack(vec))
                for cid, vec in zip(chunk_ids, embeddings)
            ],
        )

        title = (result.title or row["title"] or row["filename"]).strip()[:300]
        conn.execute(
            "UPDATE documents SET status='ready', error=NULL, title=?, n_chunks=?,"
            " n_chars=?, updated_at=? WHERE id=?",
            (title, len(chunks), len(full_text), _now(), doc_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    vectors.index.invalidate()
    db.set_meta(EMBEDDING_SIGNATURE_KEY, embedder.signature)

    updated = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    return document_row_to_dict(updated)


def delete_document(doc_id: str) -> bool:
    row = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    if row is None:
        return False

    path = stored_path(row)
    db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    vectors.index.invalidate()
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def reindex_document(doc_id: str) -> None:
    _pool.submit(_process_safely, doc_id)


def reindex_all() -> int:
    rows = db.query("SELECT id FROM documents ORDER BY created_at")
    for row in rows:
        db.execute(
            "UPDATE documents SET status='processing', error=NULL WHERE id=?",
            (row["id"],),
        )
    for row in rows:
        _pool.submit(_process_safely, row["id"])
    return len(rows)


def embedding_state() -> dict[str, Any]:
    """Whether the vectors on disk match the currently configured provider."""
    embedder = get_embedder()
    stored = db.get_meta(EMBEDDING_SIGNATURE_KEY)
    has_vectors = (db.query_one("SELECT COUNT(*) AS n FROM vectors") or {"n": 0})["n"]
    return {
        "provider": settings.embedding_provider,
        "signature": embedder.signature,
        "dim": embedder.dim,
        "stored_signature": stored,
        "stale": bool(has_vectors and stored and stored != embedder.signature),
    }


def shutdown() -> None:
    _pool.shutdown(wait=False, cancel_futures=True)
