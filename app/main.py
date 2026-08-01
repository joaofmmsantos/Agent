"""FastAPI application: REST API plus the static web client."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import answer as answer_mod
from . import db, index, search
from .config import settings
from .extractors import supported_extensions

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

INLINE_TYPES = {
    "pdf": "application/pdf",
    "html": "text/html; charset=utf-8",
    "htm": "text/html; charset=utf-8",
    "md": "text/plain; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "csv": "text/plain; charset=utf-8",
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    settings.ensure_dirs()
    yield
    index.shutdown()


app = FastAPI(
    title="RAG Library",
    description="Drop files in, search them, read them.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=0, ge=0, le=100)
    document_ids: list[str] = Field(default_factory=list)
    group_by_document: bool = False


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=30)
    document_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return {
        "stats": db.stats(),
        "embedding": index.embedding_state(),
        "answering": {
            "available": answer_mod.is_available(),
            "model": settings.answer_model if answer_mod.is_available() else None,
        },
        "supported_extensions": supported_extensions(),
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
    }


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


@app.get("/api/documents")
def list_documents(
    q: str = Query(default="", max_length=200),
    status: str = Query(default="", max_length=32),
) -> dict[str, Any]:
    sql = "SELECT * FROM documents"
    clauses: list[str] = []
    params: list[Any] = []
    if q.strip():
        clauses.append("(lower(title) LIKE ? OR lower(filename) LIKE ?)")
        needle = f"%{q.strip().lower()}%"
        params.extend([needle, needle])
    if status.strip():
        clauses.append("status = ?")
        params.append(status.strip())
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY created_at DESC"

    rows = db.query(sql, params)
    return {"documents": [index.document_row_to_dict(row) for row in rows]}


@app.post("/api/documents", status_code=201)
async def upload_documents(
    files: list[UploadFile] = File(...),
    tags: str = Query(default=""),
) -> JSONResponse:
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    added: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        try:
            data = await upload.read()
            # Writing the file and the row is blocking IO — keep it off the loop.
            added.append(
                await run_in_threadpool(
                    index.add_document, upload.filename or "upload", data, tag_list
                )
            )
        except index.IngestError as exc:
            errors.append({"filename": upload.filename or "upload", "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - report, keep processing the rest
            errors.append(
                {"filename": upload.filename or "upload", "error": f"{exc}"}
            )
        finally:
            await upload.close()

    status_code = 201 if added else 400
    return JSONResponse(
        {"added": added, "errors": errors, "queued": len(added)},
        status_code=status_code,
    )


def _require_document(doc_id: str):
    row = db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="document not found")
    return row


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, Any]:
    row = _require_document(doc_id)
    payload = index.document_row_to_dict(row)
    chunks = db.query(
        "SELECT id, ordinal, section, page, start_char, end_char, length(text) AS n"
        " FROM chunks WHERE document_id = ? ORDER BY ordinal",
        (doc_id,),
    )
    payload["chunks"] = [dict(chunk) for chunk in chunks]
    payload["has_original"] = index.stored_path(row).exists()
    payload["inline_viewable"] = row["ext"] in INLINE_TYPES
    return payload


@app.get("/api/documents/{doc_id}/text")
def get_document_text(doc_id: str) -> dict[str, Any]:
    _require_document(doc_id)
    row = db.query_one(
        "SELECT content FROM document_text WHERE document_id = ?", (doc_id,)
    )
    if row is None:
        raise HTTPException(
            status_code=409,
            detail="no extracted text yet — the document is still processing or failed",
        )
    return {"document_id": doc_id, "text": row["content"]}


@app.get("/api/documents/{doc_id}/raw")
@app.get("/api/documents/{doc_id}/raw/{filename}")
def get_document_raw(
    doc_id: str, filename: str | None = None, download: bool = False
) -> FileResponse:
    """Serve the original upload.

    The optional trailing `filename` is ignored server-side — it exists so the
    browser's built-in PDF viewer shows the document's name in its title bar
    instead of the last path segment.
    """
    row = _require_document(doc_id)
    path = index.stored_path(row)
    if not path.exists():
        raise HTTPException(status_code=404, detail="original file is missing")
    media_type = INLINE_TYPES.get(row["ext"], row["mime"] or "application/octet-stream")
    disposition = "attachment" if download else "inline"
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "Content-Disposition": f'{disposition}; filename="{row["filename"]}"'
        },
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    if not index.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": doc_id}


@app.post("/api/documents/{doc_id}/reindex")
def reindex_document(doc_id: str) -> dict[str, Any]:
    _require_document(doc_id)
    db.execute(
        "UPDATE documents SET status='processing', error=NULL WHERE id=?", (doc_id,)
    )
    index.reindex_document(doc_id)
    return {"reindexing": doc_id}


@app.post("/api/reindex")
def reindex_all() -> dict[str, Any]:
    return {"reindexing": index.reindex_all()}


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


@app.post("/api/search")
def post_search(request: SearchRequest) -> dict[str, Any]:
    return search.search(
        request.query,
        top_k=request.top_k or settings.default_top_k,
        doc_ids=request.document_ids or None,
        group_by_document=request.group_by_document,
    )


@app.post("/api/ask")
def post_ask(request: AskRequest) -> dict[str, Any]:
    retrieved = search.search(
        request.query,
        top_k=request.top_k,
        doc_ids=request.document_ids or None,
    )
    payload: dict[str, Any] = {
        "query": request.query,
        "terms": retrieved["terms"],
        "results": retrieved["results"],
    }
    try:
        payload["answer"] = answer_mod.answer(request.query, retrieved["results"])
    except answer_mod.AnswerUnavailable as exc:
        payload["answer"] = None
        payload["answer_error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - retrieval still succeeded
        payload["answer"] = None
        payload["answer_error"] = f"answer synthesis failed: {exc}"
    return payload


@app.post("/api/chunks")
def post_chunks(chunk_ids: list[int] = Body(..., embed=True)) -> dict[str, Any]:
    return {"chunks": search.get_chunks(chunk_ids[:100])}


# --------------------------------------------------------------------------
# Web client
# --------------------------------------------------------------------------


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:  # pragma: no cover - only when running the API without the client

    @app.get("/")
    def _no_client() -> RedirectResponse:
        return RedirectResponse("/docs")
