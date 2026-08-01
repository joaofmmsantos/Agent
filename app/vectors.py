"""Dense vector storage and brute-force cosine search.

Vectors are float32 blobs in SQLite and are scanned in memory. A linear scan
over a few hundred thousand normalized vectors is milliseconds with numpy, which
comfortably covers the scale this MVP targets — and it means no external vector
service to run, back up, or keep in sync with the document table.
"""

from __future__ import annotations

import struct
import threading

from . import db

try:  # numpy makes the scan ~100x faster but is not required
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None


def pack(vector: list[float]) -> bytes:
    if _np is not None:
        return _np.asarray(vector, dtype="<f4").tobytes()
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(blob: bytes) -> list[float]:
    count = len(blob) // 4
    if _np is not None:
        return _np.frombuffer(blob, dtype="<f4").tolist()
    return list(struct.unpack(f"<{count}f", blob))


class VectorIndex:
    """In-memory mirror of the `vectors` table, rebuilt when it goes stale."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: list[int] = []
        self._matrix = None  # numpy array, or list[list[float]] without numpy
        self._version = -1
        self._generation = 0

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._version = -1

    def _load(self) -> None:
        rows = db.query("SELECT chunk_id, data FROM vectors ORDER BY chunk_id")
        self._ids = [row["chunk_id"] for row in rows]
        if not rows:
            self._matrix = _np.zeros((0, 0), dtype="float32") if _np is not None else []
        elif _np is not None:
            self._matrix = _np.vstack(
                [_np.frombuffer(row["data"], dtype="<f4") for row in rows]
            ).astype("float32")
        else:
            self._matrix = [unpack(row["data"]) for row in rows]
        self._version = self._generation

    def search(self, query: list[float], top_k: int) -> list[tuple[int, float]]:
        with self._lock:
            if self._version != self._generation:
                self._load()
            ids, matrix = self._ids, self._matrix

        if not ids or top_k <= 0:
            return []

        if _np is not None:
            vector = _np.asarray(query, dtype="float32")
            if matrix.shape[1] != vector.shape[0]:
                # Stored vectors came from a different provider; refuse rather
                # than return nonsense. The caller falls back to keyword search.
                return []
            scores = matrix @ vector
            count = min(top_k, scores.shape[0])
            top = _np.argpartition(-scores, count - 1)[:count]
            top = top[_np.argsort(-scores[top])]
            return [(ids[i], float(scores[i])) for i in top]

        dim = len(query)
        scored: list[tuple[int, float]] = []
        for chunk_id, row in zip(ids, matrix):
            if len(row) != dim:
                return []
            scored.append((chunk_id, sum(a * b for a, b in zip(row, query))))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


index = VectorIndex()


def upsert(chunk_id: int, document_id: str, vector: list[float]) -> None:
    db.execute(
        "INSERT INTO vectors(chunk_id, document_id, dim, data) VALUES(?, ?, ?, ?) "
        "ON CONFLICT(chunk_id) DO UPDATE SET "
        "document_id=excluded.document_id, dim=excluded.dim, data=excluded.data",
        (chunk_id, document_id, len(vector), pack(vector)),
    )


def upsert_many(rows: list[tuple[int, str, list[float]]]) -> None:
    conn = db.get_conn()
    conn.executemany(
        "INSERT INTO vectors(chunk_id, document_id, dim, data) VALUES(?, ?, ?, ?) "
        "ON CONFLICT(chunk_id) DO UPDATE SET "
        "document_id=excluded.document_id, dim=excluded.dim, data=excluded.data",
        [(cid, doc, len(vec), pack(vec)) for cid, doc, vec in rows],
    )
    conn.commit()
    index.invalidate()
