"""Hybrid retrieval: BM25 keyword search fused with dense vector search.

Neither signal is reliable alone — BM25 misses paraphrase, embeddings miss exact
identifiers, product names, and error codes. Reciprocal-rank fusion combines the
two ranked lists without needing their scores to be on a comparable scale, which
is what makes the same code work across every embedding provider.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

from . import db, vectors
from .config import settings
from .embeddings import get_embedder

_TOKEN = re.compile(r'"[^"]+"|[^\s"]+')
_WORD = re.compile(r"[0-9a-zA-Z_]+")

RRF_K = 60
KEYWORD_WEIGHT = 1.0
VECTOR_WEIGHT = 1.0

# FTS5 ranks every row a query matches, so the cost of an OR query grows with
# the number of terms. Someone pasting a paragraph into the search box should
# not be able to make one request scan the whole index many times over.
MAX_QUERY_TERMS = 32

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "why", "with",
}


@dataclass
class Hit:
    chunk_id: int
    document_id: str
    score: float
    keyword_rank: int | None = None
    vector_rank: int | None = None
    sources: list[str] = field(default_factory=list)


def build_fts_query(raw: str) -> str:
    """Translate a user query into safe FTS5 MATCH syntax.

    Quoted phrases are preserved; everything else becomes an OR of quoted terms
    so a stray `-`, `*`, or `(` can never produce a syntax error.
    """
    phrases: list[str] = []
    content: list[str] = []
    common: list[str] = []

    for token in _TOKEN.findall(raw or ""):
        if token.startswith('"') and token.endswith('"') and len(token) > 2:
            phrase = token[1:-1].replace('"', " ").strip()
            if phrase:
                phrases.append(f'"{phrase}"')
            continue
        for word in _WORD.findall(token):
            if not word:
                continue
            # Stopwords in an OR query pull in every document that contains
            # "the" — drop them unless they are all the user gave us.
            (common if word.lower() in STOPWORDS else content).append(f'"{word}"')

    terms = phrases + content or phrases + common
    return " OR ".join(list(dict.fromkeys(terms))[:MAX_QUERY_TERMS])


def query_terms(raw: str) -> list[str]:
    """Content words used for snippet and reader highlighting."""
    words = [w.lower() for w in _WORD.findall(raw or "")]
    kept = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return list(dict.fromkeys(kept or words))


def keyword_search(raw: str, limit: int, doc_ids: list[str] | None = None) -> list[tuple[int, float]]:
    match = build_fts_query(raw)
    if not match:
        return []

    sql = (
        "SELECT c.id AS chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts "
        "JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ?"
    )
    params: list[Any] = [match]
    if doc_ids:
        sql += f" AND c.document_id IN ({','.join('?' * len(doc_ids))})"
        params.extend(doc_ids)
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)

    try:
        rows = db.query(sql, params)
    except Exception:
        # A malformed MATCH should degrade to "no keyword hits", never a 500.
        return []
    # bm25() returns a negative score where lower is better; flip for display.
    return [(row["chunk_id"], -float(row["rank"])) for row in rows]


def vector_search(raw: str, limit: int, doc_ids: list[str] | None = None) -> list[tuple[int, float]]:
    if not raw.strip():
        return []
    embedder = get_embedder()
    query_vector = embedder.embed_query(raw)
    # Over-fetch when filtering so the filter does not empty the result set.
    pool = limit * 5 if doc_ids else limit
    results = vectors.index.search(query_vector, pool)

    floor = settings.min_vector_score
    if floor is None:
        floor = embedder.min_similarity
    if floor > 0:
        results = [(cid, score) for cid, score in results if score >= floor]
    if not results and doc_ids:
        return []
    if not doc_ids:
        return results

    allowed = set(doc_ids)
    ids = [cid for cid, _ in results]
    if not ids:
        return []
    rows = db.query(
        f"SELECT id, document_id FROM chunks WHERE id IN ({','.join('?' * len(ids))})",
        ids,
    )
    owner = {row["id"]: row["document_id"] for row in rows}
    return [(cid, s) for cid, s in results if owner.get(cid) in allowed][:limit]


def _fuse(
    keyword: list[tuple[int, float]],
    vector: list[tuple[int, float]],
) -> list[Hit]:
    hits: dict[int, Hit] = {}

    for rank, (chunk_id, _score) in enumerate(keyword, start=1):
        hit = hits.setdefault(chunk_id, Hit(chunk_id=chunk_id, document_id="", score=0.0))
        hit.keyword_rank = rank
        hit.score += KEYWORD_WEIGHT / (RRF_K + rank)
        hit.sources.append("keyword")

    for rank, (chunk_id, _score) in enumerate(vector, start=1):
        hit = hits.setdefault(chunk_id, Hit(chunk_id=chunk_id, document_id="", score=0.0))
        hit.vector_rank = rank
        hit.score += VECTOR_WEIGHT / (RRF_K + rank)
        hit.sources.append("semantic")

    return sorted(hits.values(), key=lambda h: h.score, reverse=True)


def _highlight(text: str, terms: list[str]) -> str:
    escaped = html.escape(text)
    if not terms:
        return escaped
    pattern = re.compile(
        r"(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")",
        re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", escaped)


_MD_HEADING = re.compile(r"(?m)^#{1,6}[ \t]*")


def _snippet(text: str, terms: list[str], width: int = 320) -> str:
    """Center the excerpt on the densest cluster of query terms."""
    # Heading markers are structure, not content — they only add noise here.
    text = _MD_HEADING.sub("", text)
    if not terms:
        body = text[:width]
        return _highlight(body + ("…" if len(text) > width else ""), terms)

    lowered = text.lower()
    positions = [
        match.start()
        for term in terms
        for match in re.finditer(re.escape(term), lowered)
    ]
    if not positions:
        body = text[:width]
        return _highlight(body + ("…" if len(text) > width else ""), terms)

    positions.sort()
    best_start, best_count = positions[0], 0
    for start in positions:
        count = sum(1 for p in positions if start <= p < start + width)
        if count > best_count:
            best_start, best_count = start, count

    begin = max(0, best_start - width // 3)
    end = min(len(text), begin + width)
    # Avoid cutting words in half at either edge.
    if begin > 0:
        space = text.find(" ", begin, begin + 40)
        begin = space + 1 if space != -1 else begin
    if end < len(text):
        space = text.rfind(" ", end - 40, end)
        end = space if space != -1 else end

    excerpt = text[begin:end].strip()
    prefix = "…" if begin > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + _highlight(excerpt, terms) + suffix


def search(
    raw_query: str,
    top_k: int | None = None,
    doc_ids: list[str] | None = None,
    group_by_document: bool = False,
) -> dict[str, Any]:
    top_k = top_k or settings.default_top_k
    pool = max(settings.candidate_pool, top_k * 3)

    keyword = keyword_search(raw_query, pool, doc_ids)
    vector = vector_search(raw_query, pool, doc_ids)
    fused = _fuse(keyword, vector)[: max(top_k * 3, top_k)]

    if not fused:
        return {"query": raw_query, "terms": query_terms(raw_query), "results": []}

    ids = [hit.chunk_id for hit in fused]
    rows = db.query(
        "SELECT c.id, c.document_id, c.ordinal, c.text, c.section, c.page,"
        " c.start_char, c.end_char, d.title, d.filename, d.ext, d.status"
        f" FROM chunks c JOIN documents d ON d.id = c.document_id"
        f" WHERE c.id IN ({','.join('?' * len(ids))})",
        ids,
    )
    by_id = {row["id"]: row for row in rows}
    terms = query_terms(raw_query)

    results: list[dict[str, Any]] = []
    seen_docs: set[str] = set()
    for hit in fused:
        row = by_id.get(hit.chunk_id)
        if row is None:
            continue
        if group_by_document:
            if row["document_id"] in seen_docs:
                continue
            seen_docs.add(row["document_id"])
        results.append(
            {
                "chunk_id": hit.chunk_id,
                "document_id": row["document_id"],
                "document_title": row["title"],
                "filename": row["filename"],
                "ext": row["ext"],
                "ordinal": row["ordinal"],
                "section": row["section"],
                "page": row["page"],
                "start_char": row["start_char"],
                "end_char": row["end_char"],
                "score": round(hit.score, 6),
                "matched_by": sorted(set(hit.sources)),
                "keyword_rank": hit.keyword_rank,
                "vector_rank": hit.vector_rank,
                "snippet_html": _snippet(row["text"], terms),
                "text": row["text"],
            }
        )
        if len(results) >= top_k:
            break

    return {"query": raw_query, "terms": terms, "results": results}


def get_chunks(chunk_ids: list[int]) -> list[dict[str, Any]]:
    if not chunk_ids:
        return []
    rows = db.query(
        "SELECT c.*, d.title, d.filename FROM chunks c "
        f"JOIN documents d ON d.id = c.document_id WHERE c.id IN ({','.join('?' * len(chunk_ids))})",
        chunk_ids,
    )
    order = {cid: i for i, cid in enumerate(chunk_ids)}
    out = [dict(row) for row in rows]
    out.sort(key=lambda r: order.get(r["id"], 1_000_000))
    return out
