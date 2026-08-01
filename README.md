# RAG Library

Drop documents in, search them, read them. A self-contained RAG database with a
web front end: PDFs, Word documents, PowerPoint decks, Markdown, HTML, CSV and
plain text are extracted, chunked, embedded, and indexed, then served through a
hybrid keyword + semantic search UI where every hit opens the full document at
the exact passage it came from.

No external services. One SQLite file plus a directory of originals is the
entire database — back it up by copying a folder.

```bash
./run.sh          # creates .venv, installs deps, serves http://127.0.0.1:8000
```

Then drag files onto the page.

---

## What it does

**Ingest.** Upload through the browser or `scripts/ingest.py`. Files are stored
verbatim, text is extracted with per-format handling (page numbers from PDFs,
headings from Word, slide titles and speaker notes from PowerPoint, section
structure from Markdown and HTML, header-labelled records from CSV), then split
into overlapping chunks that keep that provenance.

**Search.** Every query runs twice — BM25 over an FTS5 index and cosine
similarity over dense vectors — and the two ranked lists are combined with
reciprocal-rank fusion. Keyword search alone misses paraphrase; vector search
alone misses identifiers, error codes, and product names. Each result says which
signal found it.

**Read.** Chunks store real character offsets into the document's extracted
text, so clicking a result opens the reader scrolled to that passage with the
chunk shaded and the query terms marked. PDFs and HTML can also be viewed as the
original file in-browser; anything else downloads.

**Ask** (optional). With `ANTHROPIC_API_KEY` set, the Ask toggle sends the top
passages to Claude, which answers with `[n]` citations that jump to the source.
Retrieval works fine without it.

## Requirements

Python 3.11+. That's it — the default embedding provider has no external
dependency and needs no API key.

## Install and run

```bash
git clone <this repo> && cd Agent
cp .env.example .env        # optional; every value has a working default
./run.sh
```

Or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
```

Configuration is read from the environment **at startup** — `run.sh` sources
`.env` for you; if you launch uvicorn yourself, export the variables first.

### Bulk import from the command line

```bash
python scripts/ingest.py ~/Documents/handbook --recursive --tag hr
python scripts/ingest.py --stats
python scripts/ingest.py --reindex
```

Writes to the same library the web app reads.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `RAG_DATA_DIR` | `./data` | SQLite database + stored originals |
| `RAG_EMBEDDING_PROVIDER` | `local` | `local`, `sentence-transformers`, `openai`, `voyage` |
| `RAG_EMBEDDING_MODEL` | provider default | e.g. `text-embedding-3-small` |
| `RAG_EMBEDDING_DIM` | `768` | `local` provider only |
| `RAG_CHUNK_SIZE` | `1400` | characters |
| `RAG_CHUNK_OVERLAP` | `200` | characters |
| `RAG_TOP_K` | `10` | default results per search |
| `RAG_MIN_VECTOR_SCORE` | provider's own | cosine floor below which a vector hit counts as noise |
| `RAG_MAX_UPLOAD_MB` | `64` | per file |
| `ANTHROPIC_API_KEY` | unset | enables the Ask toggle |
| `RAG_ANSWER_MODEL` | `claude-opus-5` | model used for answers |
| `RAG_ANSWER_EFFORT` | `medium` | `low` … `max` |

### Embedding providers

The default `local` provider is a signed hashing vectorizer (word unigrams,
bigrams, and character 4-grams with sublinear TF). It is **not** a neural
embedder: it captures lexical and sub-word overlap, not paraphrase. It exists so
the app runs offline with zero setup, and it earns its place in the hybrid —
fuzzy lexical recall alongside BM25's exact matching.

For real semantic recall, switch providers:

```bash
pip install sentence-transformers        # local, no API key
export RAG_EMBEDDING_PROVIDER=sentence-transformers

# or
pip install voyageai && export VOYAGE_API_KEY=...
export RAG_EMBEDDING_PROVIDER=voyage
```

**Changing provider invalidates stored vectors.** The app detects the mismatch,
warns in the sidebar, and keeps serving keyword results; click **Rebuild index**
(or run `scripts/ingest.py --reindex`) to re-embed everything.

## API

Everything the UI does is a plain HTTP call. Interactive docs at `/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/status` | counts, embedding state, whether answering is on |
| `GET` | `/api/documents` | list, with `?q=` and `?status=` filters |
| `POST` | `/api/documents` | multipart upload, one or many files |
| `GET` | `/api/documents/{id}` | metadata + chunk map |
| `GET` | `/api/documents/{id}/text` | full extracted text |
| `GET` | `/api/documents/{id}/raw` | the original file (`?download=true` to attach) |
| `POST` | `/api/documents/{id}/reindex` | re-extract and re-embed one document |
| `DELETE` | `/api/documents/{id}` | remove document, chunks, vectors, and file |
| `POST` | `/api/search` | `{query, top_k, document_ids, group_by_document}` |
| `POST` | `/api/ask` | same, plus a cited Claude answer |
| `POST` | `/api/reindex` | rebuild the whole index |

```bash
curl -s localhost:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "how do I roll back a release", "top_k": 5}'
```

## How it fits together

```
upload ─→ extractors/ ─→ chunking.py ─→ embeddings/ ─→ SQLite
          per-format      overlapping     pluggable     documents
          blocks with     chunks with     provider      chunks + FTS5
          page/section    real offsets                  vectors (float32)
                                                            │
        search.py: BM25 ⊕ vector, fused by reciprocal rank ─┘
                                    │
                    main.py (REST) ─┴─ web/ (no build step)
```

| Path | What lives there |
| --- | --- |
| `app/extractors/` | one module per format, each returning blocks + provenance |
| `app/chunking.py` | blocks → overlapping chunks with character offsets |
| `app/embeddings/` | provider registry; `local.py` is the default |
| `app/vectors.py` | float32 blobs in SQLite, in-memory cosine scan |
| `app/search.py` | FTS5 query building, RRF fusion, snippet highlighting |
| `app/index.py` | ingestion pipeline and document lifecycle |
| `app/answer.py` | optional Claude synthesis with citations |
| `web/` | the client — plain HTML, CSS, and JS |

### Scale

Measured on this repo's test hardware, single process, `local` provider:

| Corpus | Query | Latency |
| --- | --- | --- |
| 1,232 chunks (152 mixed files) | anything | **~3 ms** |
| 100,000 chunks | specific terms | **~10 ms** |
| 100,000 chunks | includes a term that appears in most chunks | **~130–190 ms** |
| 100,000 chunks | 300-word pasted paragraph | **~60 ms** |

Ingestion runs at roughly 25 files/second for ordinary documents.

The dense scan is not the bottleneck — 100k × 768 float32 is ~7 ms with numpy.
The cost is BM25: FTS5 ranks *every* row a query matches, so a query containing
a very common word gets expensive as the corpus grows. Queries are capped at 32
terms so a pasted wall of text cannot multiply that.

Two practical limits at 100k chunks: the vector matrix is held in memory
(~307 MB at 768 dims) and the first query after startup pays ~4 s to load it.
Past a few hundred thousand chunks, replace `app/vectors.py` with an ANN index
and add a document-frequency cutoff in `app/search.py` — those two modules are
the only ones that need to change.

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

The suite builds real `.pdf`, `.docx`, and `.pptx` files and runs them through
the full pipeline — upload, extract, chunk, embed, search, read, delete — rather
than mocking it.

### Why nonsense queries return nothing

Vector search always has a nearest neighbour, so on its own it answers a typo
with the least-unrelated passage in the library. Each provider declares a
`min_similarity` floor below which a vector hit is discarded as noise (0.15 for
the local embedder, measured against a mixed corpus; 0.0 — keep everything — for
providers whose spacing we have not measured). Keyword hits are never floored,
so an exact term match always surfaces. Override with `RAG_MIN_VECTOR_SCORE`.

## Notes and limits

- **Scanned PDFs** have no text layer. Extraction fails with a message telling
  you to OCR the file first; nothing silently indexes as empty.
- **Uploads are deduplicated by SHA-256**, so re-uploading the same bytes is
  rejected rather than double-indexed.
- **There is no authentication.** Bind to localhost, or put it behind a reverse
  proxy that handles auth before exposing it to a network.
- Ingestion runs on a small background pool; the library list shows a spinner
  while a document is processing and the error inline if it fails.
