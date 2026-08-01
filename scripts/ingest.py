#!/usr/bin/env python3
"""Bulk-import files into the library from the command line.

    python scripts/ingest.py ~/Documents/handbook --tag hr --recursive
    python scripts/ingest.py --stats
    python scripts/ingest.py --reindex

Writes to the same RAG_DATA_DIR the web app reads, so imported files show up in
the browser immediately. Run it with the server stopped, or expect the running
server to pick the new documents up on its next request.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, index  # noqa: E402
from app.config import settings  # noqa: E402
from app.extractors import supported_extensions  # noqa: E402


def iter_files(targets: list[Path], recursive: bool) -> list[Path]:
    allowed = set(supported_extensions())
    found: list[Path] = []
    for target in targets:
        if target.is_file():
            found.append(target)
        elif target.is_dir():
            pattern = "**/*" if recursive else "*"
            found.extend(
                p
                for p in sorted(target.glob(pattern))
                if p.is_file() and p.suffix.lower().lstrip(".") in allowed
            )
        else:
            print(f"  skip   {target} (not found)", file=sys.stderr)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="files or directories to import")
    parser.add_argument("-r", "--recursive", action="store_true", help="descend into subdirectories")
    parser.add_argument("--tag", action="append", default=[], help="tag to attach (repeatable)")
    parser.add_argument("--reindex", action="store_true", help="re-extract and re-embed everything already stored")
    parser.add_argument("--stats", action="store_true", help="print library statistics and exit")
    args = parser.parse_args()

    db.init_db()
    print(f"library: {settings.data_dir}")

    if args.stats:
        stats = db.stats()
        state = index.embedding_state()
        print(
            f"  {stats['documents']} documents, {stats['chunks']} chunks, "
            f"{stats['failed']} failed, {stats['bytes'] / 1e6:.1f} MB stored"
        )
        print(f"  embeddings: {state['signature']} ({state['dim']}d)"
              + ("  [STALE — run --reindex]" if state["stale"] else ""))
        return 0

    if args.reindex:
        rows = db.query("SELECT id, filename FROM documents ORDER BY created_at")
        for row in rows:
            try:
                index.process_document(row["id"])
                print(f"  ok     {row['filename']}")
            except Exception as exc:  # noqa: BLE001
                print(f"  FAILED {row['filename']}: {exc}", file=sys.stderr)
        print(f"reindexed {len(rows)} document(s)")
        return 0

    if not args.paths:
        parser.error("give at least one file or directory (or use --stats / --reindex)")

    files = iter_files(args.paths, args.recursive)
    if not files:
        print("nothing to import")
        return 1

    added = skipped = failed = 0
    for path in files:
        try:
            doc = index.add_document(path.name, path.read_bytes(), args.tag, queue=False)
        except index.IngestError as exc:
            print(f"  skip   {path.name}: {exc}")
            skipped += 1
            continue

        try:
            result = index.process_document(doc["id"])
            print(f"  ok     {path.name} → {result['n_chunks']} chunks")
            added += 1
        except Exception as exc:  # noqa: BLE001
            db.execute(
                "UPDATE documents SET status='failed', error=? WHERE id=?",
                (str(exc), doc["id"]),
            )
            print(f"  FAILED {path.name}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n{added} imported, {skipped} skipped, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
