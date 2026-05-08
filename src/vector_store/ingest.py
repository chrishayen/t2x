#!/usr/bin/env python3
"""Book ingestion — reads a plain text book and stores it in Chroma."""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from config import Settings
from src.models.chunk import BookInfo
from src.vector_store.manager import VectorStoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")


def ingest_book(
    book_path: str | Path,
    persist_dir: str | Path = ".chroma_db",
    title: str | None = None,
    re_ingest: bool = False,
    chunk_size: int | None = None,
) -> BookInfo | None:
    """Ingest a plain text book into the vector store.

    Args:
        book_path: Path to the plain text file.
        persist_dir: Where to store the Chroma database.
        title: Optional title override (default: filename stem).
        re_ingest: If True, re-ingest even if the book hash matches.

    Returns:
        BookInfo if ingestion succeeded, None if already ingested.
    """
    book_path = Path(book_path)
    if not book_path.exists():
        logger.error("Book file not found: %s", book_path)
        return None

    # Read the book
    logger.info("Reading book: %s", book_path)
    text = book_path.read_text(encoding="utf-8")
    content_hash = VectorStoreManager.hash_text(text)

    logger.info(
        "Book loaded: %d chars, %d words, hash=%s",
        len(text),
        len(text.split()),
        content_hash[:12],
    )

    # Initialize vector store
    store = VectorStoreManager(persist_dir=persist_dir)

    # Check if already ingested
    if not re_ingest and store.is_book_ingested(content_hash):
        existing = store.get_book_info(content_hash)
        if existing:
            logger.info("Book already ingested: %s (ingested at %s)", existing.title, existing.ingested_at)
            print(f"\nBook already ingested: {existing.title}")
            print(f"Ingested at: {existing.ingested_at}")
            print(f"Hash: {content_hash[:12]}")
        return existing

    # Title
    if title is None:
        import re
        raw = book_path.stem.replace("_", " ").replace("-", " ")
        # Insert spaces before capital letters (CamelCase → Camel Case)
        raw = re.sub(r'(?<!^)(?=[A-Z])', ' ', raw)
        title = raw.title()

    # Build book info
    book_info = BookInfo(
        title=title,
        source_path=str(book_path.resolve()),
        content_hash=content_hash,
        total_characters=len(text),
        total_words=len(text.split()),
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )

    # Store in Chroma
    logger.info("Storing book in Chroma...")
    t0 = time.time()
    store.ingest_book(text, book_info)

    # Chunk and store chunks
    if chunk_size is None:
        chunk_size = Settings().chunk_size
    num_chunks = store.ingest_chunks(text, content_hash, chunk_size=chunk_size)

    elapsed = time.time() - t0

    # Summary
    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"Title:        {book_info.title}")
    print(f"Source:       {book_info.source_path}")
    print(f"Hash:         {content_hash[:12]}")
    print(f"Characters:   {book_info.total_characters:,}")
    print(f"Words:        {book_info.total_words:,}")
    print(f"Chunks:       {num_chunks}")
    print(f"Chunk size:   {chunk_size}")
    print(f"Ingested at:  {book_info.ingested_at}")
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Persist dir:  {persist_dir}")
    print("=" * 60)

    return book_info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m src.vector_store.ingest <path-to-book.txt> [options]")
        print()
        print("Options:")
        print("  --title TITLE     Book title override")
        print("  --persist DIR     Chroma DB directory (default: .chroma_db)")
        print("  --re-ingest       Re-ingest even if already present")
        raise SystemExit(1)

    book_path = sys.argv[1]
    title: str | None = None
    persist_dir: str = ".chroma_db"
    re_ingest = False

    i = 2
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--title" and i + 1 < len(sys.argv):
            title = sys.argv[i + 1]
            i += 2
        elif arg == "--persist" and i + 1 < len(sys.argv):
            persist_dir = sys.argv[i + 1]
            i += 2
        elif arg == "--re-ingest":
            re_ingest = True
            i += 1
        else:
            print(f"Unknown option: {arg}")
            i += 1

    ingest_book(book_path, persist_dir=persist_dir, title=title, re_ingest=re_ingest)


if __name__ == "__main__":
    main()
