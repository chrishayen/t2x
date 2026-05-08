#!/usr/bin/env python3
"""T2X — Ingest a book, analyze characters, store results."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

from config import Settings
from src.pipeline.characters import LLMClient
from src.pipeline.analyze_characters import analyze_book_characters
from src.vector_store.ingest import ingest_book
from src.vector_store.manager import VectorStoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py <path-to-book.txt> [workers]")
        print()
        print("Ingests the book into Chroma (if not already present), then")
        print("analyzes all characters using multi-agent LangGraph.")
        raise SystemExit(1)

    book_path = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None

    if not book_path.exists():
        print(f"File not found: {book_path}")
        raise SystemExit(1)

    settings = Settings()
    store = VectorStoreManager()
    llm = LLMClient(settings)

    # -----------------------------------------------------------------------
    # 1. Ingest the book (skip if already present)
    # -----------------------------------------------------------------------
    book_info = ingest_book(book_path, chunk_size=settings.chunk_size)
    if book_info is None:
        # Already ingested — look it up
        text = book_path.read_text(encoding="utf-8")
        content_hash = VectorStoreManager.hash_text(text)
        book_info = store.get_book_info(content_hash)
        if book_info is None:
            print("Book not found in store and ingestion failed.")
            raise SystemExit(1)

    # -----------------------------------------------------------------------
    # 1b. Ensure chunks exist
    # -----------------------------------------------------------------------
    chunk_count = store.get_chunk_count(book_info.content_hash)
    if chunk_count == 0:
        print(f"Book not chunked. Chunking now (chunk_size={settings.chunk_size})...")
        full_text = store.get_book_text(book_info.content_hash)
        if full_text is None:
            print("Cannot retrieve full book text for chunking.")
            raise SystemExit(1)
        chunk_count = store.ingest_chunks(
            full_text, book_info.content_hash, chunk_size=settings.chunk_size
        )
        print(f"Stored {chunk_count} chunks.")

    print(f"\nWorking with: {book_info.title} (hash: {book_info.content_hash[:12]}, {chunk_count} chunks)")

    # -----------------------------------------------------------------------
    # 2. Analyze characters
    # -----------------------------------------------------------------------
    max_workers = workers or 3

    t0 = time.time()
    characters = analyze_book_characters(
        store, llm, book_info.content_hash, book_info.title, max_workers
    )
    elapsed = time.time() - t0

    # -----------------------------------------------------------------------
    # 3. Print results
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Character analysis complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")
    for c in characters:
        print(f"  {c.name} ({c.role})")
        if c.aliases:
            print(f"    aliases: {c.aliases}")

    # Save to JSON
    out_path = "characters_result.json"
    with open(out_path, "w") as f:
        json.dump([c.model_dump() for c in characters], f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
