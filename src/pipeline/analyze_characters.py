#!/usr/bin/env python3
"""Analyze a book for characters using multi-agent LangGraph and store results in Chroma."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

from config import Settings
from src.models.chunk import BookInfo
from src.pipeline.characters import (
    CharacterInfo,
    LLMClient,
    analyze_book_characters,
)
from src.vector_store.manager import VectorStoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("analyze")


def _store_characters(
    store: VectorStoreManager,
    book_hash: str,
    characters: list[CharacterInfo],
    book_title: str,
) -> None:
    """Store character results in Chroma."""
    collection = store._get_or_create_collection(name="characters")
    for char in characters:
        doc = json.dumps(char.model_dump())
        collection.upsert(
            documents=[doc],
            metadatas=[{
                "book_hash": book_hash,
                "book_title": book_title,
                "character_name": char.name,
            }],
            ids=[f"{book_hash}_{char.name.lower().replace(' ', '_')}"],
        )
    logger.info("Stored %d characters in Chroma", len(characters))


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python analyze_characters.py <book-title-or-hash> [workers]")
        print("Example: python analyze_characters.py 'The Moon Is a Harsh Mistress'")
        raise SystemExit(1)

    book_query = sys.argv[1]
    workers_override = int(sys.argv[2]) if len(sys.argv) > 2 else None

    settings = Settings()
    store = VectorStoreManager()
    llm = LLMClient(settings)

    max_workers = workers_override or 3

    # Find the book
    collection = store._get_or_create_collection()
    results = collection.get(include=["metadatas"])
    book_hash = None
    book_title = None
    for meta in results["metadatas"]:
        info = BookInfo.model_validate_json(meta["book_info"])
        if book_query.lower() in info.title.lower():
            book_hash = info.content_hash
            book_title = info.title
            break

    if book_hash is None:
        print(f"No book found matching '{book_query}'")
        print("Available books:")
        for meta in results["metadatas"]:
            info = BookInfo.model_validate_json(meta["book_info"])
            print(f"  - {info.title}")
        raise SystemExit(1)

    # Ensure chunks exist
    chunk_count = store.get_chunk_count(book_hash)
    if chunk_count == 0:
        print(f"Book not chunked. Chunking now (chunk_size={settings.chunk_size})...")
        full_text = store.get_book_text(book_hash)
        if full_text is None:
            print("Cannot retrieve full book text for chunking.")
            raise SystemExit(1)
        chunk_count = store.ingest_chunks(full_text, book_hash, chunk_size=settings.chunk_size)
        print(f"Stored {chunk_count} chunks.")

    t0 = time.time()
    characters = analyze_book_characters(
        store, llm, book_hash, book_title, max_workers
    )
    elapsed = time.time() - t0

    print(f"\n{'=' * 60}")
    print(f"Character analysis complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")
    for c in characters:
        print(f"  {c.name} ({c.role})")
        if c.aliases:
            print(f"    aliases: {c.aliases}")

    # Save to JSON for reference
    with open("characters_result.json", "w") as f:
        json.dump([c.model_dump() for c in characters], f, indent=2)
    print(f"\nSaved to characters_result.json")


if __name__ == "__main__":
    main()
