#!/usr/bin/env python3
"""Analyze a book for characters and store results in Chroma."""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from config import Settings
from src.models.chunk import BookInfo
from src.pipeline.characters import (
    CharacterInfo,
    CharacterList,
    LLMClient,
    _analyze_chunk,
    _merge_characters,
)
from src.vector_store.manager import VectorStoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("analyze")


def analyze_book_characters(
    store: VectorStoreManager,
    llm: LLMClient,
    book_hash: str,
    chunk_size: int = 20000,
    max_workers: int = 3,
) -> list[CharacterInfo]:
    """Split book into chunks, analyze in parallel, merge results, store in Chroma."""
    text = store.get_book_text(book_hash)
    if text is None:
        logger.error("Book not found: %s", book_hash)
        return []

    book_info = store.get_book_info(book_hash)
    logger.info("Analyzing '%s' (%d words)", book_info.title, book_info.total_words)

    # Split into chunks
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    logger.info("Split into %d chunks", len(chunks))

    # Analyze in parallel
    all_characters: list[CharacterInfo] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_analyze_chunk, c, llm): i for i, c in enumerate(chunks)}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                chars = future.result()
                all_characters.extend(chars)
                logger.info("Chunk %d/%d done (%d chars found)", idx + 1, len(chunks), len(chars))
            except Exception as exc:
                logger.error("Chunk %d/%d FAILED: %s", idx + 1, len(chunks), exc)

    # Merge
    merged = _merge_characters(all_characters)
    logger.info("Merged to %d unique characters", len(merged))

    # Store in Chroma
    _store_characters(store, book_hash, merged, book_info.title)

    return merged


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
        print("Usage: python analyze_characters.py <book-title-or-hash> [chunk_size] [workers]")
        print("Example: python analyze_characters.py 'The Moon Is a Harsh Mistress'")
        raise SystemExit(1)

    book_query = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    workers_override = int(sys.argv[3]) if len(sys.argv) > 3 else None

    settings = Settings()
    store = VectorStoreManager()
    llm = LLMClient(settings)

    max_workers = workers_override or settings.default_concurrency

    # Find the book
    collection = store._get_or_create_collection()
    results = collection.get(include=["metadatas"])
    book_hash = None
    for meta in results["metadatas"]:
        info = BookInfo.model_validate_json(meta["book_info"])
        if book_query.lower() in info.title.lower():
            book_hash = info.content_hash
            break

    if book_hash is None:
        print(f"No book found matching '{book_query}'")
        print("Available books:")
        for meta in results["metadatas"]:
            info = BookInfo.model_validate_json(meta["book_info"])
            print(f"  - {info.title}")
        raise SystemExit(1)

    t0 = time.time()
    characters = analyze_book_characters(store, llm, book_hash, chunk_size, max_workers)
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
