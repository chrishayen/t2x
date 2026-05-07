"""Chroma vector store — stores the full book text for fast retrieval."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import chromadb

from src.models.chunk import BookInfo

logger = logging.getLogger(__name__)

DEFAULT_PERSIST_DIR = ".chroma_db"


class VectorStoreManager:
    """Stores and retrieves the full book text from Chroma."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self._client: chromadb.PersistentClient | None = None

    @property
    def client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    # -----------------------------------------------------------------------
    # Book hashing & caching
    # -----------------------------------------------------------------------

    @staticmethod
    def hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def is_book_ingested(self, content_hash: str) -> bool:
        """Check if a book with this hash is already stored."""
        collection = self._get_or_create_collection()
        results = collection.get(ids=[content_hash])
        return bool(results and results["ids"])

    def get_book_info(self, content_hash: str) -> BookInfo | None:
        """Retrieve stored book metadata."""
        collection = self._get_or_create_collection()
        results = collection.get(ids=[content_hash])
        if not results or not results["ids"]:
            return None
        return BookInfo.model_validate_json(results["metadatas"][0]["book_info"])

    def get_book_text(self, content_hash: str) -> str | None:
        """Retrieve the full book text."""
        collection = self._get_or_create_collection()
        results = collection.get(ids=[content_hash], include=["documents"])
        if not results or not results["ids"]:
            return None
        return results["documents"][0]

    # -----------------------------------------------------------------------
    # Ingestion
    # -----------------------------------------------------------------------

    def ingest_book(self, text: str, book_info: BookInfo) -> None:
        """Store the full book text in Chroma."""
        collection = self._get_or_create_collection()

        # Upsert: delete if exists, then add
        existing = collection.get(ids=[book_info.content_hash])
        if existing and existing["ids"]:
            collection.delete(ids=[book_info.content_hash])

        collection.add(
            documents=[text],
            metadatas=[{"book_info": book_info.model_dump_json()}],
            ids=[book_info.content_hash],
        )
        logger.info("Stored book '%s' (%d chars, %d words)", book_info.title, book_info.total_characters, book_info.total_words)

    # -----------------------------------------------------------------------
    # Semantic search (optional, for later pipeline stages)
    # -----------------------------------------------------------------------

    def search(
        self,
        query: str,
        content_hash: str,
        n_results: int = 5,
    ) -> list[tuple[str, float]]:
        """Search within a specific book for relevant passages.

        Returns list of (text_snippet, distance) tuples.
        """
        collection = self._get_or_create_collection()
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"id": content_hash},  # scoped to this book
            include=["documents", "distances"],
        )
        if not results or not results["ids"]:
            return []
        snippets: list[tuple[str, float]] = []
        for i in range(len(results["ids"][0])):
            snippets.append((
                results["documents"][0][i],
                results["distances"][0][i] if results.get("distances") else 0.0,
            ))
        return snippets

    # -----------------------------------------------------------------------
    # Collection management
    # -----------------------------------------------------------------------

    def _get_or_create_collection(self, name: str = "books"):
        try:
            return self.client.get_collection(name=name)
        except Exception:
            return self.client.create_collection(name=name)

    def summary(self) -> dict[str, Any]:
        collection = self._get_or_create_collection()
        return {
            "persist_dir": str(self.persist_dir),
            "books_stored": collection.count(),
        }
