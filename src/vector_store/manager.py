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
    # Chunking
    # -----------------------------------------------------------------------

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 3000) -> list[str]:
        """Split text into chunks by paragraph, respecting chunk_size."""
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > chunk_size and current:
                chunks.append("\n\n".join(current))
                current = [para]
                current_len = para_len
            else:
                current.append(para)
                current_len += para_len

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def ingest_chunks(self, text: str, content_hash: str, chunk_size: int = 3000) -> int:
        """Chunk the book text and store each chunk in Chroma.

        Returns the number of chunks stored.
        """
        chunks = self.chunk_text(text, chunk_size=chunk_size)
        collection = self._get_or_create_collection(name="chunks")

        # Clear old chunks for this book
        existing = collection.get(where={"book_hash": content_hash})
        if existing and existing["ids"]:
            collection.delete(ids=existing["ids"])

        ids = [f"{content_hash}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"book_hash": content_hash, "chunk_index": i} for i in range(len(chunks))]

        collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info("Stored %d chunks for book '%s'", len(chunks), content_hash[:12])
        return len(chunks)

    def get_chunk_count(self, content_hash: str) -> int:
        """Return the number of chunks stored for a book."""
        collection = self._get_or_create_collection(name="chunks")
        results = collection.get(where={"book_hash": content_hash})
        return len(results["ids"]) if results and results["ids"] else 0

    def get_chunk(self, content_hash: str, chunk_index: int) -> str | None:
        """Retrieve a single chunk by index."""
        collection = self._get_or_create_collection(name="chunks")
        chunk_id = f"{content_hash}_chunk_{chunk_index}"
        results = collection.get(ids=[chunk_id], include=["documents"])
        if results and results["ids"]:
            return results["documents"][0]
        return None

    # -----------------------------------------------------------------------
    # Chunking
    # -----------------------------------------------------------------------

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 3000) -> list[str]:
        """Split text into chunks by paragraph, respecting chunk_size."""
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > chunk_size and current:
                chunks.append("\n\n".join(current))
                current = [para]
                current_len = para_len
            else:
                current.append(para)
                current_len += para_len

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def ingest_chunks(self, text: str, content_hash: str, chunk_size: int = 3000) -> int:
        """Chunk the book text and store each chunk in Chroma.

        Returns the number of chunks stored.
        """
        chunks = self.chunk_text(text, chunk_size=chunk_size)
        collection = self._get_or_create_collection(name="chunks")

        # Clear old chunks for this book
        existing = collection.get(where={"book_hash": content_hash})
        if existing and existing["ids"]:
            collection.delete(ids=existing["ids"])

        ids = [f"{content_hash}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"book_hash": content_hash, "chunk_index": i} for i in range(len(chunks))]

        collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info("Stored %d chunks for book '%s'", len(chunks), content_hash[:12])
        return len(chunks)

    def get_chunk_count(self, content_hash: str) -> int:
        """Return the number of chunks stored for a book."""
        collection = self._get_or_create_collection(name="chunks")
        results = collection.get(where={"book_hash": content_hash})
        return len(results["ids"]) if results and results["ids"] else 0

    def get_chunk(self, content_hash: str, chunk_index: int) -> str | None:
        """Retrieve a single chunk by index."""
        collection = self._get_or_create_collection(name="chunks")
        chunk_id = f"{content_hash}_chunk_{chunk_index}"
        results = collection.get(ids=[chunk_id], include=["documents"])
        if results and results["ids"]:
            return results["documents"][0]
        return None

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
