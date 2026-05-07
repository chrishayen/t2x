"""Minimal models for book ingestion."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BookInfo(BaseModel):
    """Metadata about an ingested book."""

    title: str = Field(description="Title of the book")
    source_path: str = Field(description="Path to the source file")
    content_hash: str = Field(description="SHA-256 hash of the book text")
    total_characters: int = Field(description="Total character count")
    total_words: int = Field(description="Total word count")
    ingested_at: str = Field(default="", description="ISO timestamp of ingestion")
