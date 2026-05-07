"""Character analysis — discovers characters and their aliases via the LLM API."""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from config import Settings
from src.models.chunk import BookInfo
from src.vector_store.manager import VectorStoreManager

logger = logging.getLogger("characters")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class CharacterInfo(BaseModel):
    """Structured information about a single character."""

    name: str = Field(description="The character's primary name as used in the text")
    aliases: list[str] = Field(
        default_factory=list,
        description="Any nicknames, titles, or alternative names used for this character",
    )
    role: str | None = Field(
        None,
        description="Role in the story (protagonist, antagonist, narrator, side character, etc.)",
    )
    personality_traits: list[str] = Field(
        default_factory=list,
        description="Key personality traits and behavioral tendencies",
    )
    appearance: str | None = Field(
        None,
        description="Physical appearance details",
    )
    notes: str | None = Field(
        None, description="Any additional notes relevant for generation"
    )


class CharacterList(BaseModel):
    characters: list[CharacterInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LLM client wrapper (handles reasoning models)
# ---------------------------------------------------------------------------


class LLMClient:
    def __init__(self, settings: Settings, model_name: str | None = None) -> None:
        self.settings = settings
        self.model_name = model_name or settings.model_name
        self.client = OpenAI(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            timeout=settings.request_timeout,
        )

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        # Fallback for reasoning models (e.g., Qwen)
        if not content.strip():
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning:
                content = reasoning
        return content


# ---------------------------------------------------------------------------
# Character analysis
# ---------------------------------------------------------------------------


def analyze_characters(
    book_text: str,
    llm: LLMClient,
    chunk_size: int = 15000,
) -> list[CharacterInfo]:
    """Analyze a book for characters and their aliases.

    Splits the book into chunks to fit within context limits,
    analyzes each chunk, then merges results.

    Args:
        book_text: The full book text.
        llm: The LLM client to use for analysis.
        chunk_size: Maximum characters per chunk for LLM context.

    Returns:
        List of CharacterInfo objects.
    """
    # Split book into chunks
    chunks: list[str] = []
    for i in range(0, len(book_text), chunk_size):
        chunks.append(book_text[i:i + chunk_size])

    logger.info("Analyzing %d chunks for characters", len(chunks))

    all_characters: list[CharacterInfo] = []

    for i, chunk in enumerate(chunks):
        logger.info("Analyzing chunk %d/%d", i + 1, len(chunks))
        characters = _analyze_chunk(chunk, llm)
        all_characters.extend(characters)

    # Merge results
    merged = _merge_characters(all_characters)

    logger.info("Found %d unique characters", len(merged))
    return merged


def _analyze_chunk(chunk: str, llm: LLMClient) -> list[CharacterInfo]:
    """Analyze a single chunk for characters."""
    schema = CharacterList.model_json_schema()

    prompt = (
        "You are a literary analyst. Extract ALL named characters from the following text passage.\n\n"
        "For each character, provide:\n"
        "- name: The primary name as used in the text\n"
        "- aliases: Any nicknames, titles, or alternative names\n"
        "- role: Their role in the story (protagonist, antagonist, side character, etc.)\n"
        "- personality_traits: Key traits and behaviors\n"
        "- appearance: Physical description if mentioned\n"
        "- notes: Any other relevant details\n\n"
        "Return ONLY valid JSON matching this schema (no markdown, no extra text):\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "PASSAGE:\n"
        f"{chunk}"
    )

    for attempt in range(3):
        try:
            raw = llm.chat([{"role": "user", "content": prompt}])
            cleaned = _clean_json(raw)
            data = json.loads(cleaned)
            parsed = CharacterList.model_validate(data)
            return parsed.characters
        except Exception as exc:
            logger.warning("Chunk analysis failed (attempt %d/%d): %s", attempt + 1, 3, exc)
            if attempt == 2:
                logger.error("Failed to analyze chunk after 3 attempts")
                return []


def _merge_characters(characters: list[CharacterInfo]) -> list[CharacterInfo]:
    """Merge character results, deduplicating by name."""
    by_name: dict[str, CharacterInfo] = {}

    for char in characters:
        key = char.name.lower().strip()
        if key in by_name:
            existing = by_name[key]
            # Merge aliases
            existing.aliases = list(set(existing.aliases + char.aliases))
            # Merge personality traits
            existing.personality_traits = list(set(existing.personality_traits + char.personality_traits))
            # Merge notes
            if char.notes and existing.notes and char.notes not in existing.notes:
                existing.notes += " " + char.notes
            # Fill in missing fields
            if not existing.role and char.role:
                existing.role = char.role
            if not existing.appearance and char.appearance:
                existing.appearance = char.appearance
        else:
            by_name[key] = char

    return list(by_name.values())


def _clean_json(raw: str) -> str:
    """Remove markdown code fences from JSON responses."""
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()
