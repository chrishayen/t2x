import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langgraph.graph import END, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from config import Settings


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class CharacterAppearance(BaseModel):
    """Physical appearance details for image generation."""

    height_build: str | None = Field(
        None,
        description="Height and body build (e.g., 'tall and lanky', 'short and stocky')",
    )
    hair: str | None = Field(None, description="Hair color, length, and style")
    eyes: str | None = Field(
        None, description="Eye color and any notable qualities"
    )
    skin_tone: str | None = Field(None, description="Skin tone or complexion")
    clothing: str | None = Field(None, description="Typical clothing or attire")
    distinguishing_features: list[str] = Field(
        default_factory=list,
        description="Any unique physical traits (scars, tattoos, unusual features, etc.)",
    )


class CharacterVoice(BaseModel):
    """Voice characteristics for voice generation / TTS."""

    gender: str | None = Field(
        None,
        description="Gender presentation of the voice (male, female, androgynous, etc.)",
    )
    approximate_age: str | None = Field(
        None,
        description="Approximate age the voice suggests (child, teen, young adult, middle-aged, elderly)",
    )
    pitch: str | None = Field(
        None, description="Pitch quality (high, low, deep, husky, melodic, etc.)"
    )
    tone: str | None = Field(
        None, description="Overall tone (warm, cold, authoritative, gentle, sarcastic, etc.)"
    )
    accent: str | None = Field(
        None, description="Any accent or dialect"
    )
    speaking_style: str | None = Field(
        None,
        description="Speaking mannerisms (formal, casual, stuttering, eloquent, terse, etc.)",
    )
    speed: str | None = Field(
        None, description="Speaking speed (fast, slow, measured, hurried, deliberate)"
    )
    emotion_quality: str | None = Field(
        None,
        description="Emotional undertone (melancholic, cheerful, angry, detached, etc.)",
    )
    sample_quotes: list[str] = Field(
        default_factory=list,
        description="Direct quotes from the text that exemplify the character's voice",
    )


class CharacterInfo(BaseModel):
    """Structured information about a single character."""

    name: str = Field(
        description="The character's primary name as used in the text"
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Any nicknames, titles, or alternative names",
    )
    role: str | None = Field(
        None,
        description="Role in the story (protagonist, antagonist, narrator, side character, etc.)",
    )
    personality_traits: list[str] = Field(
        default_factory=list,
        description="Key personality traits and behavioral tendencies",
    )
    appearance: CharacterAppearance = Field(
        default_factory=CharacterAppearance,
        description="Physical appearance details for image generation",
    )
    voice: CharacterVoice = Field(
        default_factory=CharacterVoice,
        description="Voice characteristics for voice/TTS generation",
    )
    image_generation_prompt: str | None = Field(
        None,
        description="A detailed, ready-to-use prompt describing the character for image generation",
    )
    voice_generation_prompt: str | None = Field(
        None,
        description="A concise prompt describing the character's voice for voice generation / TTS casting",
    )
    notes: str | None = Field(
        None, description="Any additional notes relevant for generation"
    )


class CharacterList(BaseModel):
    characters: list[CharacterInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    index: int
    text: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk_text(text: str, chunk_size: int = 3000, overlap: int = 200) -> list[Chunk]:
    """Split text into overlapping chunks with sequential indices."""
    paragraphs = text.split("\n\n")
    chunks: list[Chunk] = []
    current_chunk: list[str] = []
    current_len = 0
    idx = 0

    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len > chunk_size and current_chunk:
            chunks.append(Chunk(index=idx, text="\n\n".join(current_chunk)))
            idx += 1
            overlap_paras: list[str] = []
            overlap_len = 0
            for p in reversed(current_chunk):
                if overlap_len + len(p) > overlap:
                    break
                overlap_paras.insert(0, p)
                overlap_len += len(p)
            current_chunk = overlap_paras + [para]
            current_len = overlap_len + para_len
        else:
            current_chunk.append(para)
            current_len += para_len

    if current_chunk:
        chunks.append(Chunk(index=idx, text="\n\n".join(current_chunk)))

    return chunks


def _clean_json(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _parse_character_list_json(raw: str) -> list[CharacterInfo]:
    cleaned = _clean_json(raw)
    data = json.loads(cleaned)
    parsed = CharacterList.model_validate(data)
    return parsed.characters


def _parse_single_character(data: dict) -> CharacterInfo | None:
    try:
        return CharacterInfo.model_validate(data)
    except ValidationError:
        return None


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
# LangGraph state
# ---------------------------------------------------------------------------

class GraphState(dict):
    text: str
    chunks: list[Chunk]
    collection_name: str
    roster: list[str]
    alias_map: dict[str, list[str]]  # canonical_name -> [aliases]
    character_map: dict[str, list[int]]
    profiles: list[CharacterInfo]


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

class CharacterExtractionGraph:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.llm_profile = LLMClient(self.settings, model_name=self.settings.profile_model_name)
        self.llm_discover = LLMClient(self.settings, model_name=self.settings.discovery_model_name)
        self.discover_workers = self.settings.discovery_concurrency or self.settings.default_concurrency
        self.profile_workers = self.settings.profile_concurrency or self.settings.default_concurrency
        self.chroma_client = chromadb.Client()
        self.embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(GraphState)
        builder.add_node("chunk", self._node_chunk)
        builder.add_node("discover", self._node_discover)
        builder.add_node("resolve", self._node_resolve)
        builder.add_node("map", self._node_map)
        builder.add_node("profile", self._node_profile)
        builder.add_node("consolidate", self._node_consolidate)

        builder.set_entry_point("chunk")
        builder.add_edge("chunk", "discover")
        builder.add_edge("discover", "resolve")
        builder.add_edge("resolve", "map")
        builder.add_edge("map", "profile")
        builder.add_edge("profile", "consolidate")
        builder.add_edge("consolidate", END)

        return builder.compile()

    # -- Node: chunk --------------------------------------------------------

    def _node_chunk(self, state: GraphState) -> GraphState:
        text = state["text"]
        chunks = _chunk_text(text, chunk_size=3000, overlap=200)
        total = len(chunks)
        print(f"[1/5] CHUNK — Split text into {total} chunks", flush=True)

        collection = self.chroma_client.create_collection(
            name="novel_chunks",
            embedding_function=self.embed_fn,
            get_or_create=True,
        )
        existing = collection.get()
        if existing and existing["ids"]:
            collection.delete(ids=existing["ids"])

        collection.add(
            documents=[c.text for c in chunks],
            metadatas=[{"chunk_index": c.index} for c in chunks],
            ids=[str(c.index) for c in chunks],
        )
        print(f"[1/5] CHUNK — Stored {total} chunks in Chroma ✓", flush=True)

        state["chunks"] = chunks
        state["collection_name"] = "novel_chunks"
        return state

    # -- Node: discover -----------------------------------------------------

    def _node_discover(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        sample_every = max(1, len(chunks) // 20)
        sampled = [chunks[i] for i in range(0, len(chunks), sample_every)]
        total = len(sampled)
        print(f"[2/5] DISCOVER — Sampling {total} chunks (using {self.settings.discovery_model_name})", flush=True)

        all_names: list[str] = []
        completed = 0

        with ThreadPoolExecutor(max_workers=self.discover_workers) as executor:
            future_to_idx = {
                executor.submit(self._discover_chunk, chunk): i
                for i, chunk in enumerate(sampled)
            }
            for future in as_completed(future_to_idx):
                completed += 1
                try:
                    names = future.result()
                    all_names.extend(names)
                    print(f"[2/5] DISCOVER — {completed}/{total} chunks done ({len(names)} names found)", flush=True)
                except Exception as exc:
                    print(f"[2/5] DISCOVER — {completed}/{total} chunks done (error: {exc})", flush=True)

        seen: set[str] = set()
        roster: list[str] = []
        for name in all_names:
            key = name.lower().strip().rstrip(".")
            if key and key not in seen:
                seen.add(key)
                roster.append(name.strip())

        print(f"[2/6] DISCOVER — Found {len(roster)} unique characters ✓", flush=True)
        state["roster"] = roster
        return state

    def _node_resolve(self, state: GraphState) -> GraphState:
        roster: list[str] = state["roster"]
        total = len(roster)
        print(f"[3/6] RESOLVE — Grouping {total} names by identity (using {self.settings.discovery_model_name})", flush=True)

        prompt = (
            "You are a literary analyst. Below is a list of character names found in a novel.\n"
            "Some names refer to the SAME person (e.g., a full name and a nickname).\n"
            "Group them by identity. For each group, pick the most commonly used name as 'canonical'.\n"
            "Do NOT group names that clearly refer to different people.\n\n"
            "Return ONLY a JSON object in this exact format (no markdown, no extra text):\n"
            '{"groups": [{"canonical": "Mannie", "aliases": ["Manuel", "Manuel Garcia O\'Kelly"]}]}\n\n'
            "NAMES:\n"
            + "\n".join(f"- {name}" for name in roster)
        )
        raw = self.llm_discover.chat([{"role": "user", "content": prompt}])
        alias_map: dict[str, list[str]] = {}
        try:
            cleaned = _clean_json(raw)
            data = json.loads(cleaned)
            if isinstance(data, dict) and "groups" in data:
                for group in data["groups"]:
                    canonical = str(group.get("canonical", "")).strip()
                    aliases = [str(a).strip() for a in group.get("aliases", []) if str(a).strip()]
                    if canonical:
                        alias_map[canonical] = aliases
            elif isinstance(data, list):
                for group in data:
                    canonical = str(group.get("canonical", "")).strip() if isinstance(group, dict) else ""
                    aliases = [str(a).strip() for a in group.get("aliases", []) if str(a).strip()] if isinstance(group, dict) else []
                    if canonical:
                        alias_map[canonical] = aliases
        except Exception as exc:
            print(f"[3/6] RESOLVE — Alias resolution failed ({exc}), using raw roster", flush=True)
            # Fallback: each name is its own canonical character
            for name in roster:
                alias_map[name] = []

        print(f"[3/6] RESOLVE — Resolved into {len(alias_map)} canonical characters ✓", flush=True)
        state["alias_map"] = alias_map
        return state

    def _discover_chunk(self, chunk: Chunk) -> list[str]:
        # Attempt 1: strict JSON
        prompt = (
            "You are scanning a passage of a novel. List EVERY named character that appears or is mentioned.\n"
            "Include full names, nicknames, and aliases. Do NOT include generic roles like 'the guard' or 'a waiter' unless they are proper names.\n"
            "Return ONLY a JSON object in this exact format (no markdown, no extra text):\n"
            '{"characters": ["Name One", "Name Two", "Nickname"]}\n\n'
            f"PASSAGE:\n{chunk.text}"
        )
        for attempt in range(2):
            raw = self.llm_discover.chat([{"role": "user", "content": prompt}])
            try:
                cleaned = _clean_json(raw)
                data = json.loads(cleaned)
                if isinstance(data, dict) and "characters" in data:
                    return [str(n) for n in data["characters"] if str(n).strip()]
                if isinstance(data, list):
                    return [str(n) for n in data if str(n).strip()]
            except Exception:
                if attempt == 0:
                    print(f"    Chunk {chunk.index} JSON parse failed, retrying...", flush=True)
                    continue
                else:
                    print(f"    Chunk {chunk.index} JSON retry failed, falling back to plain text", flush=True)

        # Fallback: ask for plain text list
        fallback_prompt = (
            "You are scanning a passage of a novel. List EVERY named character that appears or is mentioned.\n"
            "Include full names, nicknames, and aliases. Do NOT include generic roles.\n"
            "Return ONLY a plain list, one name per line, nothing else.\n\n"
            f"PASSAGE:\n{chunk.text}"
        )
        raw = self.llm_discover.chat([{"role": "user", "content": fallback_prompt}])
        names: list[str] = []
        for line in raw.splitlines():
            line = line.strip().strip("-\u2022*\"'")
            if line and len(line) > 1 and not line.lower().startswith(("here", "note", "the ", "a ", "an ", "passage", "character")):
                names.append(line)
        if not names:
            print(f"    Chunk {chunk.index} fallback also returned no names. Raw snippet: {raw[:200]!r}", flush=True)
        return names

    # -- Node: map ----------------------------------------------------------

    def _node_map(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        roster: list[str] = state["roster"]
        character_map: dict[str, list[int]] = {}
        total = len(roster)
        alias_map: dict[str, list[str]] = state.get("alias_map", {})
        total = len(alias_map)
        print(f"[4/6] MAP — Mapping {total} canonical characters to chunks", flush=True)

        for i, (canonical, aliases) in enumerate(alias_map.items(), 1):
            all_names = [canonical] + aliases
            indices: set[int] = set()
            for chunk in chunks:
                chunk_lower = chunk.text.lower()
                if any(name.lower() in chunk_lower for name in all_names):
                    indices.add(chunk.index)

            if len(indices) < 3:
                collection = self.chroma_client.get_collection(
                    name=state["collection_name"],
                    embedding_function=self.embed_fn,
                )
                results = collection.query(
                    query_texts=[f"passages about {canonical}"],
                    n_results=min(10, len(chunks)),
                )
                if results and results["metadatas"]:
                    for meta in results["metadatas"][0]:
                        indices.add(meta["chunk_index"])

            character_map[canonical] = sorted(indices)
            print(f"[4/6] MAP — {i}/{total} '{canonical}' (aliases: {len(aliases)}) → {len(indices)} chunks", flush=True)

        print(f"[4/6] MAP — All {total} characters mapped ✓", flush=True)
        state["character_map"] = character_map
        return state

    # -- Node: profile ------------------------------------------------------

    def _node_profile(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        character_map: dict[str, list[int]] = state["character_map"]
        schema = CharacterList.model_json_schema()
        chunk_by_index = {c.index: c for c in chunks}

        total = len(character_map)
        print(f"[5/6] PROFILE — Profiling {total} characters (using {self.settings.profile_model_name})", flush=True)

        profiles: list[CharacterInfo] = []
        completed = 0

        with ThreadPoolExecutor(max_workers=self.profile_workers) as executor:
            future_to_name = {
                executor.submit(
                    self._profile_character, name, indices, chunk_by_index, schema
                ): name
                for name, indices in character_map.items()
            }
            for future in as_completed(future_to_name):
                completed += 1
                name = future_to_name[future]
                try:
                    char = future.result()
                    if char:
                        profiles.append(char)
                        print(f"[5/6] PROFILE — {completed}/{total} '{char.name}' done ✓", flush=True)
                    else:
                        print(f"[5/6] PROFILE — {completed}/{total} '{name}' failed (no data)", flush=True)
                except Exception as exc:
                    print(f"[5/6] PROFILE — {completed}/{total} '{name}' failed ({exc})", flush=True)

        print(f"[5/6] PROFILE — {len(profiles)}/{total} characters profiled ✓", flush=True)
        state["profiles"] = profiles
        return state

    def _profile_character(
        self,
        name: str,
        indices: list[int],
        chunk_by_index: dict[int, Chunk],
        schema: dict[str, Any],
    ) -> CharacterInfo | None:
        passages = "\n\n".join(chunk_by_index[i].text for i in indices if i in chunk_by_index)
        max_ctx = 30000
        if len(passages) > max_ctx:
            truncated: list[str] = []
            running = 0
            for i in indices:
                text = chunk_by_index[i].text
                if running + len(text) > max_ctx:
                    break
                truncated.append(text)
                running += len(text)
            passages = "\n\n".join(truncated)

        if not passages.strip():
            return CharacterInfo(name=name, notes="No relevant passages found.")

        # Attempt 1-2: JSON extraction
        json_prompt = (
            f"You are a literary analyst. Extract a complete character profile for '{name}' "
            "from the provided passages. Gather all details necessary for later voice generation (TTS) and image generation.\n\n"
            "Include: name, aliases, role, personality traits, physical appearance, voice characteristics, "
            "and ready-to-use prompts for image and voice generation. Infer reasonable details from context.\n\n"
            "Return ONLY valid JSON matching this schema (no markdown, no extra text):\n"
            f"{json.dumps(schema, indent=2)}\n\n"
            f"PASSAGES:\n{passages}"
        )
        for attempt in range(2):
            raw = self.llm_profile.chat([{"role": "user", "content": json_prompt}])
            try:
                cleaned = _clean_json(raw)
                data = json.loads(cleaned)
                if isinstance(data, dict) and "characters" in data and isinstance(data["characters"], list):
                    chars = [_parse_single_character(item) for item in data["characters"]]
                    chars = [c for c in chars if c is not None]
                    if chars:
                        char = chars[0]
                        char.name = name
                        return char
                single = _parse_single_character(data)
                if single:
                    single.name = name
                    return single
            except Exception:
                if attempt == 0:
                    print(f"    '{name}' JSON parse failed, retrying...", flush=True)
                    continue
                else:
                    print(f"    '{name}' JSON retry failed, falling back to plain text", flush=True)

        # Fallback: structured plain text
        fallback_prompt = (
            f"You are a literary analyst. Extract a complete character profile for '{name}' "
            "from the provided passages. Infer reasonable details from context.\n\n"
            "Return ONLY a plain text profile using these exact section headers (no markdown, no JSON):\n\n"
            "NAME:\n"
            "ALIASES:\n"
            "ROLE:\n"
            "PERSONALITY:\n"
            "APPEARANCE:\n"
            "VOICE:\n"
            "IMAGE_PROMPT:\n"
            "VOICE_PROMPT:\n\n"
            f"PASSAGES:\n{passages}"
        )
        raw = self.llm_profile.chat([{"role": "user", "content": fallback_prompt}])
        char = self._parse_plaintext_profile(name, raw)
        if char:
            return char
        print(f"    '{name}' fallback also failed. Raw snippet: {raw[:200]!r}", flush=True)
        return None

    def _parse_plaintext_profile(self, name: str, raw: str) -> CharacterInfo | None:
        """Parse a structured plain text profile into CharacterInfo."""
        char = CharacterInfo(name=name)
        sections: dict[str, str] = {}
        current_header = ""
        current_body: list[str] = []

        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.upper().rstrip(":") in {
                "NAME", "ALIASES", "ROLE", "PERSONALITY", "APPEARANCE", "VOICE", "IMAGE_PROMPT", "VOICE_PROMPT", "NOTES"
            }:
                if current_header:
                    sections[current_header] = "\n".join(current_body).strip()
                current_header = stripped.upper().rstrip(":")
                current_body = []
            else:
                current_body.append(line)
        if current_header:
            sections[current_header] = "\n".join(current_body).strip()

        if "ALIASES" in sections:
            char.aliases = [a.strip() for a in sections["ALIASES"].split(",") if a.strip()]
        if "ROLE" in sections:
            char.role = sections["ROLE"]
        if "PERSONALITY" in sections:
            char.personality_traits = [p.strip("-\u2022* ") for p in sections["PERSONALITY"].splitlines() if p.strip()]
        if "APPEARANCE" in sections:
            app = sections["APPEARANCE"]
            char.appearance.height_build = self._extract_field(app, "height/build")
            char.appearance.hair = self._extract_field(app, "hair")
            char.appearance.eyes = self._extract_field(app, "eyes")
            char.appearance.skin_tone = self._extract_field(app, "skin")
            char.appearance.clothing = self._extract_field(app, "clothing")
            char.appearance.distinguishing_features = [f.strip("-\u2022* ") for f in app.splitlines() if f.strip().startswith(("-", "*", "\u2022"))]
        if "VOICE" in sections:
            voice = sections["VOICE"]
            char.voice.gender = self._extract_field(voice, "gender")
            char.voice.approximate_age = self._extract_field(voice, "age")
            char.voice.pitch = self._extract_field(voice, "pitch")
            char.voice.tone = self._extract_field(voice, "tone")
            char.voice.accent = self._extract_field(voice, "accent")
            char.voice.speaking_style = self._extract_field(voice, "speaking style")
            char.voice.speed = self._extract_field(voice, "speed")
            char.voice.emotion_quality = self._extract_field(voice, "emotion")
            char.voice.sample_quotes = [q.strip().strip('"') for q in voice.splitlines() if '"' in q]
        if "IMAGE_PROMPT" in sections:
            char.image_generation_prompt = sections["IMAGE_PROMPT"]
        if "VOICE_PROMPT" in sections:
            char.voice_generation_prompt = sections["VOICE_PROMPT"]
        if "NOTES" in sections:
            char.notes = sections["NOTES"]

        if char.role or char.personality_traits or char.appearance.height_build or char.voice.gender:
            return char
        return None

    @staticmethod
    def _extract_field(text: str, field_name: str) -> str | None:
        for line in text.splitlines():
            if field_name.lower() in line.lower() and ":" in line:
                return line.split(":", 1)[1].strip()
        return None

    # -- Node: consolidate --------------------------------------------------

    def _node_consolidate(self, state: GraphState) -> GraphState:
        profiles: list[CharacterInfo] = state["profiles"]
        total = len(profiles)
        print(f"[6/6] CONSOLIDATE — Merging {total} profiles into unique characters...", flush=True)

        by_name: dict[str, CharacterInfo] = {}
        for char in profiles:
            key = char.name.lower().strip()
            if key in by_name:
                existing = by_name[key]
                existing.aliases = list(set(existing.aliases + char.aliases))
                existing.personality_traits = list(
                    set(existing.personality_traits + char.personality_traits)
                )
                if char.notes and existing.notes and char.notes not in existing.notes:
                    existing.notes += " " + char.notes
            else:
                by_name[key] = char

        state["profiles"] = list(by_name.values())
        print(f"[6/6] CONSOLIDATE — {len(state['profiles'])} unique characters ✓", flush=True)
        return state

    # -- Public API ---------------------------------------------------------

    def extract_from_text(self, text: str) -> list[CharacterInfo]:
        graph = self._build_graph()
        state = GraphState(
            text=text,
            chunks=[],
            collection_name="",
            roster=[],
            alias_map={},
            character_map={},
            profiles=[],
        )
        final_state = graph.invoke(state)
        return final_state["profiles"]

    def extract_from_file(self, path: str | Path) -> list[CharacterInfo]:
        text = Path(path).read_text(encoding="utf-8")
        return self.extract_from_text(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python characters.py <path-to-text-file>")
        raise SystemExit(1)

    extractor = CharacterExtractionGraph()
    characters = extractor.extract_from_file(sys.argv[1])
    for char in characters:
        print(char.model_dump_json(indent=2))
