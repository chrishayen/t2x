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

class SceneElement(BaseModel):
    """Any described entity, setting, object, or atmosphere needed for visual scene generation."""

    name: str = Field(description="The name or label of this element")
    category: str = Field(
        description="One of: location, object, vehicle, structure, group, atmosphere, lighting, time_period"
    )
    description: str = Field(description="What it is and how it appears in the text")
    visual_appearance: str | None = Field(
        None, description="Detailed visual description for image generation"
    )
    lighting: str | None = Field(
        None, description="Lighting conditions described (dim, fluorescent, torchlight, etc.)"
    )
    mood: str | None = Field(
        None, description="Atmospheric mood (tense, serene, chaotic, ominous, etc.)"
    )
    time_period: str | None = Field(
        None, description="Time of day or era if specified"
    )
    associated_characters: list[str] = Field(
        default_factory=list,
        description="Named characters linked to this element",
    )
    image_generation_prompt: str | None = Field(
        None,
        description="A detailed, ready-to-use prompt describing this element for image generation",
    )
    notes: str | None = Field(
        None, description="Any additional notes relevant for generation"
    )


class ElementList(BaseModel):
    elements: list[SceneElement] = Field(default_factory=list)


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


def _parse_element_list_json(raw: str) -> list[SceneElement]:
    cleaned = _clean_json(raw)
    data = json.loads(cleaned)
    parsed = ElementList.model_validate(data)
    return parsed.elements


def _parse_single_element(data: dict) -> SceneElement | None:
    try:
        return SceneElement.model_validate(data)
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
    alias_map: dict[str, list[str]]
    element_map: dict[str, list[int]]
    profiles: list[SceneElement]


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

class SceneExtractionGraph:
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
        print(f"[1/6] CHUNK — Split text into {total} chunks", flush=True)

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
        print(f"[1/6] CHUNK — Stored {total} chunks in Chroma ✓", flush=True)

        state["chunks"] = chunks
        state["collection_name"] = "novel_chunks"
        return state

    # -- Node: discover -----------------------------------------------------

    def _node_discover(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        sample_every = max(1, len(chunks) // 20)
        sampled = [chunks[i] for i in range(0, len(chunks), sample_every)]
        total = len(sampled)
        print(f"[2/6] DISCOVER — Sampling {total} chunks (using {self.settings.discovery_model_name})", flush=True)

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
                    print(f"[2/6] DISCOVER — {completed}/{total} chunks done ({len(names)} elements found)", flush=True)
                except Exception as exc:
                    print(f"[2/6] DISCOVER — {completed}/{total} chunks done (error: {exc})", flush=True)

        seen: set[str] = set()
        roster: list[str] = []
        for name in all_names:
            key = name.lower().strip().rstrip(".")
            if key and key not in seen:
                seen.add(key)
                roster.append(name.strip())

        print(f"[2/6] DISCOVER — Found {len(roster)} unique elements ✓", flush=True)
        state["roster"] = roster
        return state

    # Common junk patterns to filter out post-discovery
    _ABSTRACT_MOODS = frozenset({
        "angry", "tense", "confused", "surprised", "stunned", "secretive", "conspiratorial",
        "ominous", "hostile", "oppressive", "desperate", "paranoid", "frantic", "rebellious",
        "chaotic", "urgent", "dangerous", "alert", "serene", "cheerful", "grim", "bleak",
        "hopeful", "somber", "melancholy", "euphoric", "anxious", "fearful", "defiant",
        "waited", "waiting", "safety", "early", "late", "present", "current", "daily",
    })
    _TEMPORAL_WORDS = frozenset({
        "morning", "evening", "night", "noon", "midnight", "dawn", "dusk", "today",
        "tomorrow", "yesterday", "now", "then", "soon", "later", "before", "after",
    })

    def _is_valid_element(self, name: str) -> bool:
        """Heuristic filter to drop characters, abstract moods, and junk."""
        n = name.lower().strip().rstrip(".").strip('"').strip("'")
        if not n or len(n) < 2:
            return False
        # Drop character-like titles standing alone
        if n in ("prof", "prof.", "doctor", "dr.", "dr", "colonel", "col.", "chairman",
                 "deputy warden", "warden", "chief engineer", "department heads",
                 "sender", "witness", "boys", "kids", "adults", "human beings"):
            return False
        # Drop pure mood/atmosphere descriptors
        if n.endswith((" mood", " feeling", " atmosphere")) and " " not in n.rsplit(" ", 1)[0]:
            return False
        # Drop single-word abstract moods
        if " " not in n and n in self._ABSTRACT_MOODS:
            return False
        # Drop standalone temporal words
        if " " not in n and n in self._TEMPORAL_WORDS:
            return False
        # Drop years/dates standing alone
        if n.replace(" ", "").replace("'", "").replace("st", "").replace("nd", "").replace("rd", "").replace("th", "").isdigit():
            return False
        # Drop action phrases
        if any(n.startswith(v) for v in ("frothing ", "hoarding ", "six hours ", "next twenty ", "first of ", "seven to ")):
            return False
        # Drop overly vague single words
        if " " not in n and n in ("surface", "station", "house", "ring", "plate", "file", "cell", "drill", "capsule", "tanks", "helmets"):
            # These are too generic without context; keep if multi-word
            return False
        return True

    def _discover_chunk(self, chunk: Chunk) -> list[str]:
        prompt = (
            "You are scanning a passage of a novel for VISUAL SCENE GENERATION.\n"
            "List ONLY tangible, visually-described elements: locations, settings, objects, vehicles, "
            "structures, groups of people, lighting conditions, and atmospheric effects that have PHYSICAL manifestations.\n\n"
            "CRITICAL RULES:\n"
            "- DO NOT include named characters or individual people (e.g., 'Prof', 'Wyoh', 'Mannie').\n"
            "- DO NOT include abstract emotions without physical scene details (e.g., 'angry mood', 'tense feeling').\n"
            "- DO NOT include generic single words like 'station', 'house', 'ring' unless part of a specific name.\n"
            "- DO NOT include standalone years, dates, or vague time words like 'early', 'late', 'present day'.\n"
            "- DO include: 'Luna City', 'stone corridor', 'torchlight', 'armed guards', 'hover truck', 'fluorescent tubes'.\n\n"
            "Return ONLY a JSON object in this exact format (no markdown, no extra text):\n"
            '{"elements": ["Luna City", "stone corridor", "torchlight", "armed guards", "hover truck"]}\n\n'
            f"PASSAGE:\n{chunk.text}"
        )
        for attempt in range(2):
            raw = self.llm_discover.chat([{"role": "user", "content": prompt}])
            try:
                cleaned = _clean_json(raw)
                data = json.loads(cleaned)
                candidates = []
                if isinstance(data, dict) and "elements" in data:
                    candidates = [str(n) for n in data["elements"] if str(n).strip()]
                elif isinstance(data, list):
                    candidates = [str(n) for n in data if str(n).strip()]
                return [c for c in candidates if self._is_valid_element(c)]
            except Exception:
                if attempt == 0:
                    print(f"    Chunk {chunk.index} JSON parse failed, retrying...", flush=True)
                    continue
                else:
                    print(f"    Chunk {chunk.index} JSON retry failed, falling back to plain text", flush=True)

        fallback_prompt = (
            "You are scanning a passage of a novel for VISUAL SCENE GENERATION.\n"
            "List ONLY tangible, visually-described elements: locations, settings, objects, vehicles, "
            "structures, groups of people, lighting conditions, and atmospheric effects.\n"
            "DO NOT include: character names, abstract emotions, generic single words, or standalone dates.\n"
            "Return ONLY a plain list, one element per line, nothing else.\n\n"
            f"PASSAGE:\n{chunk.text}"
        )
        raw = self.llm_discover.chat([{"role": "user", "content": fallback_prompt}])
        names: list[str] = []
        for line in raw.splitlines():
            line = line.strip().strip("-\u2022*\"'")
            if line and len(line) > 1 and not line.lower().startswith(("here", "note", "the ", "a ", "an ", "passage", "element")):
                if self._is_valid_element(line):
                    names.append(line)
        if not names:
            print(f"    Chunk {chunk.index} fallback also returned no elements. Raw snippet: {raw[:200]!r}", flush=True)
        return names

    # -- Node: resolve ------------------------------------------------------

    def _normalize_name(self, name: str) -> str:
        """Strip articles and lowercase for deduplication."""
        n = name.lower().strip().rstrip(".").strip('"').strip("'")
        for prefix in ("the ", "a ", "an "):
            if n.startswith(prefix):
                n = n[len(prefix):]
        return n.strip()

    def _dedupe_roster(self, roster: list[str]) -> list[str]:
        """Remove exact duplicates after normalization."""
        seen: set[str] = set()
        out: list[str] = []
        for name in roster:
            key = self._normalize_name(name)
            if key and key not in seen:
                seen.add(key)
                out.append(name.strip())
        return out

    def _resolve_batch(self, batch: list[str]) -> dict[str, list[str]]:
        """Resolve a small batch of elements into canonical groups."""
        prompt = (
            "You are a literary analyst. Below is a list of described elements from a novel.\n"
            "Some entries refer to the SAME thing (e.g., 'the complex' and 'Lunar Authority Complex').\n"
            "Group them by identity. For each group, pick the most specific name as 'canonical'.\n\n"
            "CRITICAL: Be EXTREMELY CONSERVATIVE. Only merge names that are OBVIOUSLY the exact same entity.\n"
            "If two names might refer to different things, keep them as separate groups with no aliases.\n"
            "Do NOT merge: distinct locations, different objects, different vehicle types, or different groups.\n"
            "Keep separate: 'prison cell' vs 'control room', 'catapult' vs 'barge', 'guards' vs 'soldiers'.\n"
            "Do NOT group broad categories together.\n\n"
            "Return ONLY a JSON object in this exact format (no markdown, no extra text):\n"
            '{"groups": [{"canonical": "Lunar Authority Complex", "aliases": ["the complex", "Authority HQ"]}]}\n\n'
            "ELEMENTS:\n"
            + "\n".join(f"- {name}" for name in batch)
        )
        raw = self.llm_discover.chat([{"role": "user", "content": prompt}])
        alias_map: dict[str, list[str]] = {}
        try:
            cleaned = _clean_json(raw)
            data = json.loads(cleaned)
            groups = []
            if isinstance(data, dict) and "groups" in data:
                groups = data["groups"]
            elif isinstance(data, list):
                groups = data
            for group in groups:
                if not isinstance(group, dict):
                    continue
                canonical = str(group.get("canonical", "")).strip()
                aliases = [str(a).strip() for a in group.get("aliases", []) if str(a).strip()]
                if canonical:
                    alias_map[canonical] = aliases
        except Exception as exc:
            print(f"    Batch resolve failed ({exc}), treating items as unique", flush=True)
            for name in batch:
                alias_map[name.strip()] = []
        return alias_map

    def _node_resolve(self, state: GraphState) -> GraphState:
        roster: list[str] = state["roster"]
        total = len(roster)
        print(f"[3/6] RESOLVE — Grouping {total} elements by identity (using {self.settings.discovery_model_name})", flush=True)

        # Step 1: simple deduplication
        deduped = self._dedupe_roster(roster)
        print(f"[3/6] RESOLVE — Deduped to {len(deduped)} unique names", flush=True)

        # Step 2: batch resolve to avoid overwhelming the LLM
        batch_size = 50
        all_aliases: dict[str, list[str]] = {}
        for start in range(0, len(deduped), batch_size):
            batch = deduped[start:start + batch_size]
            batch_result = self._resolve_batch(batch)
            for canonical, aliases in batch_result.items():
                key = canonical.lower()
                if key not in {k.lower() for k in all_aliases}:
                    all_aliases[canonical] = aliases

        print(f"[3/6] RESOLVE — Resolved into {len(all_aliases)} canonical elements ✓", flush=True)
        state["alias_map"] = all_aliases
        return state

    # -- Node: map ----------------------------------------------------------

    def _node_map(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        alias_map: dict[str, list[str]] = state.get("alias_map", {})
        element_map: dict[str, list[int]] = {}
        total = len(alias_map)
        print(f"[4/6] MAP — Mapping {total} canonical elements to chunks", flush=True)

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

            element_map[canonical] = sorted(indices)
            print(f"[4/6] MAP — {i}/{total} '{canonical}' (aliases: {len(aliases)}) → {len(indices)} chunks", flush=True)

        print(f"[4/6] MAP — All {total} elements mapped ✓", flush=True)
        state["element_map"] = element_map
        return state

    # -- Node: profile ------------------------------------------------------

    def _node_profile(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        element_map: dict[str, list[int]] = state["element_map"]
        schema = ElementList.model_json_schema()
        chunk_by_index = {c.index: c for c in chunks}

        total = len(element_map)
        print(f"[5/6] PROFILE — Profiling {total} elements (using {self.settings.profile_model_name})", flush=True)

        profiles: list[SceneElement] = []
        completed = 0

        with ThreadPoolExecutor(max_workers=self.profile_workers) as executor:
            future_to_name = {
                executor.submit(
                    self._profile_element, name, indices, chunk_by_index, schema
                ): name
                for name, indices in element_map.items()
            }
            for future in as_completed(future_to_name):
                completed += 1
                name = future_to_name[future]
                try:
                    element = future.result()
                    if element:
                        profiles.append(element)
                        print(f"[5/6] PROFILE — {completed}/{total} '{element.name}' done ✓", flush=True)
                    else:
                        print(f"[5/6] PROFILE — {completed}/{total} '{name}' failed (no data)", flush=True)
                except Exception as exc:
                    print(f"[5/6] PROFILE — {completed}/{total} '{name}' failed ({exc})", flush=True)

        print(f"[5/6] PROFILE — {len(profiles)}/{total} elements profiled ✓", flush=True)
        state["profiles"] = profiles
        return state

    def _profile_element(
        self,
        name: str,
        indices: list[int],
        chunk_by_index: dict[int, Chunk],
        schema: dict[str, Any],
    ) -> SceneElement | None:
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
            return SceneElement(name=name, category="unknown", description="No relevant passages found.")

        json_prompt = (
            f"You are a literary analyst. Extract a complete visual profile for the element '{name}' "
            "from the provided passages. Gather all details necessary for visual scene generation.\n\n"
            "Categorize as one of: location, object, vehicle, structure, group, atmosphere, lighting, time_period.\n"
            "Include: description, visual appearance, lighting, mood, time period, associated characters, "
            "and a ready-to-use image generation prompt. Infer reasonable details from context.\n\n"
            "Return ONLY valid JSON matching this schema (no markdown, no extra text):\n"
            f"{json.dumps(schema, indent=2)}\n\n"
            f"PASSAGES:\n{passages}"
        )
        for attempt in range(2):
            raw = self.llm_profile.chat([{"role": "user", "content": json_prompt}])
            try:
                cleaned = _clean_json(raw)
                data = json.loads(cleaned)
                if isinstance(data, dict) and "elements" in data and isinstance(data["elements"], list):
                    elements = [_parse_single_element(item) for item in data["elements"]]
                    elements = [e for e in elements if e is not None]
                    if elements:
                        el = elements[0]
                        el.name = name
                        return el
                single = _parse_single_element(data)
                if single:
                    single.name = name
                    return single
            except Exception:
                if attempt == 0:
                    print(f"    '{name}' JSON parse failed, retrying...", flush=True)
                    continue
                else:
                    print(f"    '{name}' JSON retry failed, falling back to plain text", flush=True)

        fallback_prompt = (
            f"You are a literary analyst. Extract visual details for the element '{name}' "
            "from the provided passages.\n\n"
            "Return ONLY a plain text profile using these exact section headers (no markdown, no JSON):\n\n"
            "CATEGORY:\n"
            "DESCRIPTION:\n"
            "VISUAL_APPEARANCE:\n"
            "LIGHTING:\n"
            "MOOD:\n"
            "TIME_PERIOD:\n"
            "ASSOCIATED_CHARACTERS:\n"
            "IMAGE_PROMPT:\n\n"
            f"PASSAGES:\n{passages}"
        )
        raw = self.llm_profile.chat([{"role": "user", "content": fallback_prompt}])
        element = self._parse_plaintext_element(name, raw)
        if element:
            return element
        print(f"    '{name}' fallback also failed. Raw snippet: {raw[:200]!r}", flush=True)
        return None

    def _parse_plaintext_element(self, name: str, raw: str) -> SceneElement | None:
        """Parse a structured plain text profile into SceneElement."""
        element = SceneElement(name=name, category="unknown", description="")
        sections: dict[str, str] = {}
        current_header = ""
        current_body: list[str] = []

        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.upper().rstrip(":") in {
                "CATEGORY", "DESCRIPTION", "VISUAL_APPEARANCE", "LIGHTING",
                "MOOD", "TIME_PERIOD", "ASSOCIATED_CHARACTERS", "IMAGE_PROMPT", "NOTES"
            }:
                if current_header:
                    sections[current_header] = "\n".join(current_body).strip()
                current_header = stripped.upper().rstrip(":")
                current_body = []
            else:
                current_body.append(line)
        if current_header:
            sections[current_header] = "\n".join(current_body).strip()

        if "CATEGORY" in sections:
            element.category = sections["CATEGORY"]
        if "DESCRIPTION" in sections:
            element.description = sections["DESCRIPTION"]
        if "VISUAL_APPEARANCE" in sections:
            element.visual_appearance = sections["VISUAL_APPEARANCE"]
        if "LIGHTING" in sections:
            element.lighting = sections["LIGHTING"]
        if "MOOD" in sections:
            element.mood = sections["MOOD"]
        if "TIME_PERIOD" in sections:
            element.time_period = sections["TIME_PERIOD"]
        if "ASSOCIATED_CHARACTERS" in sections:
            element.associated_characters = [c.strip() for c in sections["ASSOCIATED_CHARACTERS"].split(",") if c.strip()]
        if "IMAGE_PROMPT" in sections:
            element.image_generation_prompt = sections["IMAGE_PROMPT"]
        if "NOTES" in sections:
            element.notes = sections["NOTES"]

        if element.description or element.visual_appearance or element.image_generation_prompt:
            return element
        return None

    # -- Node: consolidate --------------------------------------------------

    def _node_consolidate(self, state: GraphState) -> GraphState:
        profiles: list[SceneElement] = state["profiles"]
        total = len(profiles)
        print(f"[6/6] CONSOLIDATE — Merging {total} profiles into unique elements...", flush=True)

        by_name: dict[str, SceneElement] = {}
        for element in profiles:
            key = element.name.lower().strip()
            if key in by_name:
                existing = by_name[key]
                existing.associated_characters = list(
                    set(existing.associated_characters + element.associated_characters)
                )
                if element.notes and existing.notes and element.notes not in existing.notes:
                    existing.notes += " " + element.notes
            else:
                by_name[key] = element

        state["profiles"] = list(by_name.values())
        print(f"[6/6] CONSOLIDATE — {len(state['profiles'])} unique elements ✓", flush=True)
        return state

    # -- Public API ---------------------------------------------------------

    def extract_from_text(self, text: str) -> list[SceneElement]:
        graph = self._build_graph()
        state = GraphState(
            text=text,
            chunks=[],
            collection_name="",
            roster=[],
            alias_map={},
            element_map={},
            profiles=[],
        )
        final_state = graph.invoke(state)
        return final_state["profiles"]

    def extract_from_file(self, path: str | Path) -> list[SceneElement]:
        text = Path(path).read_text(encoding="utf-8")
        return self.extract_from_text(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python elements.py <path-to-text-file>")
        raise SystemExit(1)

    extractor = SceneExtractionGraph()
    elements = extractor.extract_from_file(sys.argv[1])
    for element in elements:
        print(element.model_dump_json(indent=2))
