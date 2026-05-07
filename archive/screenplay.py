import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from config import Settings


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class Scene(BaseModel):
    """A single cinematic scene from a novel, described for movie production."""

    scene_number: int = Field(description="Sequential scene number in the screenplay")
    setting: str = Field(
        description="INT or EXT — interior or exterior location"
    )
    location: str = Field(description="Specific location where the scene takes place")
    time_of_day: str = Field(
        description="Time of day (DAWN, DAY, NIGHT, etc.)"
    )
    characters_present: list[str] = Field(
        default_factory=list,
        description="Named characters who appear in this scene",
    )
    brief_summary: str = Field(
        description="1-2 sentence summary of what happens in this scene"
    )
    cinematic_description: str = Field(
        description="Visual description with camera angles, shots, and blocking"
    )
    key_beats: list[str] = Field(
        default_factory=list,
        description="Action beats that drive the scene forward",
    )
    dialogue_highlights: list[str] = Field(
        default_factory=list,
        description="Key spoken lines that reveal character or advance plot",
    )
    props_and_elements: list[str] = Field(
        default_factory=list,
        description="Objects, set pieces, and visual elements needed",
    )
    lighting_mood: str = Field(
        description="Lighting conditions and atmospheric mood"
    )
    estimated_duration_seconds: int = Field(
        default=0,
        description="Approximate screen time in seconds",
    )
    narrative_purpose: str = Field(
        description="Why this scene exists — setup, payoff, character moment, etc."
    )
    transition_notes: str = Field(
        description="How the scene enters and exits — cuts, dissolves, match cuts, etc."
    )
    image_generation_prompt: str | None = Field(
        None,
        description="A detailed visual prompt for generating a key frame from this scene",
    )
    notes: str | None = Field(
        None, description="Additional production notes"
    )


class SceneBoundary(BaseModel):
    """Result of boundary detection between two adjacent chunks."""

    boundary_index: int = Field(
        default=-1,
        description="The chunk index this boundary corresponds to",
    )
    transition_type: str = Field(
        description="One of: continue, scene_break, chapter_break"
    )
    new_location: str | None = Field(
        None, description="If break, the new location"
    )
    new_time: str | None = Field(
        None, description="If break, the new time of day"
    )
    characters_entering: list[str] = Field(
        default_factory=list,
        description="Characters entering at this boundary"
    )
    confidence: str = Field(
        default="medium",
        description="high, medium, or low confidence in this boundary"
    )


class BoundaryList(BaseModel):
    boundaries: list[SceneBoundary] = Field(default_factory=list)


class SceneList(BaseModel):
    scenes: list[Scene] = Field(default_factory=list)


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


def _parse_scene_list_json(raw: str) -> list[Scene]:
    cleaned = _clean_json(raw)
    data = json.loads(cleaned)
    parsed = SceneList.model_validate(data)
    return parsed.scenes


def _parse_single_scene(data: dict) -> Scene | None:
    try:
        return Scene.model_validate(data)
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
    boundaries: list[SceneBoundary]
    scene_segments: list[dict[str, Any]]
    profiles: list[Scene]


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

class ScreenplayExtractionGraph:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.llm_profile = LLMClient(self.settings, model_name=self.settings.profile_model_name)
        self.llm_discover = LLMClient(self.settings, model_name=self.settings.discovery_model_name)
        self.discover_workers = self.settings.discovery_concurrency or self.settings.default_concurrency
        self.profile_workers = self.settings.profile_concurrency or self.settings.default_concurrency

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(GraphState)
        builder.add_node("chunk", self._node_chunk)
        builder.add_node("boundary", self._node_boundary)
        builder.add_node("assemble", self._node_assemble)
        builder.add_node("profile", self._node_profile)
        builder.add_node("consolidate", self._node_consolidate)

        builder.set_entry_point("chunk")
        builder.add_edge("chunk", "boundary")
        builder.add_edge("boundary", "assemble")
        builder.add_edge("assemble", "profile")
        builder.add_edge("profile", "consolidate")
        builder.add_edge("consolidate", END)

        return builder.compile()

    # -- Node: chunk --------------------------------------------------------

    def _node_chunk(self, state: GraphState) -> GraphState:
        text = state["text"]
        chunks = _chunk_text(text, chunk_size=3000, overlap=200)
        total = len(chunks)
        print(f"[1/5] CHUNK — Split text into {total} chunks", flush=True)


        state["chunks"] = chunks
        return state

    # -- Node: boundary (multi-agent debate) -------------------------------

    def _node_boundary(self, state: GraphState) -> GraphState:
        from boundary_debate import run_boundary_debate

        chunks: list[Chunk] = state["chunks"]
        total = len(chunks)
        print(
            f"[2/5] BOUNDARY — Delegating to multi-agent debate "
            f"({self.settings.num_boundary_analysts} analysts, "
            f"max {self.settings.max_debate_rounds} rounds)",
            flush=True,
        )

        boundaries = run_boundary_debate(chunks, self.llm_discover, self.settings)

        break_count = sum(1 for b in boundaries if b.transition_type != "continue")
        print(
            f"[2/5] BOUNDARY — Debate complete: {break_count} scene/chapter breaks ✓",
            flush=True,
        )
        state["boundaries"] = boundaries
        return state

    # -- Node: assemble -----------------------------------------------------

    def _node_assemble(self, state: GraphState) -> GraphState:
        chunks: list[Chunk] = state["chunks"]
        boundaries: list[SceneBoundary] = state["boundaries"]
        total_chunks = len(chunks)

        print(f"[3/5] ASSEMBLE — Grouping {total_chunks} chunks into scenes", flush=True)

        scene_segments: list[dict[str, Any]] = []
        current_scene_start = 0
        current_scene_boundary = boundaries[0] if boundaries else SceneBoundary(transition_type="scene_break")

        for i in range(1, total_chunks):
            if boundaries[i].transition_type != "continue":
                # End current scene at i-1, start new scene at i
                segment_text = "\n\n".join(chunks[j].text for j in range(current_scene_start, i))
                scene_segments.append({
                    "start_chunk": current_scene_start,
                    "end_chunk": i - 1,
                    "text": segment_text,
                    "boundary": current_scene_boundary,
                })
                current_scene_start = i
                current_scene_boundary = boundaries[i]

        # Don't forget the last scene
        segment_text = "\n\n".join(chunks[j].text for j in range(current_scene_start, total_chunks))
        scene_segments.append({
            "start_chunk": current_scene_start,
            "end_chunk": total_chunks - 1,
            "text": segment_text,
            "boundary": current_scene_boundary,
        })

        print(f"[3/5] ASSEMBLE — Assembled {len(scene_segments)} scene segments ✓", flush=True)
        state["scene_segments"] = scene_segments
        return state

    # -- Node: profile ------------------------------------------------------

    def _node_profile(self, state: GraphState) -> GraphState:
        scene_segments: list[dict[str, Any]] = state["scene_segments"]
        schema = SceneList.model_json_schema()

        total = len(scene_segments)
        print(f"[4/5] PROFILE — Profiling {total} scenes (using {self.settings.profile_model_name})", flush=True)

        profiles: list[Scene] = []
        completed = 0

        with ThreadPoolExecutor(max_workers=self.profile_workers) as executor:
            future_to_idx = {
                executor.submit(self._profile_scene, seg, schema, i + 1): i
                for i, seg in enumerate(scene_segments)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                completed += 1
                try:
                    scene = future.result()
                    if scene:
                        profiles.append(scene)
                        print(f"[4/5] PROFILE — {completed}/{total} scene {scene.scene_number} '{scene.location}' done ✓", flush=True)
                    else:
                        print(f"[4/5] PROFILE — {completed}/{total} scene {idx + 1} failed (no data)", flush=True)
                except Exception as exc:
                    print(f"[4/5] PROFILE — {completed}/{total} scene {idx + 1} failed ({exc})", flush=True)

        print(f"[4/5] PROFILE — {len(profiles)}/{total} scenes profiled ✓", flush=True)
        state["profiles"] = profiles
        return state

    def _profile_scene(
        self,
        segment: dict[str, Any],
        schema: dict[str, Any],
        scene_number: int,
    ) -> Scene | None:
        text = segment["text"]
        boundary = segment["boundary"]

        # Truncate if too long
        max_ctx = 30000
        if len(text) > max_ctx:
            text = text[:max_ctx] + "\n\n[...text truncated...]"

        # Use boundary hints as defaults
        default_location = boundary.new_location or "Unknown"
        default_time = boundary.new_time or "Unknown"

        json_prompt = (
            f"You are a screenwriter adapting a novel into a screenplay. Extract a detailed scene profile for SCENE {scene_number}.\n\n"
            "Describe the scene as if you were producing a movie — include camera directions, lighting, blocking, and visual details.\n\n"
            "CRITICAL: Be concise but vivid. Focus on what would appear ON SCREEN.\n"
            "- If dialogue is present, include the most impactful 2-4 lines as highlights.\n"
            "- Estimate duration based on amount of action and dialogue (typical scene: 30-180 seconds).\n"
            "- Identify the narrative purpose: setup, payoff, character development, exposition, action, transition, etc.\n"
            "- Describe how the scene enters and exits (hard cut, dissolve, match cut, etc.).\n\n"
            f"DEFAULT LOCATION (if not clear from text): {default_location}\n"
            f"DEFAULT TIME (if not clear from text): {default_time}\n\n"
            "Return ONLY valid JSON matching this schema (no markdown, no extra text):\n"
            f"{json.dumps(schema, indent=2)}\n\n"
            f"PASSAGE:\n{text}"
        )

        for attempt in range(2):
            raw = self.llm_profile.chat([{"role": "user", "content": json_prompt}])
            try:
                cleaned = _clean_json(raw)
                data = json.loads(cleaned)
                if isinstance(data, dict) and "scenes" in data and isinstance(data["scenes"], list):
                    scenes = [_parse_single_scene(item) for item in data["scenes"]]
                    scenes = [s for s in scenes if s is not None]
                    if scenes:
                        scene = scenes[0]
                        scene.scene_number = scene_number
                        return scene
                single = _parse_single_scene(data)
                if single:
                    single.scene_number = scene_number
                    return single
            except Exception:
                if attempt == 0:
                    print(f"    Scene {scene_number} JSON parse failed, retrying...", flush=True)
                    continue
                else:
                    print(f"    Scene {scene_number} JSON retry failed, falling back to plain text", flush=True)

        # Fallback: plain text extraction
        fallback_prompt = (
            f"You are a screenwriter. Extract a scene profile for SCENE {scene_number} from the passage below.\n\n"
            "Return ONLY a plain text profile using these exact section headers (no markdown, no JSON):\n\n"
            "SETTING:\n"
            "LOCATION:\n"
            "TIME_OF_DAY:\n"
            "CHARACTERS_PRESENT:\n"
            "BRIEF_SUMMARY:\n"
            "CINEMATIC_DESCRIPTION:\n"
            "KEY_BEATS:\n"
            "DIALOGUE_HIGHLIGHTS:\n"
            "PROPS_AND_ELEMENTS:\n"
            "LIGHTING_MOOD:\n"
            "ESTIMATED_DURATION_SECONDS:\n"
            "NARRATIVE_PURPOSE:\n"
            "TRANSITION_NOTES:\n"
            "IMAGE_PROMPT:\n\n"
            f"PASSAGE:\n{text}"
        )
        raw = self.llm_profile.chat([{"role": "user", "content": fallback_prompt}])
        scene = self._parse_plaintext_scene(scene_number, raw)
        if scene:
            return scene
        print(f"    Scene {scene_number} fallback also failed. Raw snippet: {raw[:200]!r}", flush=True)
        return None

    def _parse_plaintext_scene(self, scene_number: int, raw: str) -> Scene | None:
        """Parse a structured plain text profile into Scene."""
        scene = Scene(
            scene_number=scene_number,
            setting="INT",
            location="Unknown",
            time_of_day="DAY",
            brief_summary="",
            cinematic_description="",
            lighting_mood="",
            narrative_purpose="",
            transition_notes="",
        )
        sections: dict[str, str] = {}
        current_header = ""
        current_body: list[str] = []

        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.upper().rstrip(":") in {
                "SETTING", "LOCATION", "TIME_OF_DAY", "CHARACTERS_PRESENT",
                "BRIEF_SUMMARY", "CINEMATIC_DESCRIPTION", "KEY_BEATS",
                "DIALOGUE_HIGHLIGHTS", "PROPS_AND_ELEMENTS", "LIGHTING_MOOD",
                "ESTIMATED_DURATION_SECONDS", "NARRATIVE_PURPOSE",
                "TRANSITION_NOTES", "IMAGE_PROMPT", "NOTES",
            }:
                if current_header:
                    sections[current_header] = "\n".join(current_body).strip()
                current_header = stripped.upper().rstrip(":")
                current_body = []
            else:
                current_body.append(line)
        if current_header:
            sections[current_header] = "\n".join(current_body).strip()

        if "SETTING" in sections:
            scene.setting = sections["SETTING"]
        if "LOCATION" in sections:
            scene.location = sections["LOCATION"]
        if "TIME_OF_DAY" in sections:
            scene.time_of_day = sections["TIME_OF_DAY"]
        if "CHARACTERS_PRESENT" in sections:
            scene.characters_present = [c.strip() for c in sections["CHARACTERS_PRESENT"].split(",") if c.strip()]
        if "BRIEF_SUMMARY" in sections:
            scene.brief_summary = sections["BRIEF_SUMMARY"]
        if "CINEMATIC_DESCRIPTION" in sections:
            scene.cinematic_description = sections["CINEMATIC_DESCRIPTION"]
        if "KEY_BEATS" in sections:
            scene.key_beats = [b.strip("-\u2022* ") for b in sections["KEY_BEATS"].splitlines() if b.strip()]
        if "DIALOGUE_HIGHLIGHTS" in sections:
            scene.dialogue_highlights = [d.strip("-\u2022* ").strip('"') for d in sections["DIALOGUE_HIGHLIGHTS"].splitlines() if d.strip()]
        if "PROPS_AND_ELEMENTS" in sections:
            scene.props_and_elements = [p.strip("-\u2022* ") for p in sections["PROPS_AND_ELEMENTS"].splitlines() if p.strip()]
        if "LIGHTING_MOOD" in sections:
            scene.lighting_mood = sections["LIGHTING_MOOD"]
        if "ESTIMATED_DURATION_SECONDS" in sections:
            try:
                scene.estimated_duration_seconds = int("".join(c for c in sections["ESTIMATED_DURATION_SECONDS"] if c.isdigit()))
            except ValueError:
                scene.estimated_duration_seconds = 60
        if "NARRATIVE_PURPOSE" in sections:
            scene.narrative_purpose = sections["NARRATIVE_PURPOSE"]
        if "TRANSITION_NOTES" in sections:
            scene.transition_notes = sections["TRANSITION_NOTES"]
        if "IMAGE_PROMPT" in sections:
            scene.image_generation_prompt = sections["IMAGE_PROMPT"]
        if "NOTES" in sections:
            scene.notes = sections["NOTES"]

        if scene.brief_summary or scene.cinematic_description:
            return scene
        return None

    # -- Node: consolidate --------------------------------------------------

    def _node_consolidate(self, state: GraphState) -> GraphState:
        profiles: list[Scene] = state["profiles"]
        total = len(profiles)
        print(f"[5/5] CONSOLIDATE — Ordering and merging {total} scenes...", flush=True)

        # Sort by scene_number (which was assigned during assembly)
        profiles.sort(key=lambda s: s.scene_number)

        # Renumber sequentially
        for i, scene in enumerate(profiles, 1):
            scene.scene_number = i

        # Merge consecutive scenes with identical location + time + characters
        merged: list[Scene] = []
        for scene in profiles:
            if merged:
                prev = merged[-1]
                if (
                    prev.location.lower().strip() == scene.location.lower().strip()
                    and prev.time_of_day.lower().strip() == scene.time_of_day.lower().strip()
                    and set(prev.characters_present) == set(scene.characters_present)
                ):
                    # Merge into previous scene
                    prev.brief_summary += " " + scene.brief_summary
                    prev.cinematic_description += "\n\n" + scene.cinematic_description
                    prev.key_beats.extend(scene.key_beats)
                    prev.dialogue_highlights.extend(scene.dialogue_highlights)
                    prev.props_and_elements = list(set(prev.props_and_elements + scene.props_and_elements))
                    if scene.notes:
                        prev.notes = (prev.notes or "") + " " + scene.notes
                    continue
            merged.append(scene)

        # Renumber after merge
        for i, scene in enumerate(merged, 1):
            scene.scene_number = i

        state["profiles"] = merged
        print(f"[5/5] CONSOLIDATE — {len(merged)} final scenes ✓", flush=True)
        return state

    # -- Public API ---------------------------------------------------------

    def extract_from_text(self, text: str) -> list[Scene]:
        graph = self._build_graph()
        state = GraphState(
            text=text,
            chunks=[],
            collection_name=None,
            boundaries=[],
            scene_segments=[],
            profiles=[],
        )
        final_state = graph.invoke(state)
        return final_state["profiles"]

    def extract_from_file(self, path: str | Path) -> list[Scene]:
        text = Path(path).read_text(encoding="utf-8")
        return self.extract_from_text(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python screenplay.py <path-to-text-file>")
        raise SystemExit(1)

    extractor = ScreenplayExtractionGraph()
    scenes = extractor.extract_from_file(sys.argv[1])
    for scene in scenes:
        print(scene.model_dump_json(indent=2))
