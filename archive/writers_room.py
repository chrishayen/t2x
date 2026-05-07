import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from config import Settings


# ---------------------------------------------------------------------------
# LLM client wrapper
# ---------------------------------------------------------------------------

class LLMClient:
    def __init__(self, settings: Settings, model_name: str | None = None) -> None:
        self.settings = settings
        self.model_name = model_name or settings.model_name
        self.client = OpenAI(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
        )

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.7) -> str:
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
# Role prompts
# ---------------------------------------------------------------------------

ROLE_DIRECTOR = """You are the DIRECTOR of a major film adaptation.

Read the entire novel below. Then write a 600-800 word CREATIVE DIRECTIVE covering:
- Overall visual tone and cinematic style (e.g., noir, epic, intimate)
- Key thematic through-lines and how they translate visually
- Pacing philosophy: where to linger, where to move fast
- Shot vocabulary for the film (what kinds of shots define this movie?)
- Emotional arc: how the audience should feel at each act turn
- Any scenes that must be expanded, compressed, or reimagined for the screen
- Casting vibe: what kinds of actors fit the leads (not names, but types)

Be specific and opinionated. This is YOUR vision."""

ROLE_SCREENWRITER = """You are the SCREENWRITER adapting this novel.

Read the entire novel below. Then write a 600-800 word STRUCTURAL DIRECTIVE covering:
- Act breaks: where Act 1 ends, where the midpoint lands, where Act 2 ends
- Scene inventory: the 8-12 essential scenes that MUST be in the screenplay
- Dialogue strategy: which characters get the best lines, what speech patterns define them
- Subtext notes: what characters are really saying vs. what they appear to be saying
- Compression plan: which subplots or characters can be cut or merged
- Opening image and closing image: what do we see first and last?
- Any structural problems in the source material and how to fix them

Be practical. This directive will become the blueprint for the actual script."""

ROLE_PRODUCTION_DESIGNER = """You are the PRODUCTION DESIGNER for this film adaptation.

Read the entire novel below. Then write a 600-800 word DESIGN DIRECTIVE covering:
- The visual world: technology level, architecture, costumes, props
- Color palette: dominant colors for Luna, Earth, Authority, rebellion
- Key sets that need to be built vs. locations that can be found
- Costume philosophy for each major character
- Props with story significance (objects that carry emotional weight)
- The passage of time: how does the world change from opening to closing?
- One iconic image that encapsulates the whole film

Be visual and specific. A production designer should be able to start sketching from this."""

ROLE_CINEMATOGRAPHER = """You are the DIRECTOR OF PHOTOGRAPHY (Cinematographer) for this film.

Read the entire novel below. Then write a 600-800 word VISUAL DIRECTIVE covering:
- Lighting approach: sources, color temperature, contrast ratio by location type
- Camera movement philosophy: when is the camera static, when does it move, how?
- Lens and format choices: wide vs. telephoto, anamorphic vs. spherical
- Visual motifs that recur (e.g., reflections, frames within frames, Dutch angles)
- How Luna's harsh environment is photographed vs. Earth's softer look
- The role of darkness, shadow, and negative space
- One signature shot that only this cinematographer would think of

Be technical but poetic. This is the look of the film."""

ROLE_PRODUCER = """You are the PRODUCER of this film adaptation.

Read the entire novel below. Then write a 600-800 word PRODUCTION DIRECTIVE covering:
- Target runtime and why (e.g., 120 min for epic, 90 min for tight thriller)
- Budget tier: indie, mid-budget, or blockbuster? What drives the cost?
- Practical constraints: which scenes are cheap, which are expensive, which are impossible?
- Casting strategy: star-driven vs. ensemble vs. unknowns
- Single biggest production challenge and how to solve it
- Marketing hook: the one-line pitch that sells tickets
- One thing from the novel that MUST be preserved at all costs
- One thing from the novel that can and should be cut

Be ruthless and pragmatic. You are the one who has to get this made."""

ROLES = {
    "director": ROLE_DIRECTOR,
    "screenwriter": ROLE_SCREENWRITER,
    "production_designer": ROLE_PRODUCTION_DESIGNER,
    "cinematographer": ROLE_CINEMATOGRAPHER,
    "producer": ROLE_PRODUCER,
}


# ---------------------------------------------------------------------------
# Round 1: Creative briefs (parallel)
# ---------------------------------------------------------------------------

def run_creative_brief(llm: LLMClient, role_name: str, role_prompt: str, novel_text: str) -> str:
    print(f"[ROUND 1] {role_name.upper()} is reading the novel...", flush=True)
    prompt = f"{role_prompt}\n\n=== FULL NOVEL ===\n{novel_text}\n=== END NOVEL ==="
    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.7)
    print(f"[ROUND 1] {role_name.upper()} creative brief complete ✓", flush=True)
    return response


# ---------------------------------------------------------------------------
# Round 2: Consensus facilitation
# ---------------------------------------------------------------------------

def run_consensus(llm: LLMClient, briefs: dict[str, str], novel_text: str) -> str:
    print("[ROUND 2] SHOWRUNNER synthesizing consensus...", flush=True)

    briefs_text = "\n\n".join(
        f"--- {name.upper()} BRIEF ---\n{text}" for name, text in briefs.items()
    )

    prompt = (
        "You are the SHOWRUNNER of this film. You have received creative briefs from your Director, "
        "Screenwriter, Production Designer, Cinematographer, and Producer.\n\n"
        "Your job:\n"
        "1. Read all 5 briefs below.\n"
        "2. Identify points of agreement (these become the foundation).\n"
        "3. Identify conflicts or contradictions between briefs.\n"
        "4. Resolve each conflict with a clear decision — explain WHY you chose that direction.\n"
        "5. Write a unified CONSENSUS DIRECTIVE (800-1200 words) that all departments will follow.\n\n"
        "The consensus directive must cover:\n"
        "- Unified visual tone and style\n"
        "- Act structure and pacing\n"
        "- Design and cinematography rules\n"
        "- Production priorities and constraints\n"
        "- A list of 10-15 scenes the film MUST include, with 1-sentence descriptions\n\n"
        f"{briefs_text}\n\n"
        "=== FULL NOVEL (for reference) ===\n"
        f"{novel_text[:50000]}\n"
        "[...novel continues...]\n=== END NOVEL ==="
    )

    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.5)
    print("[ROUND 2] Consensus directive complete ✓", flush=True)
    return response


# ---------------------------------------------------------------------------
# Round 3: Screenplay draft
# ---------------------------------------------------------------------------

def run_screenplay(llm: LLMClient, consensus: str, novel_text: str) -> str:
    print("[ROUND 3] LEAD SCREENWRITER writing the screenplay...", flush=True)

    prompt = (
        "You are the LEAD SCREENWRITER. You have the CONSENSUS DIRECTIVE from the showrunner. "
        "You have read the full novel.\n\n"
        "Write a complete screenplay in STANDARD SCREENPLAY FORMAT.\n\n"
        "RULES:\n"
        "- Use proper formatting: INT./EXT., location, time of day on their own line.\n"
        "- Character names in ALL CAPS when they first speak.\n"
        "- Parentheticals for delivery notes: (quietly), (beat), etc.\n"
        "- Action descriptions in present tense.\n"
        "- Dialogue blocks: CHARACTER NAME centered, dialogue indented below.\n"
        "- Include transitions: CUT TO:, FADE IN:, FADE OUT., DISSOLVE TO:\n"
        "- Write approximately 40-60 scenes covering the full narrative arc.\n"
        "- Do NOT include scene numbers — this is a draft.\n"
        "- Do NOT use markdown, JSON, or any other format. Plain text screenplay only.\n\n"
        "=== CONSENSUS DIRECTIVE ===\n"
        f"{consensus}\n\n"
        "=== FULL NOVEL ===\n"
        f"{novel_text}\n\n"
        "=== END NOVEL ===\n\n"
        "Now write the screenplay. Begin with FADE IN:."
    )

    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.8)
    print("[ROUND 3] Screenplay draft complete ✓", flush=True)
    return response


# ---------------------------------------------------------------------------
# Round 4: Polish (optional)
# ---------------------------------------------------------------------------

def run_polish(llm: LLMClient, screenplay: str, consensus: str) -> str:
    print("[ROUND 4] DIRECTOR reviewing and polishing...", flush=True)

    prompt = (
        "You are the DIRECTOR doing a final pass on the screenplay draft.\n\n"
        "Review the draft below against the consensus directive.\n"
        "Make ONLY these kinds of changes:\n"
        "- Add specific camera directions where they strengthen a moment\n"
        "- Tighten dialogue — cut redundant lines, sharpen subtext\n"
        "- Add (beat) or (pause) where actors need a moment\n"
        "- Ensure the opening and closing images match the consensus vision\n"
        "- Fix any formatting inconsistencies\n\n"
        "Do NOT rewrite whole scenes. Do NOT change the structure. "
        "This is a polish pass, not a rewrite.\n\n"
        "Return the FULL polished screenplay.\n\n"
        "=== CONSENSUS DIRECTIVE ===\n"
        f"{consensus[:3000]}\n\n"
        "=== SCREENPLAY DRAFT ===\n"
        f"{screenplay}\n\n"
        "=== END ==="
    )

    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.4)
    print("[ROUND 4] Polish pass complete ✓", flush=True)
    return response


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_writers_room(novel_path: str, output_path: str, settings: Settings | None = None) -> str:
    settings = settings or Settings()
    llm = LLMClient(settings)

    print("=" * 60, flush=True)
    print("WRITERS' ROOM — Multi-Agent Screenplay Production", flush=True)
    print("=" * 60, flush=True)

    # Load production bible (condensed scene breakdown)
    bible_text = Path(novel_path).read_text(encoding="utf-8")
    print(f"Production bible loaded: {len(bible_text):,} characters (~{len(bible_text.split()):,} words)", flush=True)

    # --- Round 1: Creative briefs (parallel) ---
    print("\n--- ROUND 1: Creative Briefs (5 parallel agents) ---", flush=True)
    briefs: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_role = {
            executor.submit(run_creative_brief, llm, role_name, role_prompt, bible_text): role_name
            for role_name, role_prompt in ROLES.items()
        }
        for future in as_completed(future_to_role):
            role_name = future_to_role[future]
            try:
                briefs[role_name] = future.result()
            except Exception as exc:
                print(f"[ROUND 1] {role_name.upper()} FAILED: {exc}", flush=True)
                briefs[role_name] = f"[ERROR: {exc}]"

    # Save briefs
    briefs_path = Path(output_path).with_suffix(".briefs.json")
    briefs_path.write_text(json.dumps(briefs, indent=2), encoding="utf-8")
    print(f"\nCreative briefs saved to: {briefs_path}", flush=True)

    # --- Round 2: Consensus ---
    print("\n--- ROUND 2: Consensus ---", flush=True)
    consensus = run_consensus(llm, briefs, bible_text)

    consensus_path = Path(output_path).with_suffix(".consensus.txt")
    consensus_path.write_text(consensus, encoding="utf-8")
    print(f"Consensus directive saved to: {consensus_path}", flush=True)

    # --- Round 3: Screenplay ---
    print("\n--- ROUND 3: Screenplay Draft ---", flush=True)
    screenplay = run_screenplay(llm, consensus, bible_text)

    draft_path = Path(output_path).with_suffix(".draft.txt")
    draft_path.write_text(screenplay, encoding="utf-8")
    print(f"Screenplay draft saved to: {draft_path}", flush=True)

    # --- Round 4: Polish ---
    print("\n--- ROUND 4: Polish Pass ---", flush=True)
    polished = run_polish(llm, screenplay, consensus)

    Path(output_path).write_text(polished, encoding="utf-8")
    print(f"\nFinal screenplay saved to: {output_path}", flush=True)
    print(f"Total length: {len(polished):,} characters", flush=True)

    return polished


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python writers_room.py <path-to-text-file> [output-path]")
        raise SystemExit(1)

    novel_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "screenplay_final.txt"
    run_writers_room(novel_path, output_path)
