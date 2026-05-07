"""
Multi-agent boundary debate via LangGraph StateGraph.

Multiple analyst LLM calls run in parallel per round.
A consensus node compares proposals, detects disagreements, and either:
  - routes BACK to analysts (with disagreement context) for another round, or
  - routes FORWARD to finalize when converged / max rounds reached.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import Settings
from screenplay import LLMClient, SceneBoundary, _clean_json


# ---------------------------------------------------------------------------
# Debate state
# ---------------------------------------------------------------------------

class DebateState(TypedDict):
    # Input (read-only)
    chunks: list[Any]
    llm: LLMClient
    num_analysts: int
    max_rounds: int

    # Per-round
    proposals: dict[str, list[SceneBoundary]]
    disagreements: list[dict[str, Any]]
    round: int

    # Output
    consensus: list[SceneBoundary]
    __next__: str


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ANALYST_SYSTEM = (
    "You are a film editor analyzing a novel to find scene breaks.\n"
    "A scene break occurs when there is a change in: location, time of day, "
    "or significant time passage.\n"
    "A chapter break is a major division (often marked by a chapter heading).\n"
    "If the text simply continues the same scene, output 'continue'."
)


def _build_analyst_prompt(
    boundaries_to_analyze: list[tuple[int, str, str]],
    disagreements: list[dict[str, Any]] | None,
) -> str:
    parts: list[str] = []

    if disagreements:
        parts.append(
            "⚠ PRIOR ROUND DISAGREEMENTS (other analysts disagreed on these):\n"
        )
        for d in disagreements:
            idx = d["boundary_index"]
            votes = d["votes"]
            parts.append(
                f"  Boundary {idx}: {votes}  ← re-examine carefully\n"
            )
        parts.append("")

    parts.append(
        "Analyze the transition at each listed chunk boundary.\n"
        "Return ONLY a JSON array of boundary objects, one per boundary, "
        "in the same order as listed.\n\n"
        "Each boundary object:\n"
        '{"boundary_index": INT, "transition_type": "continue|scene_break|chapter_break", '
        '"new_location": "string or null", "new_time": "string or null", '
        '"characters_entering": ["Name"], "confidence": "high|medium|low"}\n\n'
    )

    for idx, prev_tail, curr_head in boundaries_to_analyze:
        parts.append(f"--- Boundary at chunk {idx} ---\n")
        parts.append(f"PREVIOUS (end):\n{prev_tail}\n\n")
        parts.append(f"CURRENT (start):\n{curr_head}\n\n")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Analyst worker (runs inside ThreadPoolExecutor)
# ---------------------------------------------------------------------------

def _run_single_analyst(
    analyst_id: int,
    my_indices: list[int],
    chunks: list[Any],
    llm: LLMClient,
    round_num: int,
    disagreements: list[dict[str, Any]] | None,
) -> tuple[str, list[SceneBoundary]]:
    """One analyst analyzing its assigned window of boundaries."""

    boundaries_to_analyze: list[tuple[int, str, str]] = []
    for idx in my_indices:
        prev_text = chunks[idx - 1].text
        curr_text = chunks[idx].text
        prev_tail = prev_text[-1500:] if len(prev_text) > 1500 else prev_text
        curr_head = curr_text[:1500] if len(curr_text) > 1500 else curr_text
        boundaries_to_analyze.append((idx, prev_tail, curr_head))

    prompt = _build_analyst_prompt(boundaries_to_analyze, disagreements)

    raw = llm.chat([
        {"role": "system", "content": ANALYST_SYSTEM},
        {"role": "user", "content": prompt},
    ])

    # Parse
    boundaries: list[SceneBoundary] = []
    try:
        cleaned = _clean_json(raw)
        data = json.loads(cleaned)
        if isinstance(data, list):
            for i, item in enumerate(data):
                try:
                    b = SceneBoundary.model_validate(item)
                    b.boundary_index = my_indices[i] if i < len(my_indices) else -1
                    boundaries.append(b)
                except Exception:
                    b = SceneBoundary(transition_type="continue")
                    b.boundary_index = my_indices[i] if i < len(my_indices) else -1
                    boundaries.append(b)
    except Exception:
        for idx in my_indices:
            b = SceneBoundary(transition_type="continue")
            b.boundary_index = idx
            boundaries.append(b)

    break_count = sum(1 for b in boundaries if b.transition_type != "continue")
    analyst_name = f"analyst_{analyst_id}"
    print(
        f"  [DEBATE R{round_num}] {analyst_name}: "
        f"analyzed {len(boundaries)} boundaries, "
        f"found {break_count} breaks",
        flush=True,
    )

    return (analyst_name, boundaries)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def _run_analysts_node(state: DebateState) -> dict[str, Any]:
    """Run all analysts in parallel via ThreadPoolExecutor, merge proposals.

    Boundaries are split into batches across analysts to fit within context limits.
    """

    chunks = state["chunks"]
    llm = state["llm"]
    round_num = state["round"]
    num_analysts = state["num_analysts"]
    disagreements = state.get("disagreements") or []

    # All boundaries to analyze (indices 1..N-1)
    all_indices = list(range(1, len(chunks)))

    # Split boundaries into batches — each analyst gets a disjoint subset
    batch_size = max(1, len(all_indices) // num_analysts)
    batches: list[list[int]] = []
    for i in range(0, len(all_indices), batch_size):
        batches.append(all_indices[i:i + batch_size])
    # Ensure every boundary is covered by at least one analyst
    if len(batches) < num_analysts:
        # Pad: assign remaining indices to last analyst
        batches[-1].extend([idx for idx in all_indices if idx not in batches[-1]])

    # Run all analysts in parallel
    proposals: dict[str, list[SceneBoundary]] = {}
    with ThreadPoolExecutor(max_workers=num_analysts) as executor:
        futures = {}
        for i, aid in enumerate(range(num_analysts)):
            batch = batches[i % len(batches)]
            fut = executor.submit(
                _run_single_analyst,
                aid, batch, chunks, llm, round_num, disagreements,
            )
            futures[fut] = aid
        for future in as_completed(futures):
            try:
                analyst_name, boundaries = future.result()
                proposals[analyst_name] = boundaries
            except Exception as exc:
                aid = futures[future]
                print(f"  [DEBATE R{round_num}] analyst_{aid} failed: {exc}", flush=True)
                proposals[f"analyst_{aid}"] = []

    # Fill in missing analysts with defaults
    for aid in range(num_analysts):
        key = f"analyst_{aid}"
        if key not in proposals:
            proposals[key] = []

    return {"proposals": proposals}


def _consensus_node(state: DebateState) -> dict[str, Any]:
    """Compare analyst proposals. Route back if disagreements, forward if converged."""

    round_num = state["round"]
    max_rounds = state["max_rounds"]
    proposals = state["proposals"]
    num_analysts = state["num_analysts"]

    # Hard stop at max rounds
    if round_num >= max_rounds:
        consensus = _majority_vote(proposals, num_analysts)
        print(
            f"  [CONSENSUS R{round_num}] MAX ROUNDS — finalizing with majority vote",
            flush=True,
        )
        return {
            "__next__": "finalize",
            "round": round_num + 1,
            "consensus": consensus,
        }

    # Build an index: boundary_index → {analyst: transition_type}
    all_indices: set[int] = set()
    indexed: dict[int, dict[str, str]] = {}

    for name, boundaries in proposals.items():
        for b in boundaries:
            idx = b.boundary_index
            if idx < 0:
                continue
            all_indices.add(idx)
            if idx not in indexed:
                indexed[idx] = {}
            indexed[idx][name] = b.transition_type

    # Find disagreements: indices where not all analysts agree
    disagreements: list[dict[str, Any]] = []
    for idx in sorted(all_indices):
        votes = indexed.get(idx, {})
        if len(votes) < 2:
            continue
        types = set(votes.values())
        if len(types) > 1:
            disagreements.append({
                "boundary_index": idx,
                "votes": {a: t for a, t in votes.items()},
            })

    # Convergence logic: always do at least 2 rounds
    if round_num == 1:
        converge = False
    elif len(disagreements) == 0:
        converge = True
    else:
        converge = False

    if converge:
        consensus = _majority_vote(proposals, num_analysts)
        print(
            f"  [CONSENSUS R{round_num}] CONVERGED — "
            f"{len(proposals)} analysts in agreement",
            flush=True,
        )
        return {
            "__next__": "finalize",
            "round": round_num + 1,
            "disagreements": disagreements,
            "consensus": consensus,
        }

    # Not converged — feed disagreements back
    print(
        f"  [CONSENSUS R{round_num}] {len(disagreements)} disagreement(s) — "
        f"routing back to analysts",
        flush=True,
    )
    for d in disagreements:
        print(
            f"    chunk {d['boundary_index']}: {d['votes']}",
            flush=True,
        )

    return {
        "__next__": "analysts",
        "round": round_num + 1,
        "disagreements": disagreements,
    }


def _finalize_node(state: DebateState) -> dict[str, Any]:
    """Ensure consensus is populated and log final stats."""
    consensus = state.get("consensus") or _majority_vote(
        state["proposals"], state["num_analysts"]
    )

    break_count = sum(1 for b in consensus if b.transition_type != "continue")
    print(
        f"  [FINALIZE] {len(consensus)} boundaries, "
        f"{break_count} scene/chapter breaks",
        flush=True,
    )
    return {"consensus": consensus}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _majority_vote(
    proposals: dict[str, list[SceneBoundary]],
    num_analysts: int,
) -> list[SceneBoundary]:
    """For each boundary index, pick the transition_type with majority votes."""
    indexed: dict[int, list[SceneBoundary]] = {}
    for boundaries in proposals.values():
        for b in boundaries:
            idx = getattr(b, "boundary_index", -1)
            if idx < 0:
                continue
            if idx not in indexed:
                indexed[idx] = []
            indexed[idx].append(b)

    # Chunk 0 always starts with scene_break
    if 0 not in indexed:
        indexed[0] = [SceneBoundary(
            transition_type="scene_break",
            new_location="Unknown",
            new_time="Unknown",
            confidence="high",
        )]

    result: list[SceneBoundary] = []
    for idx in sorted(indexed.keys()):
        candidates = indexed[idx]
        type_counts: dict[str, int] = {}
        for b in candidates:
            t = b.transition_type
            type_counts[t] = type_counts.get(t, 0) + 1
        winner_type = max(type_counts, key=type_counts.get)

        best = max(
            (b for b in candidates if b.transition_type == winner_type),
            key=lambda b: {"high": 3, "medium": 2, "low": 1}.get(b.confidence, 0),
            default=candidates[0],
        )
        if hasattr(best, "boundary_index"):
            best.boundary_index = idx
        result.append(best)

    return result


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def _route_from_consensus(state: DebateState) -> str:
    """Route to 'analysts' if disagreements, 'finalize' if converged."""
    return state.get("__next__", "finalize")


def _build_debate_graph() -> StateGraph:
    """Build the debate StateGraph: analysts -> consensus -> (loop or finalize)."""

    builder = StateGraph(DebateState)

    builder.add_node("analysts", _run_analysts_node)
    builder.add_node("consensus", _consensus_node)
    builder.add_node("finalize", _finalize_node)

    builder.set_entry_point("analysts")
    builder.add_edge("analysts", "consensus")
    builder.add_conditional_edges(
        "consensus",
        _route_from_consensus,
        {"analysts": "analysts", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)

    return builder


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_boundary_debate(
    chunks: list,
    llm: LLMClient,
    settings: Settings,
) -> list[SceneBoundary]:
    """
    Run the multi-agent boundary debate.

    Returns a list of SceneBoundary objects, one per chunk index.
    """
    num_analysts = getattr(settings, "num_boundary_analysts", 3)
    max_rounds = getattr(settings, "max_debate_rounds", 4)

    print(
        f"[DEBATE] Starting boundary detection: "
        f"{len(chunks)} chunks, {num_analysts} analysts, "
        f"max {max_rounds} rounds",
        flush=True,
    )

    graph = _build_debate_graph().compile()

    initial_state: DebateState = {
        "chunks": chunks,
        "llm": llm,
        "num_analysts": num_analysts,
        "max_rounds": max_rounds,
        "proposals": {},
        "disagreements": [],
        "round": 1,
        "consensus": [],
        "__next__": "finalize",
    }

    final_state = graph.invoke(initial_state)

    consensus = final_state.get("consensus", [])

    # Ensure chunk 0 always starts with scene_break
    if not consensus or consensus[0].transition_type == "continue":
        if consensus:
            consensus[0] = SceneBoundary(
                transition_type="scene_break",
                new_location="Unknown",
                new_time="Unknown",
                confidence="high",
            )
        else:
            consensus = [SceneBoundary(
                transition_type="scene_break",
                new_location="Unknown",
                new_time="Unknown",
                confidence="high",
            )]

    # Fill in any gaps with "continue"
    indexed = {}
    for b in consensus:
        idx = getattr(b, "boundary_index", None)
        if idx is not None:
            indexed[idx] = b

    full_boundaries: list[SceneBoundary] = []
    for i in range(len(chunks)):
        if i in indexed:
            full_boundaries.append(indexed[i])
        else:
            full_boundaries.append(SceneBoundary(transition_type="continue"))

    print(
        f"[DEBATE] Complete — {len(full_boundaries)} boundaries, "
        f"{sum(1 for b in full_boundaries if b.transition_type != 'continue')} breaks "
        f"after {final_state.get('round', '?')} round(s)",
        flush=True,
    )

    return full_boundaries
