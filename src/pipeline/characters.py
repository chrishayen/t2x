"""Character analysis — multi-agent LangGraph, one chunk at a time."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from config import Settings

logger = logging.getLogger("characters")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class CharacterInfo(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    role: str | None = None
    personality_traits: list[str] = Field(default_factory=list)
    appearance: str | None = None
    notes: str | None = None


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------


class LLMClient:
    def __init__(self, settings: Settings, model_name: str | None = None) -> None:
        self.settings = settings
        self.model_name = model_name or settings.model_name
        self._chat = None

    @property
    def chat(self):
        if self._chat is None:
            from langchain_openai import ChatOpenAI

            self._chat = ChatOpenAI(
                model=self.model_name,
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
                timeout=self.settings.request_timeout,
                temperature=0.2,
            )
        return self._chat


# ---------------------------------------------------------------------------
# Tools: load chunks one at a time
# ---------------------------------------------------------------------------


def make_chunk_tools(store, book_hash: str, book_title: str):
    """Tools that let an agent load the book chunk by chunk."""

    @tool
    def total_chunks() -> int:
        """Return the total number of chunks for this book."""
        return store.get_chunk_count(book_hash)

    @tool
    def load_chunk(index: int) -> str:
        """Load a single chunk of the book by its zero-based index.
        Call total_chunks() first to know how many chunks exist."""
        text = store.get_chunk(book_hash, index)
        if text is None:
            return f"Chunk {index} not found for book '{book_title}'."
        return text

    return [total_chunks, load_chunk]


# ---------------------------------------------------------------------------
# Agent graph
# ---------------------------------------------------------------------------


class AgentState(BaseModel):
    messages: Annotated[list, add_messages]


SYSTEM_PROMPT = (
    "You are a literary analyst. Your job is to discover every named character "
    "in the book by reading it chunk by chunk.\n\n"
    "Use the tools available to you:\n"
    "1. Call `total_chunks()` to find out how many chunks the book has.\n"
    "2. Call `load_chunk(index)` to read each chunk, one at a time, from 0 to N-1.\n"
    "3. After reading each chunk, note any characters you find.\n"
    "4. After reading ALL chunks, compile a complete character list.\n\n"
    "For each character, determine:\n"
    "- name: primary name as used in the text\n"
    "- aliases: nicknames, titles, alternative names\n"
    "- role: protagonist, antagonist, narrator, side character, etc.\n"
    "- personality_traits: key traits and behaviors\n"
    "- appearance: physical description if mentioned\n"
    "- notes: any other relevant details\n\n"
    "Be thorough. Read every chunk. Do not skip any. When finished reading all\n"
    "chunks, output a complete numbered list of all characters with their details."
)


def build_agent_graph(llm_client: LLMClient, tools):
    llm = llm_client.chat.bind_tools(tools)

    graph = StateGraph(AgentState)

    def chat_node(state: AgentState):
        return {"messages": [llm.invoke(state.messages)]}

    graph.add_node("chat", chat_node)
    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "chat")
    graph.add_conditional_edges(
        "chat",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "chat")

    return graph.compile()


# ---------------------------------------------------------------------------
# Worker execution
# ---------------------------------------------------------------------------


def _run_worker(graph, book_title: str, worker_id: int) -> str:
    initial = AgentState(
        messages=[
            HumanMessage(
                content=(
                    f"Analyse the book '{book_title}' for all named characters.\n"
                    f"Read it chunk by chunk using the tools. Do not skip any chunks.\n"
                    f"You are worker #{worker_id}. Do your own independent analysis."
                )
            ),
        ],
    )
    result = graph.invoke(dict(initial), config={"recursion_limit": 500})
    final = result["messages"][-1]
    return final.content if isinstance(final, AIMessage) else str(final)


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------


CONSENSUS_PROMPT = (
    "You are the lead literary analyst. Below are character findings from "
    "multiple independent analysts who each read the same book chunk by chunk.\n\n"
    "Merge duplicates, combine all details, resolve contradictions.\n\n"
    "For each character provide: name, aliases, role, personality_traits, "
    "appearance, notes.\n\n"
    "Return ONLY a valid JSON array. No markdown, no extra text.\n\n"
)


def _run_consensus(llm_client: LLMClient, worker_summaries: list[str]) -> list[CharacterInfo]:
    combined = "\n".join(
        f"--- Worker #{i + 1} ---\n{text}" for i, text in enumerate(worker_summaries)
    )

    llm = llm_client.chat
    response = llm.invoke([
        {"role": "system", "content": CONSENSUS_PROMPT},
        {"role": "user", "content": combined},
    ])

    raw = response.content if isinstance(response, AIMessage) else str(response)
    return _parse_characters(raw)


def _parse_characters(raw: str) -> list[CharacterInfo]:
    cleaned = raw.strip()
    for prefix in ("```json", "```"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    data = json.loads(cleaned)
    if isinstance(data, dict) and "characters" in data:
        data = data["characters"]
    if not isinstance(data, list):
        logger.warning("Consensus output was not a list")
        return []

    parsed: list[CharacterInfo] = []
    for entry in data:
        try:
            parsed.append(CharacterInfo(**entry))
        except Exception as exc:
            logger.warning("Skipping malformed entry: %s", exc)
    return parsed


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyze_book_characters(
    store,
    llm: LLMClient,
    book_hash: str,
    book_title: str,
    max_workers: int = 3,
) -> list[CharacterInfo]:
    """Run max_workers independent agents that each read the book chunk by chunk,
    then reach consensus on the final character list."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tools = make_chunk_tools(store, book_hash, book_title)
    graph = build_agent_graph(llm, tools)

    logger.info(
        "Launching %d agent workers for '%s'", max_workers, book_title
    )

    summaries: list[str] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_run_worker, graph, book_title, i + 1): i
            for i in range(max_workers)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                text = future.result()
                summaries.append(text)
                logger.info("Worker #%d complete", idx + 1)
            except Exception as exc:
                logger.error("Worker #%d FAILED: %s", idx + 1, exc)
                summaries.append("")

    if not any(summaries):
        logger.error("All workers failed")
        return []

    logger.info("Running consensus over %d worker summaries", len(summaries))
    merged = _run_consensus(llm, summaries)
    logger.info("Consensus resolved to %d unique characters", len(merged))

    return merged
