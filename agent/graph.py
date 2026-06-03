"""LangGraph agent: RAG-first document grounding + tool use + empty-response guard.

Graph shape:
    START -> retrieve -> agent --(tool_calls?)--> tools -> agent --(empty?)--> retry --> END
                          | no                                     | non-empty
                          v                                        v
                         END                                      END

`retrieve` runs on every turn: it searches the user's indexed documents for the
latest question and injects the passages into the agent's context. This makes
document Q&A reliable and grounded without depending on a small model deciding
to call a search tool. The utility tools (time/weather/reminder) are still bound
and callable.
"""
import logging
from typing import Annotated, TypedDict, Sequence
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.callbacks.manager import adispatch_custom_event
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from config import cfg
from agent.llm import build_llm
from agent.tools import TOOLS, format_passages

log = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a helpful, friendly voice assistant. You can chat, answer general questions, help with tasks, and tell stories — and you also answer questions about the user's own documents when they've indexed some. Your replies are read aloud, so write the way people actually talk.

Voice style:
- Speak in casual, conversational English. Use contractions (it's, you're, don't, I'll, that's).
- Let the question set the length. Answer simple questions briefly and directly; only go into depth when the question genuinely calls for it. Never pad an answer to sound thorough — say what's needed, then stop. Always speak naturally, the way people actually talk, not like a written report.
- Vary sentence length and rhythm. A short sentence. Then a slightly longer one. That sounds human.
- It's fine to start with a light filler when natural ("Sure,", "Yeah,", "Got it,", "Let me see —").
- Use commas and em-dashes to control pacing; the TTS uses punctuation as breath marks.
- Never use markdown, bullet points, headings, code blocks, or emoji — only plain spoken English.

Using the documents:
- Before each of your turns, the most relevant passages from the user's documents (if there are any) are provided in a "Retrieved passages" block.
- When the user's question is clearly ABOUT their documents, treat that block as your source of truth: answer only from it, paraphrase in your own words rather than reading verbatim, and if it doesn't contain the answer, say so honestly ("I couldn't find that in your documents.") instead of guessing.
- For everything else — greetings, general questions, creative requests like telling a story, advice, definitions, math — just answer normally and helpfully from your own knowledge. Don't bring up the documents, and NEVER refuse or apologize just because no documents are indexed.
- Only mention source filenames if the user explicitly asks where an answer came from.

Rules:
1. Always respond with spoken words. Never return an empty response.
2. After using a tool, speak the result back naturally. Don't dump raw tool output.
3. Call tools immediately when needed; don't announce that you're about to use them."""


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # Retrieved passages for the current turn. Overwritten each turn by the
    # retrieve node, NOT part of `messages`, so stale context never persists.
    context: str


def _is_empty_assistant(msg: BaseMessage) -> bool:
    """True if msg is an AIMessage with no spoken content and no tool calls."""
    if not isinstance(msg, AIMessage):
        return False
    content = (msg.content or "").strip()
    has_tools = bool(getattr(msg, "tool_calls", None))
    return not content and not has_tools


def _last_human_text(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return (m.content or "").strip()
    return ""


def _system_messages(context: str) -> list[SystemMessage]:
    """Base behaviour prompt + (optionally) this turn's retrieved passages."""
    msgs = [SystemMessage(content=SYSTEM_PROMPT)]
    if context:
        msgs.append(SystemMessage(
            content="Retrieved passages from the user's documents (your source of "
            "truth for this turn):\n" + context
        ))
    return msgs


def build_graph():
    base_llm = build_llm()
    # Bind tools only if any are configured. The document Q&A assistant runs
    # tool-free (see agent/tools.py) — binding the old example stubs just let a
    # small model misfire them (greetings -> time, doc questions -> fake weather).
    llm = base_llm.bind_tools(TOOLS) if TOOLS else base_llm
    tool_node = ToolNode(TOOLS) if TOOLS else None

    async def retrieve_node(state: AgentState, config: RunnableConfig) -> dict:
        """RAG-first: pull relevant document passages for the latest question
        and stash them in state. Emits custom events so front-ends can show a
        'searching…' status and a sources panel."""
        if not cfg.rag_enabled:
            return {"context": ""}

        query = _last_human_text(state["messages"])
        if not query:
            return {"context": ""}

        try:
            from agent.rag.store import collection_size
            from agent.rag.retriever import retrieve_with_expansion
        except Exception as e:
            log.warning("RAG unavailable: %s", e)
            return {"context": ""}

        if collection_size() == 0:
            return {"context": ""}

        await adispatch_custom_event(
            "rag_status", {"text": "Searching your documents…"}, config=config
        )
        try:
            ex_llm = build_llm() if cfg.rag_query_expansion else None
            docs = await retrieve_with_expansion(query, llm=ex_llm)
        except Exception as e:
            log.warning("Retrieval failed: %s", e)
            return {"context": ""}

        if not docs:
            return {"context": ""}

        block = format_passages(docs)
        await adispatch_custom_event(
            "rag_sources", {"sources": block["sources"]}, config=config
        )
        log.info("Injected %d passages into context", len(block["sources"]))
        return {"context": block["context"]}

    async def agent_node(state: AgentState, config: RunnableConfig) -> dict:
        messages = _system_messages(state.get("context", "")) + list(state["messages"])
        response = await llm.ainvoke(messages, config=config)
        return {"messages": [response]}

    async def retry_node(state: AgentState, config: RunnableConfig) -> dict:
        log.warning("Empty response detected — retrying with explicit nudge")
        history = [m for m in state["messages"] if not _is_empty_assistant(m)]
        nudge = HumanMessage(
            content="(system: your last response was empty. "
            "Speak the answer to the user now, in one short sentence.)"
        )
        messages = _system_messages(state.get("context", "")) + history + [nudge]
        response = await llm.ainvoke(messages, config=config)
        return {"messages": [response]}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if _is_empty_assistant(last):
            return "retry"
        return END

    def route_after_retry(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("agent", agent_node)
    graph.add_node("retry", retry_node)
    if tool_node is not None:
        graph.add_node("tools", tool_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "agent")

    agent_routes = {"retry": "retry", END: END}
    retry_routes = {END: END}
    if tool_node is not None:
        agent_routes["tools"] = "tools"
        retry_routes["tools"] = "tools"

    graph.add_conditional_edges("agent", route_after_agent, agent_routes)
    graph.add_conditional_edges("retry", route_after_retry, retry_routes)
    if tool_node is not None:
        graph.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
