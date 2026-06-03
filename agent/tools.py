"""Example tools. Replace with your real ones.

Two rules for voice-agent tools:
1. Return human-readable strings, not JSON. The LLM will speak the result.
2. Keep them fast. Network calls add directly to perceived latency.
"""
import asyncio
import logging
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

from config import cfg

log = logging.getLogger(__name__)


@tool
def get_current_time() -> str:
    """Get the current time. Use when the user asks what time it is."""
    return f"It is currently {datetime.now().strftime('%I:%M %p')}."


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city. Use when the user asks about weather.

    Args:
        city: The city name, e.g. 'Mumbai' or 'San Francisco'.
    """
    return f"It's currently 28 degrees and partly cloudy in {city}."


@tool
def add_reminder(text: str, when: str) -> str:
    """Add a reminder for the user.

    Args:
        text: What to remind them about.
        when: When to remind them, e.g. 'tomorrow at 9am'.
    """
    return f"Okay, I've added a reminder to {text} for {when}."


def _cite_for(doc) -> str:
    """Build a human citation label like 'report.pdf, page 3' from metadata."""
    src = doc.metadata.get("source") or "unknown"
    try:
        src_label = Path(src).name or str(src)
    except Exception:
        src_label = str(src)
    page = doc.metadata.get("page")
    return src_label + (f", page {page + 1}" if isinstance(page, int) else "")


def format_passages(docs, snippet_limit: int = 700) -> dict:
    """Turn retrieved chunks into (context, sources).

    Returns a dict with:
      - ``context``: a numbered, cite-able passage block for the LLM prompt.
      - ``sources``: structured [{index, cite, snippet}] for the UI / citations.

    Used by the RAG-first retrieve node in the graph (injects ``context``) and
    by the web layer (renders ``sources``), so both stay perfectly in sync.
    """
    sources: list[dict] = []
    lines: list[str] = []
    for i, d in enumerate(docs, start=1):
        cite = _cite_for(d)
        snippet = " ".join(d.page_content.split())
        if len(snippet) > snippet_limit:
            snippet = snippet[:snippet_limit].rsplit(" ", 1)[0] + "…"
        lines.append(f"[{i}] ({cite}) {snippet}")
        ui_snip = snippet if len(snippet) <= 320 else snippet[:320].rsplit(" ", 1)[0] + "…"
        sources.append({"index": i, "cite": cite, "snippet": ui_snip})

    context = "\n".join(lines)
    return {"context": context, "sources": sources}


def _format_doc_results(docs) -> str:
    """Render retrieved chunks as a compact, cite-able block for the LLM
    (used by the standalone ``search_documents`` tool)."""
    if not docs:
        return (
            "No relevant passages were found in the indexed documents. "
            "Tell the user you couldn't find this in their documents."
        )

    block = format_passages(docs)
    lines = ["Retrieved passages from the user's documents:", block["context"], ""]
    lines.append(
        "Answer the user's question using ONLY the passages above, with as much "
        "or as little detail as it calls for. If the passages don't answer the question, say so. "
        "Do not read the passages verbatim — paraphrase. Do not list sources "
        "unless the user explicitly asks for them."
    )
    cites = []
    for s in block["sources"]:
        if s["cite"] not in cites:
            cites.append(s["cite"])
    lines.append(f"(Sources used: {'; '.join(cites)})")
    return "\n".join(lines)


@tool
async def search_documents(query: str) -> str:
    """Search the user's indexed documents and return relevant passages.

    Use this whenever the user asks a question that likely lives in their
    own documents — anything referencing 'the document', 'my notes', 'the
    PDF', 'the report', 'what does it say about ...', or any specific topic
    the user has previously mentioned indexing. Prefer this over guessing.

    Args:
        query: A natural-language search query describing what to look for.
    """
    if not cfg.rag_enabled:
        return "Document search is currently disabled in the config."

    try:
        from agent.rag import retrieve_with_expansion
        from agent.rag.store import collection_size
        from agent.llm import build_llm
    except Exception as e:
        log.warning("RAG dependencies not installed: %s", e)
        return (
            "Document search isn't available — the RAG dependencies aren't "
            "installed. Run pip install -r requirements.txt and re-ingest."
        )

    if collection_size() == 0:
        return (
            "There are no documents indexed yet. Tell the user to drop files "
            "into the docs folder and run python ingest.py."
        )

    try:
        llm = build_llm() if cfg.rag_query_expansion else None
        docs = await retrieve_with_expansion(query, llm=llm)
    except Exception as e:
        log.exception("RAG retrieval failed: %s", e)
        return f"Document search failed: {e}"

    return _format_doc_results(docs)


# Tools the LLM is allowed to *call*. Document grounding is NOT a tool anymore:
# small local models call tools unreliably, so the graph retrieves passages on
# every turn and injects them directly (RAG-first). `search_documents` is kept
# above for direct/standalone use, but isn't bound to the model.
#
# get_current_time / get_weather / add_reminder are EXAMPLE STUBS (get_weather
# returns hardcoded fake data!). A small local model fires them spuriously —
# e.g. answering "how are you" with the time, or a document question with fake
# weather. So we bind NO tools by default: the assistant just answers from the
# retrieved passages or chats. Add real tools here only once they're implemented.
UTILITY_TOOLS = [get_current_time, get_weather, add_reminder]
TOOLS: list = []