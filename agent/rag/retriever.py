"""Hybrid retrieval with LLM-based query expansion.

Three "advanced RAG" techniques are stacked here:

1. **Dense + sparse hybrid retrieval** — vector similarity (semantic) is fused
   with BM25 (lexical) via EnsembleRetriever. Catches both meaning matches
   and proper-noun / acronym matches that pure vectors miss.

2. **MMR diversification** — the dense retriever uses Maximal Marginal
   Relevance so we don't return four near-duplicate chunks.

3. **Multi-query expansion** — voice transcripts are short and noisy. We ask
   the LLM to paraphrase the user's query into N variants, run hybrid search
   on each, and merge the results. Adds ~300-700 ms but markedly improves
   recall on terse spoken queries like "what does it say about onboarding".
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Iterable

try:
    # langchain < 1.0
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    # langchain >= 1.0 moved legacy retrievers into langchain_classic
    from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from config import cfg
from agent.rag.store import get_vectorstore

log = logging.getLogger(__name__)


def build_hybrid_retriever(top_k: int | None = None):
    """Construct an EnsembleRetriever combining MMR dense + BM25 sparse.

    Returns None if the collection is empty (so callers can short-circuit
    with a friendly 'no documents indexed' message).
    """
    k = top_k or cfg.rag_top_k
    store = get_vectorstore()

    try:
        if store._collection.count() == 0:
            return None
    except Exception:
        pass

    dense = store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": cfg.rag_fetch_k,
            "lambda_mult": 0.5,
        },
    )

    # BM25 needs the corpus in memory. Pull it once from Chroma.
    try:
        raw = store.get(include=["documents", "metadatas"])
        corpus_docs: list[Document] = []
        for content, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
            if content:
                corpus_docs.append(Document(page_content=content, metadata=meta or {}))
        if not corpus_docs:
            return dense
        sparse = BM25Retriever.from_documents(corpus_docs)
        sparse.k = k
    except Exception as e:
        log.warning("BM25 init failed, falling back to dense-only: %s", e)
        return dense

    return EnsembleRetriever(
        retrievers=[dense, sparse],
        weights=[cfg.rag_dense_weight, cfg.rag_bm25_weight],
    )


_EXPANSION_SYSTEM = (
    "You rewrite search queries for a retrieval system over a user's private "
    "documents. The user spoke their query, so it may be terse, lack keywords, "
    "or contain transcription noise. Produce N short paraphrases of the query "
    "that a reader of the documents might literally write. Vary vocabulary "
    "(use both formal and informal phrasings) and include likely keywords. "
    "Output ONLY the paraphrases, one per line, no numbering, no commentary."
)

_LINE_SPLIT = re.compile(r"[\r\n]+")
_LEADING_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


async def expand_query(query: str, llm, n: int = 3) -> list[str]:
    """Ask the LLM for N paraphrases. Always returns at least [query]."""
    if n <= 1:
        return [query]
    prompt = (
        f"Original query: {query}\n"
        f"N: {n}\n"
        f"Paraphrases:"
    )
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=_EXPANSION_SYSTEM),
            HumanMessage(content=prompt),
        ])
        text = getattr(resp, "content", "") or ""
    except Exception as e:
        log.warning("Query expansion failed, using original only: %s", e)
        return [query]

    variants: list[str] = [query]
    for line in _LINE_SPLIT.split(text):
        cleaned = _LEADING_BULLET.sub("", line).strip().strip('"').strip("'")
        if cleaned and cleaned.lower() != query.lower() and cleaned not in variants:
            variants.append(cleaned)
        if len(variants) >= n:
            break
    return variants


def _dedupe(docs: Iterable[Document]) -> list[Document]:
    """Drop chunks we've already seen (same source + same content prefix)."""
    seen: set[str] = set()
    out: list[Document] = []
    for d in docs:
        key = f"{d.metadata.get('source','')}|{d.page_content[:120]}"
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


async def retrieve_with_expansion(query: str, llm=None, top_k: int | None = None) -> list[Document]:
    """End-to-end advanced retrieval. Returns deduped top-K documents."""
    retriever = build_hybrid_retriever(top_k=top_k)
    if retriever is None:
        return []

    if cfg.rag_query_expansion and llm is not None:
        variants = await expand_query(query, llm, n=cfg.rag_query_expansion_n)
    else:
        variants = [query]
    log.info("RAG query variants (%d): %s", len(variants), variants)

    results: list[Document] = []
    # ainvoke would be ideal but EnsembleRetriever's async surface is uneven
    # across versions. Run blocking invoke on a worker thread to keep the
    # voice loop responsive.
    for v in variants:
        try:
            chunk = await asyncio.to_thread(retriever.invoke, v)
            results.extend(chunk)
        except Exception as e:
            log.warning("Retrieval failed for variant %r: %s", v, e)

    deduped = _dedupe(results)
    k = top_k or cfg.rag_top_k
    return deduped[:k]
