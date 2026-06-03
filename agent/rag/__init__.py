"""RAG layer: vector store, hybrid retrieval, document ingestion."""
from agent.rag.store import (
    get_embeddings,
    get_vectorstore,
    ingest_paths,
)
from agent.rag.retriever import build_hybrid_retriever, retrieve_with_expansion

__all__ = [
    "get_embeddings",
    "get_vectorstore",
    "ingest_paths",
    "build_hybrid_retriever",
    "retrieve_with_expansion",
]
