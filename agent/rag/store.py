"""Persistent Chroma vector store + Ollama embeddings + ingestion helpers.

Documents land in `data/chroma_db/` (configurable). Embeddings come from a
local Ollama model (default `nomic-embed-text`) — make sure it's pulled:

    ollama pull nomic-embed-text

Ingestion supports .txt, .md, .pdf, .docx, .html.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import cfg

log = logging.getLogger(__name__)

_LOADER_REGISTRY: dict[str, str] = {
    ".txt": "text",
    ".md": "text",
    ".markdown": "text",
    ".log": "text",
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html",
    ".htm": "html",
}


def get_embeddings() -> OllamaEmbeddings:
    """Local Ollama embedding model. The same Ollama instance hosting the chat LLM
    will serve embeddings — no extra service required."""
    return OllamaEmbeddings(model=cfg.rag_embed_model, base_url=cfg.ollama_host)


def get_vectorstore(embeddings: OllamaEmbeddings | None = None) -> Chroma:
    """Open (or create) the persisted Chroma collection. Safe to call repeatedly."""
    persist_dir = Path(cfg.rag_persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=cfg.rag_collection,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(persist_dir),
    )


def _load_single_file(path: Path) -> list[Document]:
    """Dispatch by extension to the appropriate LangChain loader."""
    ext = path.suffix.lower()
    kind = _LOADER_REGISTRY.get(ext)
    if kind is None:
        log.warning("Unsupported file type, skipping: %s", path)
        return []

    if kind == "text":
        from langchain_community.document_loaders import TextLoader
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
    if kind == "pdf":
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(str(path)).load()
    if kind == "docx":
        from langchain_community.document_loaders import Docx2txtLoader
        return Docx2txtLoader(str(path)).load()
    if kind == "html":
        from langchain_community.document_loaders import UnstructuredHTMLLoader
        return UnstructuredHTMLLoader(str(path)).load()
    return []


def _iter_supported_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for ext in _LOADER_REGISTRY:
        yield from root.rglob(f"*{ext}")


def _stable_chunk_id(doc: Document, idx: int) -> str:
    """Deterministic ID so re-ingesting the same file overwrites instead of
    duplicating. Hash the source path + chunk index + first 64 chars of content."""
    src = doc.metadata.get("source", "")
    page = doc.metadata.get("page", "")
    payload = f"{src}|{page}|{idx}|{doc.page_content[:64]}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def ingest_paths(paths: list[str | Path]) -> int:
    """Load, chunk, embed, and persist documents under each path. Returns the
    number of chunks indexed."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.rag_chunk_size,
        chunk_overlap=cfg.rag_chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )

    raw_docs: list[Document] = []
    for p in paths:
        root = Path(p)
        if not root.exists():
            log.warning("Path does not exist: %s", root)
            continue
        for f in _iter_supported_files(root):
            log.info("Loading %s", f)
            try:
                raw_docs.extend(_load_single_file(f))
            except Exception as e:
                log.warning("Failed to load %s: %s", f, e)

    if not raw_docs:
        log.warning("No documents loaded from %s", paths)
        return 0

    chunks = splitter.split_documents(raw_docs)
    for i, c in enumerate(chunks):
        c.metadata.setdefault("source", c.metadata.get("source", "unknown"))
        c.metadata["chunk_index"] = i

    ids = [_stable_chunk_id(c, i) for i, c in enumerate(chunks)]

    store = get_vectorstore()
    store.add_documents(chunks, ids=ids)
    log.info("Indexed %d chunks into collection '%s'", len(chunks), cfg.rag_collection)
    return len(chunks)


def collection_size() -> int:
    """Return the number of vectors in the persisted collection (best-effort)."""
    try:
        store = get_vectorstore()
        return store._collection.count()
    except Exception as e:
        log.warning("Could not read collection size: %s", e)
        return 0


def list_sources() -> list[dict]:
    """Aggregate indexed chunks by source file. Returns [{name, chunks}, ...]
    sorted by filename — used by the web UI to show what's in the archive."""
    try:
        store = get_vectorstore()
        raw = store.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in raw.get("metadatas", []) or []:
            src = (meta or {}).get("source", "unknown")
            try:
                name = Path(src).name or str(src)
            except Exception:
                name = str(src)
            counts[name] = counts.get(name, 0) + 1
        return [{"name": k, "chunks": v} for k, v in sorted(counts.items())]
    except Exception as e:
        log.warning("Could not list sources: %s", e)
        return []


def delete_source(name: str) -> int:
    """Remove every indexed chunk whose source file basename matches ``name``.

    Returns the number of chunks deleted. Used by the web UI's "remove document"
    button. Matching is by basename so it lines up with what ``list_sources``
    shows the user.
    """
    try:
        store = get_vectorstore()
        raw = store.get(include=["metadatas"])
        ids = raw.get("ids", []) or []
        metas = raw.get("metadatas", []) or []
        targets = [
            i for i, m in zip(ids, metas)
            if Path((m or {}).get("source", "")).name == name
        ]
        if not targets:
            return 0
        store.delete(ids=targets)
        log.info("Deleted %d chunks for source '%s'", len(targets), name)
        return len(targets)
    except Exception as e:
        log.warning("Could not delete source %s: %s", name, e)
        return 0
