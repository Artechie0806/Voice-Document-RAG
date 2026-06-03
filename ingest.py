"""Ingest documents into the local Chroma vector store.

Usage:
    python ingest.py                # ingest everything under ./docs
    python ingest.py file.pdf       # ingest a single file
    python ingest.py docs/ refs/    # ingest multiple paths

Requires the Ollama embedding model:
    ollama pull nomic-embed-text

Re-running ingest on the same file is safe — chunk IDs are content-stable, so
existing chunks get overwritten rather than duplicated.
"""
import logging
import sys
from pathlib import Path

from agent.rag.store import ingest_paths, collection_size
from config import cfg


def main(argv: list[str]) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    paths = argv or [cfg.rag_docs_dir]
    Path(cfg.rag_docs_dir).mkdir(parents=True, exist_ok=True)

    before = collection_size()
    n = ingest_paths(paths)
    after = collection_size()

    print("---")
    print(f"Indexed chunks this run: {n}")
    print(f"Collection size: {before} -> {after}")
    print(f"Persist directory:       {cfg.rag_persist_dir}")
    print(f"Collection name:         {cfg.rag_collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
