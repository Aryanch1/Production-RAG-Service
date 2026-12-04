"""Document ingestion: docs folder -> chunks -> embeddings -> index.

Reads ``.txt`` and ``.md`` files, chunks them with the chosen strategy,
fits the TF-IDF embedder on the chunk corpus, and writes the JSON index
that the API and CLI load at startup.
"""

from __future__ import annotations

from pathlib import Path

from .chunking import STRATEGIES
from .embeddings import TfidfEmbedder
from .store import JsonVectorStore

SUPPORTED_SUFFIXES = {".txt", ".md"}


def load_documents(docs_dir: str | Path) -> list[tuple[str, str]]:
    """Return ``(filename, text)`` pairs for every supported doc, sorted."""
    docs_dir = Path(docs_dir)
    docs: list[tuple[str, str]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def build_index(
    docs_dir: str | Path,
    strategy: str = "paragraph",
) -> JsonVectorStore:
    """Chunk and embed every document; return the populated store."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")
    chunker = STRATEGIES[strategy]

    chunked: list[tuple[str, str, str]] = []  # (source, chunk_id, text)
    for source, text in load_documents(docs_dir):
        for i, chunk in enumerate(chunker(text)):
            chunked.append((source, f"{source}#{i}", chunk))

    embedder = TfidfEmbedder().fit([c[2] for c in chunked])
    store = JsonVectorStore(embedder=embedder)
    for source, chunk_id, text in chunked:
        store.add(source, chunk_id, text, embedder.embed(text))
    return store


def ingest(docs_dir: str | Path, index_path: str | Path, strategy: str = "paragraph") -> int:
    """Build the index and save it; returns the number of chunks indexed."""
    store = build_index(docs_dir, strategy=strategy)
    store.save(index_path)
    return len(store)
