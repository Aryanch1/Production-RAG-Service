"""A tiny persistent vector store backed by a single JSON file.

Each record is one chunk: its source file, a stable chunk id, the raw
text, and its embedding vector. Search is a brute-force cosine scan,
which is more than fast enough for a small corpus and keeps the whole
index inspectable in a text editor. For large corpora, swap this class
for the optional Pinecone adapter in ``rag.adapters`` (same interface).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .embeddings import TfidfEmbedder, cosine_similarity


@dataclass
class SearchResult:
    source: str
    chunk_id: str
    text: str
    score: float


@dataclass
class JsonVectorStore:
    embedder: TfidfEmbedder
    records: list[dict] = field(default_factory=list)

    # -- building --------------------------------------------------------
    def add(self, source: str, chunk_id: str, text: str, vector: np.ndarray) -> None:
        self.records.append(
            {
                "source": source,
                "chunk_id": chunk_id,
                "text": text,
                "vector": vector.tolist(),
            }
        )

    # -- search ----------------------------------------------------------
    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        scored = [
            SearchResult(
                source=r["source"],
                chunk_id=r["chunk_id"],
                text=r["text"],
                score=cosine_similarity(query_vector, np.array(r["vector"])),
            )
            for r in self.records
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self.records)

    # -- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        payload = {"embedder": self.embedder.to_dict(), "records": self.records}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "JsonVectorStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            embedder=TfidfEmbedder.from_dict(payload["embedder"]),
            records=payload["records"],
        )
