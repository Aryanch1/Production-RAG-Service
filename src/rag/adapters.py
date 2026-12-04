"""Optional hosted adapters (NOT required to run this project).

Everything in the core pipeline works offline with zero API keys. The
classes below are drop-in upgrades that activate only when the matching
environment variables are present:

* ``GEMINI_API_KEY``  -> Gemini embeddings and generative answers.
* ``PINECONE_API_KEY`` + ``PINECONE_INDEX`` -> Pinecone vector store.

They import their SDKs lazily, so the packages do not need to be
installed unless you actually use the adapters.
"""

from __future__ import annotations

import os

import numpy as np


def gemini_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def pinecone_available() -> bool:
    return bool(os.environ.get("PINECONE_API_KEY") and os.environ.get("PINECONE_INDEX"))


class GeminiEmbedder:
    """Embed texts with a Gemini embedding model (optional)."""

    def __init__(self, model: str = "text-embedding-004") -> None:
        if not gemini_available():
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai  # lazy import: optional dependency

        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._model = model

    def embed(self, text: str) -> np.ndarray:
        result = self._client.models.embed_content(model=self._model, contents=text)
        return np.array(result.embeddings[0].values, dtype=np.float64)


class GeminiAnswerer:
    """Compose a generative answer from retrieved chunks (optional)."""

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        if not gemini_available():
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai  # lazy import: optional dependency

        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._model = model

    def answer(self, question: str, contexts: list[str]) -> str:
        joined = "\n\n".join(contexts)
        prompt = (
            "Answer the question using only the context below. "
            "If the context does not contain the answer, say so.\n\n"
            f"Context:\n{joined}\n\nQuestion: {question}"
        )
        response = self._client.models.generate_content(model=self._model, contents=prompt)
        return response.text.strip()


class PineconeStore:
    """Vector store backed by a Pinecone index (optional).

    Mirrors the ``JsonVectorStore`` search interface so the pipeline can
    use either backend.
    """

    def __init__(self) -> None:
        if not pinecone_available():
            raise RuntimeError("PINECONE_API_KEY / PINECONE_INDEX are not set")
        from pinecone import Pinecone  # lazy import: optional dependency

        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        self._index = pc.Index(os.environ["PINECONE_INDEX"])

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[dict]:
        result = self._index.query(
            vector=query_vector.tolist(), top_k=top_k, include_metadata=True
        )
        return [
            {
                "source": m["metadata"]["source"],
                "chunk_id": m["metadata"]["chunk_id"],
                "text": m["metadata"]["text"],
                "score": float(m["score"]),
            }
            for m in result["matches"]
        ]
