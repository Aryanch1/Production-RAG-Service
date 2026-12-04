"""Question answering over the vector store.

The default composer is *extractive*: it retrieves the top chunks, then
picks the sentences that best match the question and returns them as the
answer, each with a citation (source file + chunk id). Extractive
answers cannot hallucinate text that is not in the documents, which is
the right default for an offline pipeline. When a Gemini key is
configured, ``rag.adapters`` can replace the composer with a generative
one behind the same interface.
"""

from __future__ import annotations

import re

from .embeddings import tokenize
from .store import JsonVectorStore, SearchResult

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Function words carry no topical signal; matching on them would make
# almost any question "match" almost any document.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "how", "why", "when", "where", "do", "does", "did", "can", "could",
    "of", "in", "on", "at", "to", "for", "with", "and", "or", "it", "its",
    "this", "that", "i", "you", "we", "they", "be", "been", "am",
}


def _content_terms(question: str) -> set[str]:
    """Question tokens minus stopwords (a bigram counts only if both
    of its words are content words)."""
    terms: set[str] = set()
    for token in tokenize(question):
        parts = token.split(" ")
        if all(part not in _STOPWORDS for part in parts):
            terms.add(token)
    return terms


def split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_RE.split(text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 1]


def _sentence_score(sentence: str, query_terms: set[str]) -> int:
    return len(query_terms & set(tokenize(sentence)))


def compose_answer(question: str, results: list[SearchResult], max_sentences: int = 3) -> dict:
    """Build an answer dict with citations from retrieved chunks."""
    if not results or results[0].score <= 0:
        return {
            "answer": "I could not find anything in the documents that answers this question.",
            "citations": [],
            "results": [],
        }

    query_terms = _content_terms(question)
    candidates: list[tuple[int, str, SearchResult]] = []
    for result in results:
        for sentence in split_sentences(result.text):
            score = _sentence_score(sentence, query_terms)
            if score > 0:
                candidates.append((score, sentence, result))
    # Highest overlap first; stable order keeps ties in retrieval order.
    candidates.sort(key=lambda c: c[0], reverse=True)

    chosen = candidates[:max_sentences]
    if not chosen:
        # Retrieval found vaguely similar chunks, but no sentence actually
        # shares a content word with the question: say so honestly instead
        # of dressing up an unrelated sentence as an answer.
        return {
            "answer": "I could not find anything in the documents that answers this question.",
            "citations": [],
            "results": [
                {"source": r.source, "chunk_id": r.chunk_id, "score": round(r.score, 4)}
                for r in results
            ],
        }

    answer = " ".join(sentence for _, sentence, _ in chosen)
    citations: list[dict] = []
    seen: set[str] = set()
    for _, _, result in chosen:
        if result.chunk_id not in seen:
            seen.add(result.chunk_id)
            citations.append({"source": result.source, "chunk_id": result.chunk_id})

    return {
        "answer": answer,
        "citations": citations,
        "results": [
            {"source": r.source, "chunk_id": r.chunk_id, "score": round(r.score, 4)}
            for r in results
        ],
    }


class RagPipeline:
    """Thin facade: question in, cited answer out."""

    def __init__(self, store: JsonVectorStore, top_k: int = 3) -> None:
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        vector = self.store.embedder.embed(question)
        return self.store.search(vector, top_k=top_k or self.top_k)

    def ask(self, question: str, top_k: int | None = None) -> dict:
        return compose_answer(question, self.retrieve(question, top_k=top_k))
