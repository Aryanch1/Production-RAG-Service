"""Local TF-IDF embedder.

This is the offline default: it needs no API key and no network. Text is
tokenized into lowercase word unigrams and bigrams, weighted with
TF-IDF (sublinear term frequency, smoothed inverse document frequency),
and L2-normalized so cosine similarity is a plain dot product.

Similarity quality is modest compared with a neural embedding model,
which is exactly why the Gemini adapter exists as an optional upgrade
(see ``rag.adapters``). For a small, well-separated corpus TF-IDF
retrieval is reliable and fully deterministic, which also makes the
eval harness reproducible.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, with adjacent bigrams appended.

    Bigrams help short factual queries ("status code", "b tree") match
    the phrases in the documents instead of only single words.
    """
    words = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return words + bigrams


class TfidfEmbedder:
    """Fit a vocabulary + IDF weights on a corpus, then embed texts."""

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    # -- fitting ---------------------------------------------------------
    def fit(self, documents: list[str]) -> "TfidfEmbedder":
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            doc_freq.update(set(tokenize(doc)))
        # Deterministic vocabulary order keeps saved indexes stable.
        terms = sorted(doc_freq)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n_docs = max(len(documents), 1)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[t])) + 1.0 for t in terms],
            dtype=np.float64,
        )
        return self

    # -- embedding -------------------------------------------------------
    def embed(self, text: str) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("Embedder is not fitted; call fit() first.")
        counts = Counter(t for t in tokenize(text) if t in self.vocabulary)
        vec = np.zeros(len(self.vocabulary), dtype=np.float64)
        for term, count in counts.items():
            # Sublinear TF dampens repeated words in long chunks.
            tf = 1.0 + math.log(count)
            idx = self.vocabulary[term]
            vec[idx] = tf * self.idf[idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed(t) for t in texts]

    # -- serialization (for the JSON vector store) -----------------------
    def to_dict(self) -> dict:
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist() if self.idf is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfEmbedder":
        emb = cls()
        emb.vocabulary = {t: int(i) for t, i in data["vocabulary"].items()}
        emb.idf = np.array(data["idf"], dtype=np.float64) if data["idf"] else None
        return emb


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (0.0 if either is empty)."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
