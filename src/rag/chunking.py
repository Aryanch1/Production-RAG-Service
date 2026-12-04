"""Text chunking strategies.

Two strategies are provided so they can be compared (see
``scripts/compare_chunking.py``):

* ``fixed_size_chunks`` splits text into windows of a fixed character
  length with a small overlap, regardless of sentence or paragraph
  boundaries.
* ``paragraph_chunks`` splits on blank lines, keeping each paragraph
  whole, and only hard-splits a paragraph when it exceeds ``max_chars``.
"""

from __future__ import annotations

import re


def fixed_size_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split ``text`` into fixed-size character windows with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def paragraph_chunks(text: str, max_chars: int = 1000) -> list[str]:
    """Split ``text`` on paragraph boundaries (blank lines).

    Paragraphs longer than ``max_chars`` fall back to fixed-size windows
    so a single huge paragraph cannot produce an oversized chunk.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            chunks.extend(fixed_size_chunks(para, chunk_size=max_chars, overlap=0))
    return chunks


STRATEGIES = {
    "fixed": fixed_size_chunks,
    "paragraph": paragraph_chunks,
}
