import pytest

from rag.chunking import fixed_size_chunks, paragraph_chunks


def test_fixed_size_respects_chunk_size():
    text = "a" * 1200
    chunks = fixed_size_chunks(text, chunk_size=500, overlap=50)
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)


def test_fixed_size_overlap_repeats_text():
    text = "0123456789" * 10  # 100 chars
    chunks = fixed_size_chunks(text, chunk_size=40, overlap=10)
    # Second window starts 30 chars in, so it begins with "0123".
    assert chunks[1].startswith(text[30:34])


def test_fixed_size_empty_text():
    assert fixed_size_chunks("   ") == []


def test_fixed_size_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_size_chunks("hello", chunk_size=10, overlap=10)


def test_paragraph_chunks_split_on_blank_lines():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    assert paragraph_chunks(text) == [
        "First paragraph.",
        "Second paragraph.",
        "Third paragraph.",
    ]


def test_paragraph_chunks_hard_split_long_paragraph():
    text = "word " * 400  # one 2000-char paragraph
    chunks = paragraph_chunks(text, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
