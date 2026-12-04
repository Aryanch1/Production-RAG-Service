import numpy as np
import pytest

from rag.embeddings import TfidfEmbedder, cosine_similarity, tokenize


def test_tokenize_lowercases_and_adds_bigrams():
    tokens = tokenize("Status Code 201")
    assert "status" in tokens
    assert "status code" in tokens


def test_similar_texts_score_higher_than_unrelated():
    docs = [
        "A B-tree index keeps keys sorted so the database finds rows quickly.",
        "Unit tests check one function in isolation and run in milliseconds.",
    ]
    emb = TfidfEmbedder().fit(docs)
    query = emb.embed("database index sorted keys")
    assert cosine_similarity(query, emb.embed(docs[0])) > cosine_similarity(
        query, emb.embed(docs[1])
    )


def test_identical_text_has_similarity_one():
    emb = TfidfEmbedder().fit(["hello world"])
    vec = emb.embed("hello world")
    assert cosine_similarity(vec, vec) == pytest.approx(1.0)


def test_unseen_words_give_zero_similarity():
    emb = TfidfEmbedder().fit(["alpha beta gamma"])
    assert cosine_similarity(emb.embed("zzz qqq"), emb.embed("alpha")) == 0.0


def test_embed_before_fit_raises():
    with pytest.raises(RuntimeError):
        TfidfEmbedder().embed("anything")


def test_embedder_round_trips_through_dict():
    emb = TfidfEmbedder().fit(["one two three", "two three four"])
    clone = TfidfEmbedder.from_dict(emb.to_dict())
    assert np.allclose(emb.embed("two three"), clone.embed("two three"))
