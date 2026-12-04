from pathlib import Path

from rag.ingest import build_index
from rag.qa import RagPipeline

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


def _pipeline() -> RagPipeline:
    return RagPipeline(build_index(DOCS_DIR), top_k=3)


def test_retrieval_finds_indexing_doc_for_index_question():
    results = _pipeline().retrieve("How does a B-tree index speed up lookups?")
    assert results[0].source == "database-indexing.txt"


def test_retrieval_finds_testing_doc_for_pyramid_question():
    results = _pipeline().retrieve("What is the testing pyramid?")
    assert "software-testing.md" in [r.source for r in results]


def test_ask_returns_cited_answer():
    outcome = _pipeline().ask("Which HTTP status code means a new resource was created?")
    assert "201" in outcome["answer"]
    assert outcome["citations"]
    assert outcome["citations"][0]["source"] == "rest-api-design.md"
    assert outcome["citations"][0]["chunk_id"].startswith("rest-api-design.md#")


def test_ask_handles_unanswerable_question():
    outcome = _pipeline().ask("What is the capital of France?")
    assert outcome["citations"] == []
    assert "could not find" in outcome["answer"]
