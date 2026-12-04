import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from run_eval import score_retrieval  # noqa: E402

from rag.qa import RagPipeline  # noqa: E402
from rag.store import SearchResult  # noqa: E402


class _FakePipeline:
    """Returns canned retrieval results keyed by question."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = mapping

    def retrieve(self, question: str, top_k: int = 3) -> list[SearchResult]:
        return [
            SearchResult(source=s, chunk_id=f"{s}#0", text="", score=1.0)
            for s in self._mapping[question][:top_k]
        ]


def test_score_retrieval_counts_hits_and_top1():
    pipeline = _FakePipeline(
        {
            "q1": ["a.md", "b.md"],  # hit, top-1 correct
            "q2": ["b.md", "a.md"],  # hit, top-1 wrong
            "q3": ["c.md"],  # miss
        }
    )
    cases = [
        {"question": "q1", "expected_source": "a.md"},
        {"question": "q2", "expected_source": "a.md"},
        {"question": "q3", "expected_source": "a.md"},
    ]
    stats = score_retrieval(pipeline, cases)
    assert stats["total"] == 3
    assert stats["hits"] == 2
    assert stats["hit_rate"] == 2 / 3
    assert stats["top1_accuracy"] == 1 / 3
    assert [m["question"] for m in stats["misses"]] == ["q3"]


def test_score_retrieval_empty_cases():
    stats = score_retrieval(_FakePipeline({}), [])
    assert stats["total"] == 0
    assert stats["hit_rate"] == 0.0


def test_real_eval_set_scores_well():
    """The shipped question set should retrieve the right doc for most questions."""
    import json

    from rag.ingest import build_index

    base = Path(__file__).resolve().parents[1]
    cases = json.loads((base / "eval" / "questions.json").read_text(encoding="utf-8"))
    pipeline = RagPipeline(build_index(base / "docs"), top_k=3)
    stats = score_retrieval(pipeline, cases)
    assert stats["total"] >= 8
    assert stats["hit_rate"] >= 0.8
