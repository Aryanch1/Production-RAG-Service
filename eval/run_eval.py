"""Eval harness: score retrieval quality against labeled questions.

For every question in ``questions.json`` the pipeline retrieves the top
``TOP_K`` chunks. A question is a *hit* when at least one retrieved chunk
comes from the expected source document. The harness reports the hit
rate overall and the top-1 accuracy, and lists every miss so the corpus
or the chunking can be improved.

Run it with:  python eval/run_eval.py [--strategy paragraph|fixed]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.ingest import build_index  # noqa: E402
from rag.qa import RagPipeline  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[1]
TOP_K = 3


def score_retrieval(pipeline: RagPipeline, cases: list[dict], top_k: int = TOP_K) -> dict:
    """Return hit-rate statistics for a list of labeled questions."""
    hits = 0
    top1 = 0
    misses: list[dict] = []
    for case in cases:
        results = pipeline.retrieve(case["question"], top_k=top_k)
        sources = [r.source for r in results]
        if case["expected_source"] in sources:
            hits += 1
        else:
            misses.append({**case, "retrieved": sources})
        if sources and sources[0] == case["expected_source"]:
            top1 += 1
    total = len(cases)
    return {
        "total": total,
        "hits": hits,
        "hit_rate": hits / total if total else 0.0,
        "top1_accuracy": top1 / total if total else 0.0,
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the RAG eval harness")
    parser.add_argument("--strategy", default="paragraph", choices=["paragraph", "fixed"])
    parser.add_argument("--docs", default=str(BASE_DIR / "docs"))
    parser.add_argument("--questions", default=str(BASE_DIR / "eval" / "questions.json"))
    args = parser.parse_args()

    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    store = build_index(args.docs, strategy=args.strategy)
    pipeline = RagPipeline(store, top_k=TOP_K)
    stats = score_retrieval(pipeline, cases)

    print(f"Eval: {stats['total']} questions, strategy={args.strategy}, top_k={TOP_K}")
    print(f"Chunks indexed: {len(store)}")
    print(f"Retrieval hit rate (expected source in top {TOP_K}): "
          f"{stats['hits']}/{stats['total']} = {stats['hit_rate']:.0%}")
    print(f"Top-1 accuracy: {stats['top1_accuracy']:.0%}")
    if stats["misses"]:
        print("\nMisses:")
        for miss in stats["misses"]:
            print(f"  - {miss['question']!r} expected {miss['expected_source']}, "
                  f"got {miss['retrieved']}")
    else:
        print("Misses: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
