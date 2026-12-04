"""Compare the two chunking strategies on the eval question set.

Prints a small table: number of chunks produced, average chunk length,
retrieval hit rate, and top-1 accuracy for each strategy, so the
trade-off between fixed-size windows and paragraph chunks is measured
rather than guessed.

Run it with:  python scripts/compare_chunking.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from run_eval import score_retrieval  # noqa: E402

from rag.ingest import build_index  # noqa: E402
from rag.qa import RagPipeline  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    cases = json.loads((BASE_DIR / "eval" / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for strategy in ("fixed", "paragraph"):
        store = build_index(BASE_DIR / "docs", strategy=strategy)
        lengths = [len(r["text"]) for r in store.records]
        stats = score_retrieval(RagPipeline(store, top_k=3), cases)
        rows.append(
            (
                strategy,
                len(store),
                sum(lengths) // max(len(lengths), 1),
                f"{stats['hit_rate']:.0%}",
                f"{stats['top1_accuracy']:.0%}",
            )
        )

    header = ("strategy", "chunks", "avg chars", "hit rate@3", "top-1")
    widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(len(header))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*(str(c) for c in row)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
