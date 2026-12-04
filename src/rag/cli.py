"""Command line interface.

Usage:
    python -m rag.cli ingest [--docs docs] [--index data/index.json]
                             [--strategy paragraph|fixed]
    python -m rag.cli ask "your question" [--top-k 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import DEFAULT_DOCS, DEFAULT_INDEX
from .ingest import ingest
from .qa import RagPipeline
from .store import JsonVectorStore


def _load_pipeline(index_path: Path) -> RagPipeline:
    if not index_path.exists():
        raise SystemExit(
            f"No index found at {index_path}. Run `python -m rag.cli ingest` first."
        )
    return RagPipeline(JsonVectorStore.load(index_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Production RAG Service CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Build the index from the docs folder")
    p_ingest.add_argument("--docs", default=str(DEFAULT_DOCS))
    p_ingest.add_argument("--index", default=str(DEFAULT_INDEX))
    p_ingest.add_argument("--strategy", default="paragraph", choices=["paragraph", "fixed"])

    p_ask = sub.add_parser("ask", help="Ask a question against the index")
    p_ask.add_argument("question")
    p_ask.add_argument("--index", default=str(DEFAULT_INDEX))
    p_ask.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args(argv)

    if args.command == "ingest":
        index_path = Path(args.index)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        count = ingest(args.docs, index_path, strategy=args.strategy)
        print(f"Indexed {count} chunks from {args.docs} -> {index_path}")
        return 0

    if args.command == "ask":
        pipeline = _load_pipeline(Path(args.index))
        result = pipeline.ask(args.question, top_k=args.top_k)
        print(f"Question: {args.question}")
        print(f"\nAnswer: {result['answer']}")
        if result["citations"]:
            print("\nCitations:")
            for c in result["citations"]:
                print(f"  - {c['source']} (chunk {c['chunk_id']})")
        print("\nRetrieved:")
        print(json.dumps(result["results"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
