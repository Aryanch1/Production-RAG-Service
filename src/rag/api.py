"""Flask API for the RAG pipeline.

Endpoints:
    GET  /health  -> {"status": "ok", "chunks": <n>}
    POST /ask     -> {"question": "..."} returns a cited answer.

The index is built on first start if it does not exist yet, so the API
runs with a single command and no separate ingestion step.
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request

from .ingest import ingest
from .qa import RagPipeline
from .store import JsonVectorStore

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = BASE_DIR / "docs"
DEFAULT_INDEX = BASE_DIR / "data" / "index.json"


def _load_pipeline() -> RagPipeline:
    docs_dir = Path(os.environ.get("RAG_DOCS_DIR", DEFAULT_DOCS))
    index_path = Path(os.environ.get("RAG_INDEX_PATH", DEFAULT_INDEX))
    if not index_path.exists():
        index_path.parent.mkdir(parents=True, exist_ok=True)
        ingest(docs_dir, index_path)
    return RagPipeline(JsonVectorStore.load(index_path))


def create_app(pipeline: RagPipeline | None = None) -> Flask:
    app = Flask(__name__)
    rag = pipeline or _load_pipeline()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "chunks": len(rag.store)})

    @app.post("/ask")
    def ask():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Field 'question' is required."}), 400
        top_k = payload.get("top_k", 3)
        result = rag.ask(question, top_k=int(top_k))
        return jsonify({"question": question, **result})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
