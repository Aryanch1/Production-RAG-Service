# Production RAG Service

A retrieval-augmented generation (RAG) service that answers questions from a
folder of documents and **cites the exact source file and chunk** for every
answer. It runs **fully offline with zero API keys**: embeddings are local
TF-IDF, the vector store is a single JSON file, and answers are composed
extractively from the retrieved text, so an answer can never contain facts
that are not in the documents.

Optional adapters for Gemini embeddings/answers and a Pinecone vector store
are included and activate only when their API keys are configured.

## What it does

- Ingests `.txt` and `.md` documents from `docs/` (three sample documents on
  REST API design, database indexing, and software testing are included).
- Chunks documents with two switchable strategies (fixed-size windows and
  paragraph-based) and ships a script that compares them on real questions.
- Embeds chunks locally with a TF-IDF embedder (word unigrams + bigrams,
  sublinear TF, smoothed IDF, L2-normalized vectors) — no network, no keys,
  fully deterministic.
- Stores vectors in a JSON index and retrieves the top-k chunks by cosine
  similarity.
- Answers questions through a Flask API (`POST /ask`, `GET /health`) or a CLI,
  always returning citations.
- Measures itself: an eval harness scores retrieval hit rate and top-1
  accuracy against a labeled question set.

## Architecture

```
docs/*.md, docs/*.txt
        |
        v
  chunking.py  ---- fixed-size or paragraph strategy
        |
        v
  embeddings.py  --- TF-IDF embedder (fit on the chunk corpus)
        |
        v
  store.py  -------- JsonVectorStore -> data/index.json
        |
        v
  qa.py  ----------- retrieve top-k -> extractive composer -> cited answer
        |
        +--> api.py   (Flask: GET /health, POST /ask)
        +--> cli.py   (python -m rag.cli ask "...")
        +--> eval/run_eval.py  (hit rate against labeled questions)

  adapters.py ------ OPTIONAL: Gemini embeddings/answers, Pinecone store
                     (only used when GEMINI_API_KEY / PINECONE_API_KEY are set)
```

Design choices worth noting:

- **Extractive answers by default.** The composer returns the best-matching
  sentences from the retrieved chunks verbatim, each with a citation. If no
  sentence shares a content word with the question, the service honestly
  replies that it could not find an answer instead of guessing.
- **Brute-force cosine search.** For a small corpus a linear scan over a JSON
  file is fast, dependency-free, and makes the whole index inspectable in a
  text editor. The Pinecone adapter mirrors the same interface for scale.
- **Deterministic eval.** Because TF-IDF retrieval has no randomness, the eval
  numbers below reproduce exactly on every run.

## Run it locally

```bash
# 1. Clone and enter the project
git clone <your-fork-url> production-rag-service
cd production-rag-service

# 2. Create a virtual environment and install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 3. Build the index from the sample documents
python -m rag.cli ingest
# -> Indexed 18 chunks from .../docs -> .../data/index.json

# 4a. Ask a question from the CLI
python -m rag.cli ask "Which HTTP status code means a new resource was created?"

# 4b. Or start the API
python -m rag.api            # serves on http://127.0.0.1:5000
```

The API also builds the index automatically on first start if
`data/index.json` does not exist yet.

## API usage

Health check:

```bash
curl http://127.0.0.1:5000/health
```

```json
{"chunks": 18, "status": "ok"}
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:5000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the testing pyramid?"}'
```

Real response captured from a local run:

```json
{
  "question": "What is the testing pyramid?",
  "answer": "The testing pyramid is a way of thinking about how many tests of each kind a project should have. The base of the pyramid is a large number of fast unit tests, the middle is a smaller number of integration tests, and the top is a very small number of slow end-to-end tests. The pyramid shape keeps the whole test suite fast and reliable.",
  "citations": [
    {"source": "software-testing.md", "chunk_id": "software-testing.md#1"}
  ],
  "results": [
    {"source": "software-testing.md", "chunk_id": "software-testing.md#1", "score": 0.2574},
    {"source": "software-testing.md", "chunk_id": "software-testing.md#0", "score": 0.1519},
    {"source": "rest-api-design.md", "chunk_id": "rest-api-design.md#2", "score": 0.0567}
  ]
}
```

A missing `question` field returns `400` with
`{"error": "Field 'question' is required."}`.

## CLI usage

```bash
python -m rag.cli ingest [--docs docs] [--index data/index.json] [--strategy paragraph|fixed]
python -m rag.cli ask "What is a covering index?" [--top-k 3]
```

Real CLI output:

```
Question: Which HTTP status code means a new resource was created?

Answer: A 201 status code means a new resource was created. A 400 status code
means the client sent a bad request, a 404 status code means the resource was
not found, and a 500 status code means the server failed. A 200 status code
means the request succeeded.

Citations:
  - rest-api-design.md (chunk rest-api-design.md#2)
```

## Chunking comparison

`python scripts/compare_chunking.py` measures both strategies on the eval
question set:

```
strategy  | chunks | avg chars | hit rate@3 | top-1
----------+--------+-----------+------------+------
fixed     | 11     | 435       | 100%       | 100%
paragraph | 18     | 242       | 100%       | 100%
```

Both strategies retrieve perfectly on this small, well-separated corpus.
Paragraph chunking produces more, smaller chunks (one per paragraph), which
keeps each retrieved chunk on a single topic; fixed-size chunking produces
fewer, larger chunks that can mix topics at the boundaries. Paragraph is the
default.

## Eval results

`python eval/run_eval.py` scores retrieval against 10 labeled questions in
`eval/questions.json` (a hit means the expected source document appears in the
top 3 retrieved chunks). Real output from a local run:

```
Eval: 10 questions, strategy=paragraph, top_k=3
Chunks indexed: 18
Retrieval hit rate (expected source in top 3): 10/10 = 100%
Top-1 accuracy: 100%
Misses: none
```

The fixed-size strategy scores the same on this set
(`python eval/run_eval.py --strategy fixed`: 11 chunks, hit rate 100%,
top-1 accuracy 100%).

## Tests

```bash
python -m pytest
# 19 passed
```

The suite covers both chunking strategies, TF-IDF similarity behavior,
retrieval returning the right source for known questions, cited answers,
honest "not found" answers, and the eval scoring function itself.

## Optional hosted adapters

Nothing below is required. The core pipeline never reads these variables.

| Variable | Adapter |
| --- | --- |
| `GEMINI_API_KEY` | `rag.adapters.GeminiEmbedder` / `GeminiAnswerer` |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | `rag.adapters.PineconeStore` |

Install the extra SDKs with `pip install -e ".[hosted]"`.

## Project structure

```
production-rag-service/
├── docs/                  # sample documents (REST APIs, indexing, testing)
├── src/rag/
│   ├── chunking.py        # fixed-size and paragraph chunking strategies
│   ├── embeddings.py      # local TF-IDF embedder + cosine similarity
│   ├── store.py           # JSON vector store with top-k search
│   ├── ingest.py          # docs -> chunks -> embeddings -> index
│   ├── qa.py              # retrieval + extractive cited answer composer
│   ├── api.py             # Flask API (GET /health, POST /ask)
│   ├── cli.py             # python -m rag.cli ingest | ask
│   └── adapters.py        # OPTIONAL Gemini / Pinecone adapters
├── eval/
│   ├── questions.json     # 10 labeled question / expected-source pairs
│   └── run_eval.py        # retrieval hit-rate harness
├── scripts/
│   └── compare_chunking.py
├── tests/                 # pytest suite (19 tests)
├── data/                  # generated index.json (git-ignored)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Author

Aryanmouli Cherupalli

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Aryanmouli Cherupalli.
