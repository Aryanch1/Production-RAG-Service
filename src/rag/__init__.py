"""Production RAG Service.

Offline-first retrieval augmented generation: document ingestion,
TF-IDF embeddings, a JSON vector store, cited extractive answers, a
Flask API, a CLI, and an eval harness. Optional Gemini and Pinecone
adapters activate only when their API keys are configured.
"""

__version__ = "1.0.0"
__author__ = "Aryanmouli Cherupalli"
