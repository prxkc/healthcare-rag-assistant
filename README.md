# Healthcare Knowledge Assistant — RAG Backend

A production-grade, RAG-powered backend that helps clinicians retrieve medical guidelines and research summaries in **English and Japanese**. Built with FastAPI, FAISS, and sentence-transformers.

---

## Features

- **Multilingual ingestion** — Upload `.txt` documents in English or Japanese; language is auto-detected.
- **Semantic retrieval** — Query in either language and receive the top-3 most relevant document chunks with cosine similarity scores.
- **Bilingual generation** — Uses the Gemini API when `GEMINI_API_KEY` is set; falls back to a clearly-labelled mock response otherwise. Output language mirrors the query or can be overridden to `en`/`ja`.
- **API key auth** — All endpoints protected by `X-API-Key` header.
- **Containerised** — Docker image bakes in the embedding model for air-gapped deployments.
- **CI/CD** — GitHub Actions runs lint, tests, and a Docker build on every push.

---

## Quick Start

### 1. Clone & configure

```bash
git clone <repo-url>
cd healthcare-rag-assistant
cp .env.example .env
# Edit .env and set a real API_KEY
```

### 2. Run locally (no Docker)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### 3. Run with Docker Compose

```bash
docker compose up --build
```

The API is available at **http://localhost:8000**.

---

## API Reference

All endpoints require an `X-API-Key` header.

### `POST /ingest`

Upload a `.txt` document. The service detects the language, chunks the text, generates multilingual embeddings, and stores them in FAISS.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "X-API-Key: your-api-key" \
  -F "file=@guidelines.txt"
```

**Response:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "filename": "guidelines.txt",
  "detected_language": "en",
  "chunk_count": 4,
  "message": "Document ingested successfully."
}
```

### `POST /retrieve`

Query the knowledge base; returns the top-3 most relevant chunks with similarity scores.

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the HbA1c targets for type 2 diabetes?"}'
```

### `POST /generate`

Retrieve context and synthesise a clinical answer. Uses the Gemini API when `GEMINI_API_KEY` is configured; falls back to a clearly-labelled mock response otherwise.

```bash
curl -X POST http://localhost:8000/generate \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "First-line treatment for type 2 diabetes", "output_language": "ja"}'
```

### `GET /health`

Unauthenticated liveness probe. Returns `{"status": "ok"}`.

---

## Running Tests

```bash
pytest tests/ -v --cov=app --cov-report=term-missing --cov-report=xml:coverage.xml
```

Tests use an in-memory FAISS index and a mock translator — no network access required.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `API_KEY` | *(required)* | Secret key for `X-API-Key` header |
| `GEMINI_API_KEY` | *(optional)* | Enables real Gemini LLM; mock used when absent |
| `GEMINI_MODEL` | `gemini-flash-lite-latest` | Gemini model ID |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | HuggingFace model ID |
| `FAISS_INDEX_PATH` | `./data/faiss.index` | Path to persist the FAISS index |
| `FAISS_METADATA_PATH` | `./data/metadata.json` | Path to persist document metadata |
| `TOP_K` | `3` | Number of results to return |
| `TRANSLATION_BACKEND` | `mock` | `"mock"` or `"google"` |
| `CORS_ORIGINS` | `*` | Comma-separated list of allowed origins |

---

## Scalability, Modularity, and Future Improvements

**Scalability.** The current single-node architecture handles thousands of document chunks with sub-100 ms query latency using FAISS exact search (`IndexFlatIP`). To scale horizontally, the FAISS index and JSON metadata sidecar can be replaced by a managed vector database (Pinecone, Weaviate, Qdrant) that supports concurrent reads and writes across multiple container replicas — the `VectorStore.add()` and `VectorStore.search()` interface is unchanged, so only `vector_store.py` needs to be rewritten. Embedding inference can be offloaded to a dedicated GPU service (e.g., Triton Inference Server) as query volume grows, exposing the same `encode()` interface via gRPC. For very large corpora (>10M chunks), the `IndexFlatIP` should be migrated to `IndexIVFFlat` or `IndexHNSWFlat` to reduce query time from O(n) to O(log n) at a small recall cost.

**Modularity.** The layered architecture (routers → services → models) means each component is independently replaceable. The mock LLM generator in `services/generator.py` has a clearly marked integration point — swap `_generate_answer()` for a real call to `anthropic.Anthropic().messages.create()` or an OpenAI completion without touching any router code. The translation backend resolves at runtime from an environment variable, so adding an offline Helsinki-NLP neural translation model is a one-file change. The authentication dependency in `dependencies.py` can be swapped from static API keys to JWT Bearer tokens by changing the single `verify_api_key` function.

**Future Improvements.** (1) **Real LLM integration** — Replace the mock generator with Claude or GPT-4; add streaming via `StreamingResponse` for lower time-to-first-token. (2) **Document chunking quality** — Replace word-count chunking with sentence-level splitting using `pysbd` (language-aware) or a proper Japanese tokeniser (MeCab/SudachiPy) for better semantic boundaries. (3) **Re-ranking** — Add a cross-encoder re-ranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) between retrieval and generation to improve precision of the top-K results. (4) **Domain-specific embeddings** — Fine-tune the multilingual model on clinical corpora (PubMed, clinical guidelines) using contrastive learning to improve recall on medical terminology. (5) **Audit logging** — Persist every query and response with a timestamp and API key hash to a tamper-evident log store for HIPAA/GDPR compliance. (6) **Rate limiting** — Add per-key rate limiting middleware (e.g., `slowapi`) to prevent abuse. (7) **PDF/DOCX ingestion** — Extend the ingest router to accept PDF and DOCX via `pypdf2`/`python-docx`, keeping the embedding pipeline identical.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI App                          │
│  ┌──────────┐  ┌────────────┐  ┌─────────────────────────┐ │
│  │ /ingest  │  │ /retrieve  │  │       /generate         │ │
│  └────┬─────┘  └─────┬──────┘  └──────────┬──────────────┘ │
│       │              │                     │                │
│  ┌────▼──────────────▼─────────────────────▼─────────────┐  │
│  │              Services Layer                            │  │
│  │  EmbeddingService │ VectorStore │ LangDetect │ Generator│ │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │                                │
│                    ┌──────▼──────┐                         │
│                    │  FAISS idx  │  ← float32 vectors      │
│                    │  + JSON     │  ← doc metadata         │
│                    └─────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

All architectural decisions and their trade-offs are documented in the **Scalability, Modularity, and Future Improvements** section above.
