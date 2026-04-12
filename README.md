# PDF RAG (Qwen + LangGraph + LangChain)

A simple RAG project that supports:

- PDF upload and indexing
- Chunk-level metadata and deterministic IDs
- Qwen-based embeddings and generation through DashScope-compatible OpenAI API
- Retrieval pipeline with Dense + BM25 hybrid retrieval, RRF fusion, and qwen3 rerank
- English and Chinese question answering with citation-aware responses
- Citation-aware answer generation

## Project Layout

- `src/api/main.py`: FastAPI entry and endpoints
- `src/config/settings.py`: central runtime settings
- `src/ingest/`: PDF loading, chunking, indexing
- `src/retrieval/`: retrieval and rerank logic
- `src/graph/rag_graph.py`: LangGraph workflow
- `src/prompts/rag_prompts.py`: prompt templates
- `src/storage/`: metadata and vector storage wrappers
- `src/eval/`: retrieval/citation metrics
- `tests/`: unit tests

## Quick Start

1. Install dependencies:

```bash
pip install -e ".[dev]"
```

2. Copy environment template:

```bash
cp .env.example .env
```

3. Set required variables in `.env`:

- `QWEN_API_KEY`
- optional model/base URL settings
- keep `EMBEDDING_BATCH_SIZE=10` for DashScope compatibility
- if `QWEN_BASE_URL` is DashScope and `QWEN_EMBEDDING_MODEL=text-embedding-3`,
  the service auto-maps it to `text-embedding-v3`
- default retrieval flow:
  - `DENSE_RETRIEVAL_K`, `SPARSE_RETRIEVAL_K`
  - `RRF_K`, `RRF_FUSED_TOP_N`
  - `QWEN_RERANK_MODEL=qwen3-rerank`, `FINAL_TOP_K=8~12`

4. Run API:

```bash
uv run uvicorn src.api.main:app --reload
```

## API Endpoints

- `GET /`: built-in frontend UI
- `POST /documents/upload`: upload PDF file
- `GET /documents`: list uploaded documents
- `POST /documents/{doc_id}/index`: build chunks + embeddings + vectors
  - add `?force=true` to rebuild an already indexed document
- `POST /qa`: ask question in English or Chinese and receive answer with citations
- `GET /documents/{doc_id}/chunks`: inspect stored chunks

## Notes

- Default storage is local (`data/uploads`, `data/chroma`, `data/metadata.sqlite3`).
- Indexed files are persisted in the vector store and shown as `Indexed` in the UI.
- Retrieval thresholds and chunk parameters are configurable through environment variables.
- Sparse retrieval now includes lightweight CJK tokenization so Chinese PDF/QA flows work without an extra tokenizer package.

## Notes

<img width="2940" height="2136" alt="demo" src="https://github.com/user-attachments/assets/e780f9e6-375a-4c51-be6f-3bbda65de11f" />

