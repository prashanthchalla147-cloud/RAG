# Local Llama 3 RAG — Code Description

This document describes the codebase, components, pipeline flow, how to run the project locally, and recent edits made while working on this repository.

## Purpose

- A small retrieval-augmented generation (RAG) starter that:
  - indexes local documents (PDF/TXT/MD/DOCX) into a persistent ChromaDB vector store,
  - computes embeddings using `sentence-transformers`,
  - retrieves relevant chunks for a user query,
  - sends context + question to a local Ollama-hosted Llama 3 model for generation,
  - exposes a CLI (`rag.py`) and a Streamlit UI (`app.py`).

## Key files and responsibilities

- `config.py` — central configuration and constants:
  - `DATA_DIR`, `CHROMA_DIR`, `EMBEDDING_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, reranking flags, etc.

- `document_loader.py` — file readers and discovery:
  - `discover_documents(folder)` yields supported files.
  - `load_document(path)` reads `.pdf`, `.docx`, `.txt`, `.md` and returns extracted text.

- `chunking.py` — chunking strategy:
  - `chunk_text(text, chunk_size, overlap)` cleans text, then splits by character windows while preferring natural boundaries (sentences, newlines) and returns overlapping chunks.

- `vector_store.py` — embeddings and Chroma helpers:
  - `get_embedding_model()` loads a `SentenceTransformer` model.
  - `embed_texts(texts)` encodes texts to vectors.
  - `get_collection()` opens/creates a persistent Chroma collection.
  - `query_documents(question, top_k, source_filter)` embeds the question, queries Chroma, optionally reranks with a Cross-Encoder, and returns matched documents with metadata and distances.

- `ingest.py` — ingestion pipeline entrypoint:
  - Discovers documents in `DATA_DIR`, loads each, chunks using `chunk_text`, computes embeddings via `embed_texts`, and upserts `ids`, `documents`, `metadatas`, and `embeddings` into the Chroma collection.
  - By default `ingest(reset=True)` clears the existing collection then rebuilds to avoid stale entries.

- `rag.py` — retrieval + LLM prompt logic:
  - `build_context(matches)` creates a single context string from retrieved chunks, including source and chunk indices.
  - `ask_ollama(question, context)` posts a chat payload to the Ollama HTTP API (`/api/chat`) and returns the model's response.
  - `answer_question(question, source_filter=None)` combines retrieval and calling the model to produce an answer and the retrieved matches.
  - `explain_answer_with_ollama(answer, context)` (added) requests a concise two-sentence explanation of the answer from the model using only the provided context.
  - CLI loop at the bottom of the file supports interactive Q&A.

- `app.py` — Streamlit UI:
  - Sidebar: shows indexed chunks count, allows file upload, and triggers ingestion.
  - Main: a chat interface; when user submits a question it calls `answer_question()` and displays the model answer and the retrieved context.
  - The app lazily imports and calls `explain_answer_with_ollama()` to display a concise two-line explanation under assistant responses.

- `requirements.txt` — Python dependencies used by the project (ChromaDB, sentence-transformers, pypdf, python-docx, streamlit, requests, etc.).

- `README.md` — setup, run instructions and troubleshooting notes (also present in the repo root).

## Pipeline flow (end-to-end)

1. Place documents into `data/`.
2. Run `python ingest.py`:
   - Documents are read and text extracted.
   - Text is split into overlapping chunks (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
   - Embeddings are computed (local `sentence-transformers` model).
   - Chunks, metadata and embeddings are stored in ChromaDB under `chroma_db/`.
3. Ask a question via CLI (`python rag.py`) or Streamlit UI (`streamlit run app.py`).
4. The question is embedded and the top matches are retrieved from ChromaDB.
5. The retrieved chunks are concatenated into a context and sent, with the question, to the Ollama chat API.
6. The model returns an answer. Optionally an additional request asks the model for a concise two-sentence explanation derived only from the retrieved context.

## How to run (copyable)

Install and activate a Python 3.11 venv, then:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Build the index:

```powershell
python ingest.py
```

Run the CLI QA:

```powershell
python rag.py
```

Run the Streamlit UI:

```powershell
streamlit run app.py
# then open http://localhost:8501
```

Note: Ollama must be running and the chosen model pulled. Example:

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

## Configuration

- Edit `config.py` to change `OLLAMA_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, embedding model, and Chroma settings.

## Recent edits made while working on this repository

- Added `explain_answer_with_ollama()` to `rag.py` to produce a concise two-sentence explanation for each generated answer.
- Updated `rag.py` to print the explanation in CLI mode.
- Updated `app.py` to display the concise explanation under assistant replies; changed the import of `explain_answer_with_ollama` to a lazy import inside the request handler to avoid import-time errors.

## Troubleshooting pointers

- If you see `Could not contact Ollama`, ensure Ollama is running and reachable at `OLLAMA_BASE_URL` (default `http://localhost:11434`) and that the model specified in `config.py` is installed.
- If ingestion is slow the first time, the embedding model is being downloaded. Subsequent runs reuse the cached model.
- If the Streamlit app fails to start, check port conflicts and that the virtual environment is activated.

## Suggested next changes (optional)

- Expose the two-line explanation as a structured field in API responses (if exposing a programmatic endpoint).
- Add unit tests for `chunk_text()` edge cases and `document_loader` readers.
- Make `ingest.py` incremental (skip already-indexed files) instead of always resetting.

---

File created: `CODE_DESCRIPTION.md` (project root)
