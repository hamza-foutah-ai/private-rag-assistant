# 🔒 Private RAG Assistant

**On-premise document Q&A in Arabic and English. Your files and questions never leave your server.**

Many organizations, especially in government, banking and healthcare, cannot send their documents to public AI services. This project runs the whole AI stack locally: an open-source LLM (Qwen 2.5) and a multilingual embedding model (BGE-M3) on Ollama, a vector database, and a FastAPI service, all started with one Docker command.

Upload PDF, Word or text files, then ask questions in Arabic or English. The assistant answers only from your documents and cites its sources.

![Demo: answers in English and Arabic with sources, and a refusal with no model call](docs/demo.png)

## Features

- **Fully private.** Models run locally with Ollama. The model server is not exposed outside Docker, and the app listens on `127.0.0.1` only.
- **Arabic and English.** It uses the multilingual BGE-M3 embeddings, Arabic-aware text splitting, and replies in the language of the question.
- **Grounded answers.** It answers only from retrieved context, with `[1]`, `[2]` citations, file names and page numbers. If nothing relevant is found, it says so instead of guessing, and the LLM is not called at all.
  - The relevance threshold (`MIN_SCORE=0.5`) was calibrated on real runs with BGE-M3. Relevant chunks scored 0.56–0.67, while an out-of-scope question ("What is the CEO's salary?") scored 0.44. So the refusal happens before the model call, in about 20 ms.
- **Reliability.**
  - A timeout on every model call.
  - Retries with exponential backoff for temporary errors.
  - An automatic fallback to a smaller model.
  - Health checks for the app, Ollama and the models.
  - Docker `restart: unless-stopped`.
  - A clear `503` when the model server is down, instead of a crash.
- **Security.**
  - An optional API key.
  - Allowed file types and a size limit for uploads.
  - Filename sanitizing that blocks path traversal.
  - A non-root container.
  - Chroma telemetry turned off.
- **Tested and measured.** 23 unit tests run against a fake Ollama server, so no GPU is needed. An evaluation script measures retrieval hit rate, answer accuracy and latency.

## Architecture

```
            ┌──────────── Docker (your machine / your server) ────────────┐
 Browser ──►│  FastAPI app ──► chunk + embed ──► ChromaDB (on disk)        │
  / API     │      │                                                       │
            │      └──► retrieve top-k ──► Ollama: Qwen 2.5 (+ fallback)    │
            └──────────────────────────────────────────────────────────────┘
```

| File | Role |
|---|---|
| `app/ingest.py` | Read PDF/DOCX/TXT/MD and split it into overlapping chunks |
| `app/llm.py` | Ollama client: embeddings, chat, retries, fallback, health |
| `app/store.py` | ChromaDB vector store (cosine similarity, persisted) |
| `app/rag.py` | The RAG pipeline: retrieve, build prompt, answer with sources |
| `app/main.py` | REST API and web UI |
| `eval/` | Evaluation questions and script |
| `tests/` | Unit and API tests |

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and about 10 GB of free disk space.

```bash
git clone https://github.com/hamza-foutah-ai/private-rag-assistant.git
cd private-rag-assistant
cp .env.example .env          # optional: change models or settings
docker compose up -d --build
```

The first start downloads the models (about 7 GB), which can take a while. Then open **http://localhost:8000**, upload the files in `sample_docs/`, and ask:

- *How many days of sick leave do I get?*
- *كم حرف لازم تكون كلمة المرور؟*

For a PC with 8 GB of RAM and no GPU, set `CHAT_MODEL=qwen2.5:3b` and `FALLBACK_MODEL=qwen2.5:1.5b` in `.env`.

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Status of Ollama, the models and the index |
| `POST` | `/documents` | Upload and index a file (`multipart/form-data`, field `file`) |
| `GET` | `/documents` | List indexed files |
| `DELETE` | `/documents/{name}` | Remove a file from the index |
| `POST` | `/ask` | `{"question": "..."}` returns the answer, sources, model and latency |

Interactive docs are at **http://localhost:8000/docs**.

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is the remote work policy?"}'
```

## Run the tests

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q
```

## Evaluate

With the app running and the sample documents uploaded:

```bash
python eval/run_eval.py
```

## Roadmap

- Hybrid search (BM25 + vectors) and a re-ranker
- OCR for scanned PDFs
- Streaming answers
- Per-user access control on documents
- Serving with vLLM for multi-user production loads

## License

MIT. Built by [Hamza Foutah](https://www.linkedin.com/in/hamza-foutah).
