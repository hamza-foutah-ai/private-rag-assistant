"""FastAPI web server: the REST API plus a small web page."""
import logging
import re
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings
from .ingest import SUPPORTED
from .llm import LLMError, OllamaClient
from .rag import RAGService
from .store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).parent / "static"

app = FastAPI(
    title="Private RAG Assistant",
    description="On-premise document Q&A in Arabic and English. No data leaves the machine.",
    version="1.0.0",
)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_service() -> RAGService:
    s = get_settings()
    Path(s.data_dir, "uploads").mkdir(parents=True, exist_ok=True)
    llm = OllamaClient(
        base_url=s.ollama_url,
        chat_model=s.chat_model,
        fallback_model=s.fallback_model,
        embed_model=s.embed_model,
        timeout=s.request_timeout,
        max_retries=s.max_retries,
    )
    store = VectorStore(str(Path(s.data_dir, "chroma")))
    return RAGService(llm, store, s)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    key = get_settings().api_key
    if key and x_api_key != key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def safe_filename(name: str) -> str:
    """Keep letters (Arabic too), digits, dot, dash, space. Blocks '../' tricks."""
    name = Path(name or "file").name
    return re.sub(r"[^\w.\- ]", "_", name)[:120]


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health/live")
def live() -> dict:
    """Is the web server running? Used by the Docker health check."""
    return {"status": "ok"}


@app.get("/health")
def health(service: RAGService = Depends(get_service)) -> dict:
    """Is everything ready? Checks Ollama, the models and the database."""
    info = service.llm.health()
    ready = info.get("ollama") == "up" and all(info.get("models", {}).values())
    return {"status": "ok" if ready else "degraded", **info, "chunks_indexed": service.store.count()}


@app.post("/documents", dependencies=[Depends(require_api_key)])
async def upload(file: UploadFile = File(...), service: RAGService = Depends(get_service)) -> dict:
    name = safe_filename(file.filename)
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"Allowed file types: {', '.join(sorted(SUPPORTED))}")

    limit = get_settings().max_upload_mb * 1024 * 1024
    dest = Path(get_settings().data_dir, "uploads", name)
    size = 0
    with dest.open("wb") as out:
        while block := await file.read(1024 * 1024):
            size += len(block)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {get_settings().max_upload_mb} MB")
            out.write(block)

    try:
        chunks = service.ingest_file(dest, name)
    except LLMError as e:
        log.error("Indexing failed: %s", e)
        raise HTTPException(503, "The local model server is not available. Try again shortly.")
    if chunks == 0:
        raise HTTPException(422, "No text found in this file (is it a scanned image?)")
    return {"file": name, "chunks": chunks}


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_documents(service: RAGService = Depends(get_service)) -> dict:
    return {"documents": service.store.sources()}


@app.delete("/documents/{name}", dependencies=[Depends(require_api_key)])
def delete_document(name: str, service: RAGService = Depends(get_service)) -> dict:
    name = safe_filename(name)
    service.store.delete_source(name)
    Path(get_settings().data_dir, "uploads", name).unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/ask", dependencies=[Depends(require_api_key)])
def ask(req: AskRequest, service: RAGService = Depends(get_service)) -> dict:
    try:
        return service.ask(req.question.strip())
    except LLMError as e:
        log.error("Answer failed: %s", e)
        raise HTTPException(503, "The local model server is not available. Try again shortly.")
