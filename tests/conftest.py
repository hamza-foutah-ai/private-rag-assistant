"""Shared test helpers. The tests never need a real Ollama server:
FakeOllama answers like Ollama does, with simple keyword-based vectors."""
import json
import re

import httpx
import pytest

from app.config import Settings
from app.llm import OllamaClient
from app.rag import RAGService
from app.store import VectorStore

VOCAB = ["leave", "sick", "remote", "expense", "password", "كلمة", "المرور", "حوادث", "اختراق"]


def fake_vector(text: str) -> list[float]:
    words = re.findall(r"\w+", text.lower())
    vec = [float(sum(1 for w in words if v in w)) for v in VOCAB]
    vec.append(0.01)  # never an all-zero vector
    return vec


class FakeOllama:
    """Plays the role of the Ollama HTTP server."""

    def __init__(self, fail_models: set[str] | None = None, status_on_fail: int = 500):
        self.fail_models = fail_models or set()
        self.status_on_fail = status_on_fail
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "main:latest"}, {"name": "small:latest"}, {"name": "embed:latest"}]})
        body = json.loads(request.content)
        self.calls.append((request.url.path, body["model"]))
        if body["model"] in self.fail_models:
            return httpx.Response(self.status_on_fail, json={"error": "boom"})
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [fake_vector(t) for t in body["input"]]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": f"answer from {body['model']} [1]"}})
        return httpx.Response(404)


def make_client(fake: FakeOllama, max_retries: int = 2) -> OllamaClient:
    return OllamaClient(
        base_url="http://ollama.test",
        chat_model="main",
        fallback_model="small",
        embed_model="embed",
        max_retries=max_retries,
        backoff=0,
        transport=httpx.MockTransport(fake),
    )


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama()


@pytest.fixture
def service(tmp_path, fake) -> RAGService:
    settings = Settings(data_dir=str(tmp_path), chunk_size=300, chunk_overlap=50, top_k=2, min_score=0.3)
    return RAGService(make_client(fake), VectorStore(str(tmp_path / "chroma")), settings)
