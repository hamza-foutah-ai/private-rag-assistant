"""Talks to the local Ollama server.

Reliability features (good interview talking points):
- timeout on every request, so a stuck model never hangs the API
- retries with exponential backoff for temporary errors (network, 5xx, 429)
- fallback: if the main model fails, a smaller model answers instead
- health(): checks that Ollama is up and the models are downloaded
"""
import logging
import time

import httpx

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when Ollama cannot give an answer after all retries."""


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embed_model: str,
        fallback_model: str = "",
        timeout: float = 120,
        max_retries: int = 2,
        backoff: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ):
        self.chat_model = chat_model
        self.fallback_model = fallback_model
        self.embed_model = embed_model
        self.max_retries = max_retries
        self.backoff = backoff
        # `transport` lets the tests replace Ollama with a fake server.
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    def _post(self, path: str, payload: dict) -> dict:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post(path, json=payload)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code not in RETRYABLE_STATUS:
                    break  # e.g. 404 model not found: retrying will not help
            except httpx.TransportError as e:  # connection refused, timeout...
                last_error = e
            if attempt < self.max_retries:
                wait = self.backoff * (2**attempt)
                log.warning("Ollama %s failed (attempt %d), retrying in %.1fs: %s", path, attempt + 1, wait, last_error)
                time.sleep(wait)
        raise LLMError(f"Ollama {path} failed: {last_error}") from last_error

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Turn texts into vectors (lists of numbers) that capture their meaning."""
        data = self._post("/api/embed", {"model": self.embed_model, "input": texts})
        return data["embeddings"]

    def chat(self, messages: list[dict]) -> tuple[str, str]:
        """Return (answer, model_used). Tries the main model, then the fallback."""
        models = [m for m in (self.chat_model, self.fallback_model) if m]
        for model in models:
            try:
                data = self._post(
                    "/api/chat",
                    {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.1}},
                )
                if model != self.chat_model:
                    log.warning("Answered with fallback model %s", model)
                return data["message"]["content"], model
            except LLMError as e:
                log.error("Model %s failed: %s", model, e)
        raise LLMError("All chat models failed")

    def health(self) -> dict:
        try:
            response = self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError as e:
            return {"ollama": "down", "error": str(e)}
        installed = {m["name"] for m in response.json().get("models", [])}

        def has(model: str) -> bool:
            return model in installed or f"{model}:latest" in installed

        wanted = [m for m in (self.chat_model, self.fallback_model, self.embed_model) if m]
        return {"ollama": "up", "models": {m: has(m) for m in wanted}}
