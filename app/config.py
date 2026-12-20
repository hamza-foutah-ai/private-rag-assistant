"""All settings come from environment variables, so nothing is hard-coded.

Change them in `.env` (see `.env.example`) without touching the code.
"""
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # Where Ollama runs. Inside Docker this is the "ollama" service.
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))

    # Main model, a smaller fallback model, and the embedding model.
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "qwen2.5:7b"))
    fallback_model: str = field(default_factory=lambda: _env("FALLBACK_MODEL", "qwen2.5:3b"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "bge-m3"))

    # Where uploaded files and the vector database are stored.
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "./data"))

    # Retrieval settings.
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.35")))

    # Reliability settings.
    request_timeout: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT", "120")))
    max_retries: int = field(default_factory=lambda: int(_env("MAX_RETRIES", "2")))

    # Security settings. Empty API_KEY means no key is required (local use).
    api_key: str = field(default_factory=lambda: _env("API_KEY", ""))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "20")))
