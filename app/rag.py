"""The RAG pipeline: Retrieval-Augmented Generation.

1. Ingest: file -> chunks -> embeddings -> vector store
2. Ask:    question -> embedding -> find closest chunks -> send them with
           the question to the model -> answer with source numbers
"""
import hashlib
import logging
import re
import time
from pathlib import Path

from .config import Settings
from .ingest import chunk_text, load_pages
from .llm import OllamaClient
from .store import VectorStore

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a private document assistant for an organization.\n"
    "Rules:\n"
    "1. Answer ONLY using the numbered context below. Do not use outside knowledge.\n"
    "2. If the answer is not in the context, say you could not find it in the documents.\n"
    "3. Reply in the same language as the question (Arabic or English).\n"
    "4. After each fact, cite its source number like [1] or [2]."
)

NOT_FOUND = {
    "ar": "لم أجد إجابة لهذا السؤال في المستندات المرفوعة.",
    "en": "I could not find an answer to this question in the uploaded documents.",
}

_ARABIC = re.compile(r"[\u0600-\u06FF]")
EMBED_BATCH = 32


def detect_language(text: str) -> str:
    return "ar" if _ARABIC.search(text) else "en"


class RAGService:
    def __init__(self, llm: OllamaClient, store: VectorStore, settings: Settings):
        self.llm = llm
        self.store = store
        self.settings = settings

    def ingest_file(self, path: Path, source: str) -> int:
        """Index one file. Uploading the same name again replaces the old version."""
        chunks: list[str] = []
        metas: list[dict] = []
        for page, text in load_pages(path):
            for chunk in chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap):
                chunks.append(chunk)
                metas.append({"source": source, **({"page": page} if page else {})})
        if not chunks:
            return 0

        embeddings: list[list[float]] = []
        for i in range(0, len(chunks), EMBED_BATCH):
            embeddings.extend(self.llm.embed(chunks[i : i + EMBED_BATCH]))

        ids = [hashlib.sha1(f"{source}:{i}:{c}".encode()).hexdigest() for i, c in enumerate(chunks)]
        self.store.delete_source(source)
        self.store.add(ids, chunks, embeddings, metas)
        log.info("Indexed %s: %d chunks", source, len(chunks))
        return len(chunks)

    def build_context(self, hits: list[dict]) -> str:
        parts = []
        for i, h in enumerate(hits, start=1):
            where = h["source"] + (f", page {h['page']}" if h.get("page") else "")
            parts.append(f"[{i}] ({where})\n{h['text']}")
        return "\n\n".join(parts)

    def ask(self, question: str) -> dict:
        start = time.perf_counter()
        q_vector = self.llm.embed([question])[0]
        hits = [h for h in self.store.query(q_vector, self.settings.top_k) if h["score"] >= self.settings.min_score]

        if not hits:  # do not let the model guess when nothing relevant was found
            return {
                "answer": NOT_FOUND[detect_language(question)],
                "sources": [],
                "model": None,
                "latency_ms": int((time.perf_counter() - start) * 1000),
            }

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{self.build_context(hits)}\n\nQuestion: {question}"},
        ]
        answer, model = self.llm.chat(messages)
        return {
            "answer": answer.strip(),
            "sources": [
                {"n": i, "source": h["source"], "page": h.get("page"), "score": h["score"], "preview": h["text"][:200]}
                for i, h in enumerate(hits, start=1)
            ],
            "model": model,
            "latency_ms": int((time.perf_counter() - start) * 1000),
        }
