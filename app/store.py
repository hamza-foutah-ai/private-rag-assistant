"""Vector database (ChromaDB), saved on disk so data survives restarts."""
from collections import Counter

import chromadb
from chromadb.config import Settings as ChromaSettings


class VectorStore:
    def __init__(self, path: str, collection: str = "documents"):
        # anonymized_telemetry=False: nothing is sent outside the machine.
        self._client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))
        # cosine distance: 0 = same meaning, 2 = opposite.
        self._col = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def add(self, ids: list[str], texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        self._col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def query(self, embedding: list[float], k: int) -> list[dict]:
        if self._col.count() == 0:
            return []
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=min(k, self._col.count()),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": text, "source": meta.get("source"), "page": meta.get("page"), "score": round(1 - dist, 4)})
        return hits

    def delete_source(self, source: str) -> None:
        self._col.delete(where={"source": source})

    def sources(self) -> dict[str, int]:
        """Return {file_name: number_of_chunks}."""
        metas = self._col.get(include=["metadatas"])["metadatas"]
        return dict(Counter(m["source"] for m in metas))

    def count(self) -> int:
        return self._col.count()
