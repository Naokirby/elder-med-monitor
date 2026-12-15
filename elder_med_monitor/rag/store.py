"""向量資料庫：ChromaDB（本地執行）；另提供純 numpy 的記憶體版本作為備援。"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Protocol

import numpy as np

log = logging.getLogger(__name__)


class VectorStore(Protocol):
    def add(self, ids: list[str], embeddings: np.ndarray, documents: list[str], metadatas: list[dict]) -> None: ...

    def query(self, embedding: np.ndarray, n: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.emb: np.ndarray | None = None

    def add(self, ids, embeddings, documents, metadatas) -> None:
        self.ids.extend(ids)
        e = np.asarray(embeddings, dtype=np.float32)
        self.emb = e if self.emb is None else np.vstack([self.emb, e])

    def query(self, embedding, n):
        if self.emb is None or not self.ids:
            return []
        sims = self.emb @ np.asarray(embedding, dtype=np.float32)
        order = np.argsort(-sims)[:n]
        return [(self.ids[i], float(sims[i])) for i in order]

    def count(self) -> int:
        return len(self.ids)


class ChromaStore:
    """以 cosine 距離建立 collection；向量一律由外部 embedder 提供，不使用 Chroma 內建模型。

    - 記憶體模式（path 為空）：同一程序內的 EphemeralClient 共用同一個資料庫，
      因此每個實例使用「唯一的 collection 名稱」，避免第二個檢索器刪掉第一個的資料。
    - 持久化模式（有 path）：collection 名稱由呼叫端以「知識庫內容＋嵌入模型」雜湊決定，
      內容沒變就直接重用，不必每次重新嵌入。
    """

    def __init__(self, path: str = "", collection: str = "drug_food_interactions", reset: bool = False):
        import chromadb
        from chromadb.config import Settings

        settings = Settings(anonymized_telemetry=False, allow_reset=True)
        if path:
            self.client = chromadb.PersistentClient(path=path, settings=settings)
        else:
            self.client = chromadb.EphemeralClient(settings=settings)
            collection = f"{collection}-{uuid.uuid4().hex[:12]}"
        if reset:
            try:
                self.client.delete_collection(collection)
            except Exception:
                pass
        self.name = collection
        self.col = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, ids, embeddings, documents, metadatas) -> None:
        self.col.add(ids=ids, embeddings=np.asarray(embeddings).tolist(), documents=documents, metadatas=metadatas)

    def query(self, embedding, n):
        n = min(n, self.count())
        if n <= 0:
            return []
        r: dict[str, Any] = self.col.query(query_embeddings=[np.asarray(embedding).tolist()], n_results=n)
        # cosine 距離 → 相似度
        return [(i, 1.0 - float(d)) for i, d in zip(r["ids"][0], r["distances"][0])]

    def count(self) -> int:
        return self.col.count()


def make_store(kind: str = "chroma", path: str = "", collection: str = "drug_food_interactions") -> VectorStore:
    if kind == "memory":
        return MemoryStore()
    try:
        return ChromaStore(path=path, collection=collection)
    except Exception as e:
        log.warning("ChromaDB 無法使用（%s），改用 MemoryStore", e)
        return MemoryStore()
