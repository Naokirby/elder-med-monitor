"""文字嵌入。

- BGE-M3（多語言、支援中文）：規格書指定的模型，需 sentence-transformers 與約 2.2 GB 權重。
- HashingEmbedder：字元 n-gram 雜湊向量，免下載、可離線，作為無模型時的備援與單元測試用。
"""
from __future__ import annotations

import hashlib
import logging
import threading
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hashing-char-ngram"

    def __init__(self, dim: int = 1024, ngram: tuple[int, ...] = (1, 2, 3)):
        self.dim = dim
        self.ngram = ngram

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = "".join(text.lower().split())
        for n in self.ngram:
            for i in range(max(len(t) - n + 1, 0)):
                h = hashlib.md5(t[i : i + n].encode("utf-8")).digest()
                idx = int.from_bytes(h[:4], "little") % self.dim
                sign = 1.0 if h[4] & 1 else -1.0
                v[idx] += sign * (1.0 + 0.5 * (n - 1))
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


def _local_snapshot(repo_id: str) -> str | None:
    """已下載過的模型 → 本機資料夾路徑。從路徑載入完全不連網（居家離線、隱私）；沒有快取時回傳 None 改為下載。"""
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id, local_files_only=True)
    except Exception:
        log.info("本機沒有 %s 快取，將下載（約 2.2 GB）", repo_id)
        return None


class BGEM3Embedder:
    name = "BAAI/bge-m3"

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(_local_snapshot(model_name) or model_name, device=device)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class BackgroundEmbedder:
    """在背景執行緒載入 BGE-M3（約 20 秒），讓鏡頭不必等它就先開啟。

    BGE-M3 只有「觸發後查交互作用」時才用到；第一次 embed() 時若還沒載完才會等待。
    載入失敗時：kind="bge-m3" 拋出錯誤；kind="auto" 改用 HashingEmbedder（name 會跟著改變，
    檢索器據此發現向量來源不同並重建，不會拿兩種模型的向量互相比較）。
    """

    def __init__(self, kind: str = "auto"):
        self.kind = kind
        self._emb: Embedder | None = None
        self._err: Exception | None = None
        self._thread = threading.Thread(target=self._load, name="bge-m3-loader", daemon=True)
        self._thread.start()

    def _load(self) -> None:
        try:
            self._emb = BGEM3Embedder()
        except Exception as e:  # 未安裝或無法下載
            self._err = e

    @property
    def ready(self) -> bool:
        return not self._thread.is_alive()

    @property
    def name(self) -> str:
        return self._emb.name if self._emb is not None else BGEM3Embedder.name

    def wait(self) -> Embedder:
        if self._thread.is_alive():
            log.info("等待 BGE-M3 載入完成…")
            self._thread.join()
        if self._emb is None:
            if self.kind == "bge-m3":
                raise RuntimeError(f"BGE-M3 無法載入：{self._err}") from self._err
            log.warning("BGE-M3 無法載入（%s），改用 HashingEmbedder", self._err)
            self._emb = HashingEmbedder()
        return self._emb

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.wait().embed(texts)


_CACHE: dict[str, Embedder] = {}


def make_embedder(kind: str = "auto", background: bool = False) -> Embedder:
    """同一個程序內只載入一次模型。background=True 時 BGE-M3 在背景載入（即時模式用）。"""
    if kind in _CACHE:
        return _CACHE[kind]
    if background and kind in ("bge-m3", "auto"):
        emb = BackgroundEmbedder(kind)
        _CACHE[kind] = emb
        return emb
    if kind == "hashing":
        emb: Embedder = HashingEmbedder()
    elif kind in ("bge-m3", "auto"):
        try:
            emb = BGEM3Embedder()
        except Exception as e:  # 未安裝或無法下載
            if kind == "bge-m3":
                raise
            log.warning("BGE-M3 無法載入（%s），改用 HashingEmbedder", e)
            emb = HashingEmbedder()
    else:
        raise ValueError(f"未知的 embedder: {kind}")
    _CACHE[kind] = emb
    return emb
