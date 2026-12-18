"""模組二：Personalized RAG（個人化檢索）。

混合檢索：
1. 精確查詢：長者自己的用藥（generic 名稱／藥物類別）與知識庫規則做結構化比對。
2. 語意搜尋：以「偵測到的物品 × 每一種用藥」組成查詢句，對交互作用規則做向量檢索，
   並把相似項目（例如柳橙↔柚子）一併加入查詢。
最後依混合分數排序，取 top-k，標記為 E1、E2…
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..config import RAGConfig
from ..schemas import SEVERITY_RANK, ElderProfile, Evidence, Medication
from .embedder import Embedder, make_embedder
from .store import VectorStore, make_store

FOOD_DIRECT_BONUS = 1.0
FOOD_SIMILAR_BONUS = 0.5
DRUG_MATCH_BONUS = 1.0


@dataclass
class KBEntry:
    id: str
    food: str
    drug_class: str
    drugs: list[str]
    severity: str
    mechanism: str
    effect: str
    duration: str
    advice: str

    def text(self) -> str:
        return (
            f"{self.food} 與 {'/'.join(self.drugs)}（{self.drug_class}）交互作用；風險：{self.severity}；"
            f"機轉：{self.mechanism}；影響：{self.effect}；持續：{self.duration}；建議：{self.advice}"
        )


class FoodAliases:
    def __init__(self, synonyms: dict[str, list[str]], similar: dict[str, list[str]]):
        self.synonyms = synonyms
        self.similar = similar
        self._canon: dict[str, str] = {}
        for canon, alts in synonyms.items():
            self._canon[canon.lower()] = canon
            for a in alts:
                self._canon[a.lower()] = canon

    @classmethod
    def load(cls, path: str | Path) -> "FoodAliases":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d.get("synonyms", {}), d.get("similar", {}))

    def canonical(self, item: str) -> str:
        return self._canon.get(item.lower(), item)

    def expand(self, item: str) -> dict[str, str]:
        """回傳 {標準品項: "direct"|"similar"}。"""
        c = self.canonical(item)
        out = {c: "direct"}
        for s in self.similar.get(c, []) + self.similar.get(item, []):
            out.setdefault(self.canonical(s), "similar")
        return out


class PersonalizedRetriever:
    def __init__(
        self,
        cfg: RAGConfig | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ):
        self.cfg = cfg or RAGConfig()
        self.embedder = embedder or make_embedder(self.cfg.embedder)
        entries = self._load_kb(self.cfg.knowledge_base)
        self.store = store or make_store(self.cfg.store, self.cfg.chroma_path, self.collection_name(entries, self.embedder))
        self.aliases = FoodAliases.load(self.cfg.aliases)
        self.entries: dict[str, KBEntry] = {}
        self._built_with = self.embedder.name
        self.wait_for_embedder = True  # False：背景模型還沒載完時先只用精確查詢（即時模式）
        self.build(entries)

    @staticmethod
    def collection_name(entries: list[KBEntry], embedder: Embedder) -> str:
        """知識庫內容＋嵌入模型 → collection 名稱；內容或模型改變就會換一個新的 collection。"""
        h = hashlib.sha1(embedder.name.encode("utf-8"))
        for e in entries:
            h.update(e.text().encode("utf-8"))
        return f"ddi-{h.hexdigest()[:16]}"

    @staticmethod
    def _load_kb(path: str | Path) -> list[KBEntry]:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return [KBEntry(**e) for e in d["entries"]]

    def build(self, entries: Iterable[KBEntry]) -> None:
        entries = list(entries)
        self.entries = {e.id: e for e in entries}
        # 持久化資料庫已有相同內容（同一個雜湊名稱）時直接重用
        if self.store.count() == 0 and entries:
            docs = [e.text() for e in entries]
            self.store.add(
                ids=[e.id for e in entries],
                embeddings=self.embedder.embed(docs),
                documents=docs,
                metadatas=[
                    {"food": e.food, "drug_class": e.drug_class, "drugs": "|".join(e.drugs), "severity": e.severity}
                    for e in entries
                ],
            )

    # ---- 精確查詢：長者用藥 ----
    @staticmethod
    def match_medication(entry: KBEntry, meds: list[Medication]) -> Medication | None:
        for m in meds:
            if m.generic.lower() in (d.lower() for d in entry.drugs):
                return m
        return None

    def _check_embedder(self) -> bool:
        """回傳語意搜尋現在能不能用。

        背景載入的 BGE-M3 還沒載完時（wait_for_embedder=False）先不做語意搜尋、不等待：
        有效證據（同時對上長者用藥與食物）一律由精確查詢產生，語意搜尋只補充參考用的規則，
        所以風險判斷不受影響，提醒不必等模型載完（實測可省下約 20 秒）。
        背景載入最後改用了備援模型時，知識庫向量要用同一個模型重建。
        """
        if hasattr(self.embedder, "wait"):
            if not self.wait_for_embedder and not getattr(self.embedder, "ready", True):
                return False
            self.embedder.wait()
        if self.embedder.name != self._built_with:
            entries = list(self.entries.values())
            self.store = make_store("memory")
            self._built_with = self.embedder.name
            self.build(entries)
        return True

    def retrieve(self, detected_items: list[str], profile: ElderProfile, k: int | None = None) -> list[Evidence]:
        k = k or self.cfg.top_k
        semantic = self._check_embedder()
        # 物品擴充：同義（direct）＋相似（similar）
        expanded: dict[str, tuple[str, str]] = {}  # 標準品項 → (match_type, 原始偵測物品)
        for item in detected_items:
            for canon, mtype in self.aliases.expand(item).items():
                if canon not in expanded or (mtype == "direct" and expanded[canon][0] != "direct"):
                    expanded[canon] = (mtype, item)

        candidates: dict[str, float] = {}
        # 語意搜尋：「偵測到的物品」×「每一種用藥」
        meds = profile.medications or [Medication(name="", generic="", drug_class="")]
        queries = [
            f"{canon} 與 {med.name} {med.generic}（{med.drug_class}）交互作用" for canon in expanded for med in meds
        ]
        if queries and semantic:
            for vec in self.embedder.embed(queries):  # 一次批次嵌入
                for kb_id, sim in self.store.query(vec, n=max(k * 2, 8)):
                    candidates[kb_id] = max(candidates.get(kb_id, -1.0), sim)

        # 精確查詢：所有與長者用藥相符、且食物在擴充清單中的規則都必須納入
        for e in self.entries.values():
            if self.match_medication(e, profile.medications) and e.food in expanded:
                candidates.setdefault(e.id, 0.0)

        scored: list[Evidence] = []
        for kb_id, sim in candidates.items():
            e = self.entries[kb_id]
            med = self.match_medication(e, profile.medications)
            food_match, query_item = (expanded[e.food] if e.food in expanded else (None, None))
            score = sim
            score += DRUG_MATCH_BONUS if med else 0.0
            score += {"direct": FOOD_DIRECT_BONUS, "similar": FOOD_SIMILAR_BONUS}.get(food_match or "", 0.0)
            scored.append(
                Evidence(
                    eid="",
                    kb_id=e.id,
                    text=e.text(),
                    food=e.food,
                    drug_class=e.drug_class,
                    drugs=e.drugs,
                    severity=e.severity,
                    matched_medication=med.name if med else None,
                    food_match=food_match,
                    query_item=query_item,
                    score=round(score, 4),
                )
            )
        # 排序：命中層級（用藥＋食物）→ 風險等級 → 語意分數；讓最關鍵的有效證據排在 E1
        def tier(ev: Evidence) -> float:
            return (DRUG_MATCH_BONUS if ev.matched_medication else 0.0) + {
                "direct": FOOD_DIRECT_BONUS, "similar": FOOD_SIMILAR_BONUS}.get(ev.food_match or "", 0.0)

        scored.sort(key=lambda ev: (-tier(ev), -SEVERITY_RANK.get(ev.severity, 0), -ev.score, ev.kb_id))
        top = scored[:k]
        for i, ev in enumerate(top, 1):
            ev.eid = f"E{i}"
        return top
