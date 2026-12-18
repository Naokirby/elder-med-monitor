"""系統中各模組之間傳遞的資料結構。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

RISK_LEVELS = ("high", "medium", "low", "uncertain")
SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1, "uncertain": 0}


@dataclass
class Detection:
    """一個物件偵測結果。bbox 為像素座標 (x1, y1, x2, y2)。"""

    label: str                 # 正規化後的中文品項名，例如「柚子」「藥盒」
    category: str              # "food" | "medicine" | "hand" | "other"
    confidence: float
    bbox: tuple[float, float, float, float]
    raw_label: str = ""        # 偵測器原始類別名稱


@dataclass
class Person:
    """一個人的手腕關鍵點，(x, y, conf)；缺少時為 None。"""

    left_wrist: Optional[tuple[float, float, float]] = None
    right_wrist: Optional[tuple[float, float, float]] = None

    def wrists(self, min_conf: float = 0.3) -> list[tuple[float, float]]:
        out = []
        for w in (self.left_wrist, self.right_wrist):
            if w is not None and w[2] >= min_conf:
                out.append((float(w[0]), float(w[1])))
        return out


@dataclass
class TriggerEvent:
    """Edge Vision Trigger 的輸出：1 張關鍵影格＋偵測到的物品類別。"""

    frame_index: int
    timestamp: float
    interacted_label: str              # 手腕持續靠近的那個物品
    interacted_category: str
    detected_items: list[str]          # 關鍵影格中所有被偵測到的物品（去重）
    detected_foods: list[str]
    detected_medicines: list[str]
    min_distance: float                # 觸發當下手腕到物品的正規化距離
    keyframe: Optional[np.ndarray] = field(default=None, repr=False)
    bbox: Optional[tuple[float, float, float, float]] = None   # 關鍵影格中該物品的框（交叉確認用）

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("keyframe", None)
        return d


@dataclass
class Medication:
    name: str
    generic: str
    drug_class: str
    dose: str = ""
    schedule: str = ""


@dataclass
class ElderProfile:
    elder_id: str
    name: str
    age: int
    medications: list[Medication]
    living_alone: bool = False
    conditions: list[str] = field(default_factory=list)
    caregivers: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ElderProfile":
        if not isinstance(d, dict) or not d.get("elder_id"):
            raise ValueError("缺少 elder_id")
        meds = []
        for i, m in enumerate(d.get("medications", []), 1):
            missing = [k for k in ("name", "generic", "drug_class") if not m.get(k)]
            if missing:
                raise ValueError(f"第 {i} 筆用藥缺少欄位 {missing}")
            meds.append(Medication(**{k: m[k] for k in ("name", "generic", "drug_class", "dose", "schedule") if k in m}))
        return cls(
            elder_id=str(d["elder_id"]),
            name=d.get("name", ""),
            age=int(d.get("age", 0)),
            medications=meds,
            living_alone=bool(d.get("living_alone", False)),
            conditions=list(d.get("conditions", [])),
            caregivers=list(d.get("caregivers", [])),
        )


@dataclass
class Evidence:
    """RAG 檢索出的一條證據，eid 為 E1、E2…，供 VLM 引用。"""

    eid: str
    kb_id: str
    text: str
    food: str
    drug_class: str
    drugs: list[str]
    severity: str
    matched_medication: Optional[str]   # 命中的長者用藥（精確查詢）；None 表示沒有命中
    food_match: Optional[str]           # "direct"（同義）| "similar"（相似項目）| None
    query_item: Optional[str]           # 命中的偵測物品
    score: float

    @property
    def is_valid(self) -> bool:
        """有效證據：同時對上長者用藥與偵測到的物品（含相似項目）。"""
        return self.matched_medication is not None and self.food_match is not None

    def to_prompt_line(self) -> str:
        return f"[{self.eid}] {self.text}"


@dataclass
class RiskAssessment:
    risk_level: str
    reason: str
    evidence: list[str]
    model: str = ""
    refined_item: Optional[str] = None
    raw_output: Optional[str] = None

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        d = {"risk_level": self.risk_level, "reason": self.reason, "evidence": self.evidence}
        if self.refined_item:
            d["refined_item"] = self.refined_item
        d["model"] = self.model
        if include_raw:
            d["raw_output"] = self.raw_output
        return d
