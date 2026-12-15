"""把三個模組串成完整流程：鏡頭 → 觸發 → 檢索 → 推理 → 通知。"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import SystemConfig
from .edge.trigger import TriggerRule
from .notify.notifier import Notification, Notifier
from .rag.retriever import PersonalizedRetriever
from .schemas import Detection, ElderProfile, Evidence, Person, RiskAssessment, TriggerEvent
from .vlm.backends import VLM, make_vlm

log = logging.getLogger(__name__)


class ProfileError(ValueError):
    """用藥檔案不存在或格式錯誤。"""


def load_profile(path: str | Path) -> ElderProfile:
    p = Path(path)
    if not p.is_file():
        raise ProfileError(f"找不到用藥檔案：{p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))  # 容許記事本存檔時的 BOM
    except json.JSONDecodeError as e:
        raise ProfileError(f"用藥檔案不是有效的 JSON：{p}（第 {e.lineno} 行：{e.msg}）") from e
    try:
        return ElderProfile.from_dict(data)
    except (KeyError, TypeError, ValueError) as e:
        raise ProfileError(f"用藥檔案欄位錯誤：{p}（{e}）") from e


def save_keyframe(cfg: SystemConfig, elder_id: str, event: TriggerEvent, keyframe: Optional[np.ndarray]) -> Optional[str]:
    """只存觸發當下的 1 張關鍵影格；save_keyframes=False 時完全不落地。"""
    if not cfg.save_keyframes or keyframe is None:
        return None
    import cv2

    d = Path(cfg.keyframe_dir)
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    p = d / f"{elder_id}_{stamp}_{event.interacted_label}_f{event.frame_index}.jpg"
    cv2.imencode(".jpg", keyframe)[1].tofile(str(p))  # tofile 支援中文路徑
    return str(p)


def event_items(event: TriggerEvent) -> list[str]:
    """觸發事件中要拿去檢索的食物：畫面中所有食物＋手正在接觸的食物（去重、保留順序）。"""
    extra = [event.interacted_label] if event.interacted_category == "food" else []
    return list(dict.fromkeys(event.detected_foods + extra))


@dataclass
class PipelineResult:
    event: Optional[TriggerEvent]
    evidence: list[Evidence]
    assessment: RiskAssessment
    notifications: list[Notification]
    timings_ms: dict[str, float] = field(default_factory=dict)
    keyframe_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.to_dict() if self.event else None,
            "evidence": [
                {"id": e.eid, "kb_id": e.kb_id, "food": e.food, "severity": e.severity,
                 "matched_medication": e.matched_medication, "food_match": e.food_match, "score": e.score}
                for e in self.evidence
            ],
            "assessment": self.assessment.to_dict(),
            "notifications": [{"audience": n.audience, "title": n.title, "message": n.message} for n in self.notifications],
            "timings_ms": self.timings_ms,
            "keyframe_path": self.keyframe_path,
        }


class MonitoringSystem:
    def __init__(
        self,
        profile: ElderProfile,
        cfg: SystemConfig | None = None,
        retriever: PersonalizedRetriever | None = None,
        vlm: VLM | None = None,
        notifier: Notifier | None = None,
    ):
        self.cfg = cfg or SystemConfig()
        self.profile = profile
        self.trigger = TriggerRule(self.cfg.trigger)
        self.retriever = retriever or PersonalizedRetriever(self.cfg.rag)
        self.vlm = vlm or make_vlm(self.cfg.vlm)
        self.notifier = notifier or Notifier(self.cfg.notify)

    # ---- 即時流程：逐幀餵入偵測結果 ----
    def process_frame(
        self, frame_index: int, timestamp: float, frame_shape: tuple[int, int],
        detections: list[Detection], persons: list[Person], frame: Optional[np.ndarray] = None,
    ) -> list[PipelineResult]:
        events = self.trigger.update(frame_index, timestamp, frame_shape, detections, persons, frame)
        return [self.handle_event(ev) for ev in events]

    def handle_event(self, event: TriggerEvent) -> PipelineResult:
        return self._assess(event, event_items(event), event.keyframe)

    # ---- 離線原型：一張圖片＋用藥清單（物品可由偵測器或手動提供）----
    def analyze_offline(self, items: list[str], image: Optional[np.ndarray] = None) -> PipelineResult:
        event = TriggerEvent(
            frame_index=0, timestamp=time.time(), interacted_label=items[0] if items else "",
            interacted_category="food", detected_items=items, detected_foods=items,
            detected_medicines=[], min_distance=0.0, keyframe=image,
        )
        return self._assess(event, items, image)

    def _assess(self, event: TriggerEvent, items: list[str], keyframe: Optional[np.ndarray]) -> PipelineResult:
        t0 = time.perf_counter()
        evidence = self.retriever.retrieve(items, self.profile)
        t1 = time.perf_counter()
        assessment = self.vlm.assess(keyframe, self.profile, event.detected_items, event.interacted_label, evidence)
        t2 = time.perf_counter()
        notes = self.notifier.dispatch(self.profile, event, assessment)
        t3 = time.perf_counter()
        kf_path = self._save_keyframe(event, keyframe)
        event.keyframe = None  # 處理完立即釋放影像
        return PipelineResult(
            event, evidence, assessment, notes,
            timings_ms={"rag": round((t1 - t0) * 1e3, 2), "vlm": round((t2 - t1) * 1e3, 2),
                        "notify": round((t3 - t2) * 1e3, 2), "total": round((t3 - t0) * 1e3, 2)},
            keyframe_path=kf_path,
        )

    def _save_keyframe(self, event: TriggerEvent, keyframe: Optional[np.ndarray]) -> Optional[str]:
        return save_keyframe(self.cfg, self.profile.elder_id, event, keyframe)
