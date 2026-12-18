"""模組一：Edge Vision Trigger 的觸發規則。

規則：手腕與（藥物或食物）的距離連續 N 幀低於門檻 → 視為一次互動。
- 只在記憶體中保留「目前連續區間內最好的 1 張影格」，不暫存影片（隱私）。
- 同一物品觸發後進入冷卻期，避免同一次動作重複提醒（低誤報）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..config import TriggerConfig
from ..schemas import Detection, Person, TriggerEvent


def point_to_box_distance(px: float, py: float, box: Sequence[float]) -> float:
    """點到矩形的歐氏距離；點在框內時為 0。"""
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def normalized_distance(px: float, py: float, box: Sequence[float], frame_w: int, frame_h: int) -> float:
    diag = math.hypot(frame_w, frame_h) or 1.0
    return point_to_box_distance(px, py, box) / diag


@dataclass
class _Streak:
    count: int = 0
    best_score: float = -1.0
    best_frame: Optional[np.ndarray] = None
    best_frame_index: int = -1
    best_ts: float = 0.0
    best_dets: list[Detection] = field(default_factory=list)
    best_distance: float = 1.0
    best_category: str = ""
    best_bbox: Optional[tuple[float, float, float, float]] = None
    fired: bool = False


class TriggerRule:
    def __init__(self, cfg: TriggerConfig | None = None):
        self.cfg = cfg or TriggerConfig()
        self._streaks: dict[str, _Streak] = {}
        self._cooldown_until: dict[str, int] = {}

    def reset(self) -> None:
        self._streaks.clear()
        self._cooldown_until.clear()

    def progress(self) -> dict[str, int]:
        """目前各物品的連續幀數（尚未觸發者），供即時畫面顯示。"""
        return {k: s.count for k, s in self._streaks.items() if not s.fired}

    def fired_labels(self) -> list[str]:
        """手還停在上面、已經觸發判斷過的物品（冷卻中，不會重複提醒）。"""
        return [k for k, s in self._streaks.items() if s.fired]

    def _closest_by_label(
        self, detections: list[Detection], persons: list[Person], w: int, h: int
    ) -> dict[str, tuple[float, Detection]]:
        """每個目標物品類別 → (最近的手腕距離, 該偵測框)。"""
        wrists = [p for person in persons for p in person.wrists(self.cfg.min_wrist_conf)]
        out: dict[str, tuple[float, Detection]] = {}
        if not wrists:
            return out
        for det in detections:
            if det.category not in self.cfg.target_categories or det.confidence < self.cfg.min_det_conf:
                continue
            d = min(normalized_distance(x, y, det.bbox, w, h) for x, y in wrists)
            if det.label not in out or d < out[det.label][0]:
                out[det.label] = (d, det)
        return out

    def update(
        self,
        frame_index: int,
        timestamp: float,
        frame_shape: tuple[int, int],
        detections: list[Detection],
        persons: list[Person],
        frame: Optional[np.ndarray] = None,
    ) -> list[TriggerEvent]:
        """處理一幀，回傳本幀產生的觸發事件（通常 0 或 1 個）。frame_shape=(h, w)。"""
        h, w = frame_shape
        close = {
            label: v
            for label, v in self._closest_by_label(detections, persons, w, h).items()
            if v[0] <= self.cfg.distance_threshold
        }

        # 不再靠近的物品：連續區間中斷
        for label in list(self._streaks):
            if label not in close:
                del self._streaks[label]

        events: list[TriggerEvent] = []
        for label, (dist, det) in close.items():
            if frame_index < self._cooldown_until.get(label, -1):
                continue
            st = self._streaks.setdefault(label, _Streak())
            if st.fired:
                continue
            st.count += 1
            # 關鍵影格挑選：距離越近、偵測信心越高越好；只保留 1 張
            score = det.confidence - dist
            if score > st.best_score:
                st.best_score = score
                st.best_frame = None if frame is None else frame.copy()
                st.best_frame_index = frame_index
                st.best_ts = timestamp
                st.best_dets = list(detections)
                st.best_distance = dist
                st.best_category = det.category
                st.best_bbox = tuple(det.bbox)
            if st.count >= self.cfg.consecutive_frames:
                st.fired = True
                self._cooldown_until[label] = frame_index + self.cfg.cooldown_frames
                events.append(self._make_event(label, st))
                st.best_frame = None  # 交出後立即釋放
        return events

    @staticmethod
    def _make_event(label: str, st: _Streak) -> TriggerEvent:
        def uniq(cat: str | None) -> list[str]:
            seen: list[str] = []
            for d in st.best_dets:
                if (cat is None or d.category == cat) and d.label not in seen:
                    seen.append(d.label)
            return seen

        return TriggerEvent(
            frame_index=st.best_frame_index,
            timestamp=st.best_ts,
            interacted_label=label,
            interacted_category=st.best_category,
            detected_items=[x for x in uniq(None)],
            detected_foods=uniq("food"),
            detected_medicines=uniq("medicine"),
            min_distance=round(st.best_distance, 4),
            keyframe=st.best_frame,
            bbox=st.best_bbox,
        )
