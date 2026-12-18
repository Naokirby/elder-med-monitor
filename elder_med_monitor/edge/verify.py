"""交叉確認：要發出提醒前，用第二個模型（YOLO11n，COCO 類別）再看一次關鍵影格。

為什麼需要：YOLO-World 曾把手上的香蕉認成「酒」（信心 0.81，比正確認出香蕉時還高），
單靠提高信心門檻擋不住。YOLO11n 在同一位置看到的是「香蕉」。

規則（只在系統準備發出 high／medium 提醒時才跑，每次約 50 ms）：
- YOLO11n 在同一個物品框內，看到「明顯不同」的食物（信心 ≥ min_conf）→ 判為「互相矛盾」，
  這次不提醒，改記為無法確定。
- 看到同一種、或 COCO 分不出來的同類物品（例如柚子／柳橙、酒／瓶裝飲品）→ 不影響。
- 什麼都沒看到 → 不影響（YOLO11n 認得的食物很少，沒看到不代表錯）。

限制：門檻只用 1 張誤報影像校正過，真的拿酒瓶時會不會被誤擋，還沒有樣本可測。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..config import DetectorConfig
from .labels import COCO_CLASSES

log = logging.getLogger(__name__)

# COCO 模型分不出來的品項放同一組：彼此不算矛盾
_GROUPS = [
    {"柚子", "葡萄柚", "柳橙"},
    {"酒", "瓶裝飲品", "杯裝飲品", "咖啡", "牛奶"},
]


def same_group(a: str, b: str) -> bool:
    return a == b or any(a in g and b in g for g in _GROUPS)


def overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    """交集面積 ÷ 較小框的面積（一個框落在另一個框內時為 1）。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area if area > 0 else 0.0


@dataclass
class CrossCheck:
    verdict: str                     # "contradicted" | "consistent" | "no_info"
    other_label: Optional[str] = None
    other_conf: float = 0.0

    @property
    def contradicted(self) -> bool:
        return self.verdict == "contradicted"


class CrossChecker:
    def __init__(self, cfg: DetectorConfig | None = None, model=None):
        self.cfg = cfg or DetectorConfig()
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.cfg.yolo_model)
        return self._model

    def warmup(self) -> None:
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.cfg.imgsz, device=self.cfg.device,
                           verbose=False)

    def detections(self, image: np.ndarray) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        res = self.model.predict(image, imgsz=self.cfg.imgsz, device=self.cfg.device, verbose=False,
                                 conf=min(self.cfg.cross_check_conf, 0.25))[0]
        out = []
        if res.boxes is None:
            return out
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            mapped = COCO_CLASSES.get(str(res.names[int(cls)]).lower())
            if mapped and mapped[1] == "food":
                out.append((mapped[0], float(conf), tuple(xyxy)))
        return out

    def check(self, image: Optional[np.ndarray], label: str, bbox: Optional[Sequence[float]]) -> CrossCheck:
        if image is None or bbox is None:
            return CrossCheck("no_info")
        same, other = None, None
        for lab, conf, box in self.detections(image):
            if conf < self.cfg.cross_check_conf or overlap_ratio(box, bbox) < self.cfg.cross_check_overlap:
                continue
            if same_group(lab, label):
                same = same or (lab, conf)
            elif other is None or conf > other[1]:
                other = (lab, conf)
        if other is not None and same is None:
            return CrossCheck("contradicted", other[0], round(other[1], 2))
        if same is not None:
            return CrossCheck("consistent", same[0], round(same[1], 2))
        return CrossCheck("no_info")
