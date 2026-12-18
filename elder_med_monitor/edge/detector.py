"""物件偵測與手部關鍵點（Ultralytics YOLO11n / YOLO-World / YOLO-Pose）。

ultralytics 為選用相依套件；沒有安裝時，系統仍可用離線原型與模擬情境運作。
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import DetectorConfig
from ..schemas import Detection, Person
from .labels import OPEN_VOCAB_CLASSES, map_label

log = logging.getLogger(__name__)

# COCO 姿態關鍵點索引
LEFT_WRIST, RIGHT_WRIST = 9, 10


class FrameAnalyzer(Protocol):
    def analyze(self, frame: np.ndarray) -> tuple[list[Detection], list[Person]]: ...


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


class UltralyticsAnalyzer:
    """YOLO 物件偵測（YOLO11n 或 YOLO-World）＋ YOLO-Pose 手腕位置。"""

    def __init__(self, cfg: DetectorConfig | None = None):
        from ultralytics import YOLO

        self.cfg = cfg or DetectorConfig()
        if self.cfg.backend == "yolo-world":
            self.det_model = self._load_world()
        else:
            self.det_model = YOLO(self.cfg.yolo_model)
        self.pose_model = YOLO(self.cfg.pose_model)

    def _load_world(self):
        """YOLO-World 每次 set_classes 都要用 CLIP 算類別文字特徵（約 7 秒），結果固定。
        算一次後連同類別存成快取模型，之後直接載入（約 0.5 秒）；類別清單或權重改變時自動重算。"""
        from ultralytics import YOLO, YOLOWorld

        classes = list(OPEN_VOCAB_CLASSES.keys())
        src = Path(self.cfg.world_model)
        key = hashlib.sha1(json.dumps([src.name, src.stat().st_size if src.exists() else 0, classes]).encode()).hexdigest()[:12]
        cached = Path(self.cfg.cache_dir) / f"{src.stem}-classes-{key}.pt"
        if cached.exists():
            try:
                model = YOLO(str(cached))
                if list(model.names.values()) == classes:
                    return model
            except Exception as e:  # 快取損毀 → 重算
                log.warning("YOLO-World 快取無法使用（%s），重新建立", e)
        model = YOLOWorld(str(src))
        model.set_classes(classes)
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(cached))
        except Exception as e:
            log.warning("無法儲存 YOLO-World 快取：%s", e)
        return model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        res = self.det_model.predict(frame, imgsz=self.cfg.imgsz, device=self.cfg.device, verbose=False)[0]
        names = res.names
        out: list[Detection] = []
        if res.boxes is None:
            return out
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            raw = names[int(cls)]
            mapped = map_label(raw, self.cfg.backend)
            if mapped is None:
                continue
            label, cat = mapped
            out.append(Detection(label=label, category=cat, confidence=float(conf), bbox=tuple(xyxy), raw_label=raw))
        return out

    def pose(self, frame: np.ndarray) -> list[Person]:
        res = self.pose_model.predict(frame, imgsz=self.cfg.imgsz, device=self.cfg.device, verbose=False)[0]
        persons: list[Person] = []
        if res.keypoints is None or res.keypoints.data is None:
            return persons
        for kp in res.keypoints.data.tolist():  # 每人 17 x (x, y, conf)
            if len(kp) <= RIGHT_WRIST:
                continue
            persons.append(Person(left_wrist=tuple(kp[LEFT_WRIST]), right_wrist=tuple(kp[RIGHT_WRIST])))
        return persons

    def analyze(self, frame: np.ndarray) -> tuple[list[Detection], list[Person]]:
        return self.detect(frame), self.pose(frame)

    def warmup(self, height: int = 480, width: int = 640) -> None:
        """先用一張空白畫面跑一次。第一次辨識要初始化（CPU 上約 5 秒），
        先做掉，開始監測後第一幀就能正常辨識。"""
        self.analyze(np.zeros((height, width, 3), np.uint8))
