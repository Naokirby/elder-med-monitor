"""真實模型煙霧測試：YOLO11n、YOLO-Pose、YOLO-World（第一次執行會下載官方權重）。

沒有安裝 ultralytics 時自動略過。執行：pytest -m yolo
"""
from pathlib import Path

import numpy as np
import pytest

from elder_med_monitor.config import DetectorConfig, TriggerConfig
from elder_med_monitor.edge.detector import ultralytics_available
from elder_med_monitor.edge.trigger import TriggerRule

pytestmark = [pytest.mark.yolo, pytest.mark.skipif(not ultralytics_available(), reason="未安裝 ultralytics")]

MODELS = Path(__file__).resolve().parent.parent / "models"


def _asset(name):
    import cv2
    import ultralytics

    p = Path(ultralytics.__file__).parent / "assets" / name
    return cv2.imread(str(p))


def _cfg(backend):
    MODELS.mkdir(exist_ok=True)
    return DetectorConfig(
        backend=backend,
        yolo_model=str(MODELS / "yolo11n.pt"),
        pose_model=str(MODELS / "yolo11n-pose.pt"),
        world_model=str(MODELS / "yolov8s-worldv2.pt"),
    )


@pytest.fixture(scope="module")
def coco_analyzer():
    from elder_med_monitor.edge.detector import UltralyticsAnalyzer

    return UltralyticsAnalyzer(_cfg("yolo11n"))


def test_pose_finds_wrists(coco_analyzer):
    img = _asset("zidane.jpg")
    persons = coco_analyzer.pose(img)
    assert len(persons) >= 1
    assert any(p.wrists(0.3) for p in persons)


def test_detector_runs_on_cpu(coco_analyzer):
    dets = coco_analyzer.detect(_asset("bus.jpg"))
    assert isinstance(dets, list)  # bus.jpg 中沒有食物類別，重點是能在 CPU 上執行


def test_real_models_feed_trigger(coco_analyzer):
    img = _asset("zidane.jpg")
    dets, persons = coco_analyzer.analyze(img)
    rule = TriggerRule(TriggerConfig(consecutive_frames=3))
    for i in range(3):
        rule.update(i, i, img.shape[:2], dets, persons, img)  # 能串接即可，不要求觸發


def test_yolo_world_open_vocab():
    from elder_med_monitor.edge.detector import UltralyticsAnalyzer

    a = UltralyticsAnalyzer(_cfg("yolo-world"))
    dets = a.detect(np.full((480, 640, 3), 200, np.uint8))
    assert isinstance(dets, list)


def test_yolo_world_class_cache(tmp_path):
    """YOLO-World 類別快取：第一次建立、第二次直接載入，偵測結果相同。"""
    from elder_med_monitor.edge.detector import UltralyticsAnalyzer
    from elder_med_monitor.edge.labels import OPEN_VOCAB_CLASSES

    cfg = _cfg("yolo-world")
    cfg.cache_dir = str(tmp_path)
    img = _asset("bus.jpg")
    a1 = UltralyticsAnalyzer(cfg)
    files = list(tmp_path.glob("*.pt"))
    assert len(files) == 1
    a2 = UltralyticsAnalyzer(cfg)
    assert list(a2.det_model.names.values()) == list(OPEN_VOCAB_CLASSES)
    d1 = [(d.label, round(d.confidence, 3)) for d in a1.detect(img)]
    d2 = [(d.label, round(d.confidence, 3)) for d in a2.detect(img)]
    assert d1 == d2


def test_warmup_runs_on_blank_frame(coco_analyzer):
    """暖機：空白畫面跑一次，不會出錯，也不會偵測到人。"""
    coco_analyzer.warmup()
    _dets, persons = coco_analyzer.analyze(np.zeros((480, 640, 3), np.uint8))
    assert persons == []
