"""筆電鏡頭展示：畫面疊圖與（不開鏡頭的）即時迴圈。"""
import time
from pathlib import Path

import numpy as np
import pytest

from elder_med_monitor.demo import Overlay, _wrap
from elder_med_monitor.edge.detector import ultralytics_available
from elder_med_monitor.schemas import Detection, Person
from elder_med_monitor.simulation import PILLBOX, POMELO, render_frame
from elder_med_monitor.system import MonitoringSystem


def test_overlay_draws_alert(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    sysm = MonitoringSystem(profiles["elder_demo"], test_cfg, notifier=notifier)
    img = render_frame([POMELO, PILLBOX], (170, 330))
    dets = [Detection(o.label, o.category, 0.9, o.bbox) for o in (POMELO, PILLBOX)]
    ps = [Person(right_wrist=(170, 330, 0.9))]
    ov = Overlay()
    before = ov.draw(img, dets, ps, sysm.trigger.progress(), 5, 0.06, 5.0)
    for i in range(5):
        for r in sysm.process_frame(i, time.time(), img.shape[:2], dets, ps, img):
            ov.set_alert(r)
    assert ov.alert is not None and ov.alert.assessment.risk_level == "high"
    after = ov.draw(img, dets, ps, sysm.trigger.progress(), 5, 0.06, 5.0)
    assert after.shape == img.shape and after.dtype == np.uint8
    assert not np.array_equal(before, after)  # 出現提醒橫幅


def test_progress_reports_streak(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    sysm = MonitoringSystem(profiles["elder_demo"], test_cfg, notifier=notifier)
    dets = [Detection("香蕉", "food", 0.9, (100, 100, 200, 200))]
    for i in range(3):
        sysm.process_frame(i, i, (480, 640), dets, [Person(right_wrist=(150, 150, 0.9))])
    assert sysm.trigger.progress() == {"香蕉": 3}


def test_demo_profile_interactions(chroma_retriever, profiles):
    from elder_med_monitor.vlm import RuleBasedReasoner

    p = profiles["elder_demo"]
    expect = {"香蕉": "medium", "柳橙": "low", "咖啡": "medium", "酒": "high", "柚子": "high", "蘋果": "uncertain"}
    for item, level in expect.items():
        ev = chroma_retriever.retrieve([item], p)
        assert RuleBasedReasoner().assess(None, p, [item], item, ev).risk_level == level, item


def test_wrap():
    assert _wrap("一二三四五", 2) == ["一二", "三四", "五"]
    assert len(_wrap("字" * 100, 5, max_lines=3)) == 3


@pytest.mark.yolo
@pytest.mark.skipif(not ultralytics_available(), reason="未安裝 ultralytics")
def test_run_demo_headless_on_image(test_cfg):
    import ultralytics

    from elder_med_monitor.demo import run_demo

    src = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
    test_cfg.save_keyframes = False
    res = run_demo(test_cfg, str(Path(__file__).resolve().parent.parent / "data/medications/elder_demo.json"),
                   source=str(src), window=False, max_frames=5)
    assert isinstance(res, list)

