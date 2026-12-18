"""交叉確認：要提醒前用第二個模型再看一次物品（用假模型測判斷規則，不需要 YOLO）。"""
import numpy as np

from elder_med_monitor.config import DetectorConfig
from elder_med_monitor.edge.verify import CrossCheck, CrossChecker, overlap_ratio, same_group
from elder_med_monitor.system import MonitoringSystem

IMG = np.zeros((480, 640, 3), np.uint8)
WINE_BOX = (324, 74, 481, 407)   # 實際誤報影像：YOLO-World 把手上的香蕉框成「酒」


class FakeChecker(CrossChecker):
    """detections() 回傳固定結果，代替 YOLO11n。"""

    def __init__(self, dets, **cfg):
        super().__init__(DetectorConfig(**cfg), model=object())
        self.dets = dets
        self.calls = 0

    def detections(self, image):
        self.calls += 1
        return self.dets


def test_groups_and_overlap():
    assert same_group("柚子", "柳橙") and same_group("酒", "瓶裝飲品") and not same_group("酒", "香蕉")
    assert overlap_ratio((407, 75, 481, 231), WINE_BOX) == 1.0       # 小框完全在大框內
    assert overlap_ratio((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_banana_inside_wine_box_is_contradiction():
    # 實際誤報影像上 YOLO11n 的結果：同一位置是香蕉（0.30）
    chk = FakeChecker([("香蕉", 0.30, (407, 75, 481, 231))]).check(IMG, "酒", WINE_BOX)
    assert chk.contradicted and chk.other_label == "香蕉"


def test_not_contradicted_when_same_group_low_conf_or_elsewhere():
    assert FakeChecker([("柳橙", 0.8, (100, 100, 200, 200))]).check(IMG, "柚子", (90, 90, 210, 210)).verdict == "consistent"
    assert FakeChecker([("瓶裝飲品", 0.6, WINE_BOX)]).check(IMG, "酒", WINE_BOX).verdict == "consistent"
    assert FakeChecker([("香蕉", 0.10, WINE_BOX)]).check(IMG, "酒", WINE_BOX).verdict == "no_info"       # 信心太低
    assert FakeChecker([("香蕉", 0.9, (0, 0, 50, 50))]).check(IMG, "酒", WINE_BOX).verdict == "no_info"   # 不同位置
    assert FakeChecker([]).check(IMG, "酒", WINE_BOX).verdict == "no_info"
    assert FakeChecker([("香蕉", 0.9, WINE_BOX)]).check(None, "酒", WINE_BOX).verdict == "no_info"      # 沒有影像
    # 同一位置同時看到同類與不同類 → 不算矛盾（寧可提醒）
    both = [("香蕉", 0.5, WINE_BOX), ("瓶裝飲品", 0.4, WINE_BOX)]
    assert not FakeChecker(both).check(IMG, "酒", WINE_BOX).contradicted


def _event(label, bbox=WINE_BOX):
    from elder_med_monitor.schemas import TriggerEvent

    return TriggerEvent(frame_index=1, timestamp=0.0, interacted_label=label, interacted_category="food",
                        detected_items=[label], detected_foods=[label], detected_medicines=[], min_distance=0.01,
                        keyframe=IMG.copy(), bbox=bbox)


def test_pipeline_downgrades_contradicted_alert(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    fake = FakeChecker([("香蕉", 0.30, (407, 75, 481, 231))])
    sysm = MonitoringSystem(profiles["elder_002"], test_cfg, notifier=notifier, verifier=fake)  # 李阿公：Warfarin
    res = sysm.handle_event(_event("酒"))
    assert res.assessment.risk_level == "uncertain" and "香蕉" in res.assessment.reason
    assert not any(n.audience in ("family", "elder") for n in res.notifications)   # 不提醒、不通知家人
    assert "cross_check" in res.timings_ms and fake.calls == 1


def test_pipeline_keeps_alert_when_confirmed_or_check_fails(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    ok = FakeChecker([("瓶裝飲品", 0.6, WINE_BOX)])
    res = MonitoringSystem(profiles["elder_002"], test_cfg, notifier=notifier, verifier=ok).handle_event(_event("酒"))
    assert res.assessment.risk_level in ("high", "medium")

    class Broken(FakeChecker):
        def detections(self, image):
            raise RuntimeError("模型壞了")

    res = MonitoringSystem(profiles["elder_002"], test_cfg, notifier=notifier,
                           verifier=Broken([])).handle_event(_event("酒"))
    assert res.assessment.risk_level in ("high", "medium")   # 確認失敗時維持原判斷（寧可提醒）


def test_no_check_for_low_risk_or_without_box(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    fake = FakeChecker([("香蕉", 0.9, WINE_BOX)])
    sysm = MonitoringSystem(profiles["elder_001"], test_cfg, notifier=notifier, verifier=fake)
    sysm.handle_event(_event("柳橙"))            # 王阿嬤拿柳橙：低風險，不用確認
    sysm.handle_event(_event("柚子", bbox=None))  # 沒有物品框（例如離線查詢）
    assert fake.calls == 0


def test_trigger_event_carries_bbox():
    from elder_med_monitor.edge.trigger import TriggerRule
    from elder_med_monitor.config import TriggerConfig
    from elder_med_monitor.schemas import Detection, Person

    rule = TriggerRule(TriggerConfig(consecutive_frames=2))
    det = Detection("酒", "food", 0.8, WINE_BOX)
    person = Person(left_wrist=(400.0, 200.0, 0.9))
    events = []
    for i in range(3):
        events += rule.update(i, float(i), (480, 640), [det], [person], IMG)
    assert events and events[0].bbox == WINE_BOX


# ---- 離線指令（offline --image）也交叉確認；通知紀錄標上來源 ----
def test_offline_with_bbox_is_cross_checked(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    fake = FakeChecker([("香蕉", 0.30, (407, 75, 481, 231))])
    sysm = MonitoringSystem(profiles["elder_002"], test_cfg, notifier=notifier, verifier=fake)
    assert sysm.analyze_offline(["酒"], IMG, bbox=WINE_BOX).assessment.risk_level == "uncertain"
    assert sysm.analyze_offline(["酒"], IMG).assessment.risk_level in ("high", "medium")  # --items 手動指定：沒有框，不確認
    assert fake.calls == 1


def test_notifications_record_source_and_item(test_cfg, profiles, tmp_path):
    import json

    from elder_med_monitor.notify.notifier import Notifier, source_kind

    assert [source_kind(s) for s in ("0", "1", "sim", "sim:pomelo_statin", "a.jpg", "b.PNG", "c.mp4")] == \
        ["camera", "camera", "sim", "sim", "image", "image", "video"]
    test_cfg.notify.channels = ("jsonl",)
    test_cfg.notify.source = "camera"
    sysm = MonitoringSystem(profiles["elder_002"], test_cfg, notifier=Notifier(test_cfg.notify))
    sysm.handle_event(_event("酒"))
    rows = [json.loads(line) for line in open(test_cfg.notify.jsonl_path, encoding="utf-8")]
    assert rows and all(r["source"] == "camera" and r["item"] == "酒" for r in rows)
