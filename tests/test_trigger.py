"""模組一：Edge Vision Trigger。"""
import numpy as np
import pytest

from elder_med_monitor.config import TriggerConfig
from elder_med_monitor.edge.trigger import TriggerRule, normalized_distance, point_to_box_distance
from elder_med_monitor.schemas import Detection, Person

SHAPE = (480, 640)
POMELO = Detection("柚子", "food", 0.9, (100, 300, 200, 400))
PILL = Detection("藥盒", "medicine", 0.8, (400, 300, 500, 380))
CUP_OTHER = Detection("椅子", "other", 0.9, (0, 0, 50, 50))


def near(det):  # 物品中心
    x1, y1, x2, y2 = det.bbox
    return Person(right_wrist=((x1 + x2) / 2, (y1 + y2) / 2, 0.9))


FAR = Person(right_wrist=(620, 20, 0.9))


def feed(rule, seq, dets=(POMELO, PILL), frame=None):
    events = []
    for i, persons in enumerate(seq):
        events += rule.update(i, i / 30, SHAPE, list(dets), persons, frame)
    return events


def test_point_to_box_distance():
    assert point_to_box_distance(150, 350, (100, 300, 200, 400)) == 0
    assert point_to_box_distance(230, 350, (100, 300, 200, 400)) == 30
    assert point_to_box_distance(203, 404, (100, 300, 200, 400)) == pytest.approx(5)


def test_normalized_distance_is_resolution_independent():
    a = normalized_distance(230, 350, (100, 300, 200, 400), 640, 480)
    b = normalized_distance(460, 700, (200, 600, 400, 800), 1280, 960)
    assert a == pytest.approx(b)


def test_triggers_after_exactly_n_frames():
    rule = TriggerRule(TriggerConfig(consecutive_frames=5))
    events = []
    for i in range(5):
        ev = rule.update(i, i, SHAPE, [POMELO], [near(POMELO)])
        if i < 4:
            assert ev == []
        events += ev
    assert len(events) == 1
    assert events[0].interacted_label == "柚子"
    assert events[0].interacted_category == "food"


def test_streak_resets_when_hand_leaves():
    rule = TriggerRule(TriggerConfig(consecutive_frames=5))
    seq = [near(POMELO)] * 4 + [FAR] + [near(POMELO)] * 4
    assert feed(rule, [[p] for p in seq]) == []


def test_missing_wrist_does_not_trigger():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3))
    assert feed(rule, [[]] * 20) == []


def test_low_confidence_wrist_ignored():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3, min_wrist_conf=0.5))
    weak = Person(right_wrist=(150, 350, 0.2))
    assert feed(rule, [[weak]] * 10) == []


def test_low_confidence_detection_ignored():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3, min_det_conf=0.5))
    weak = Detection("柚子", "food", 0.3, POMELO.bbox)
    assert feed(rule, [[near(POMELO)]] * 10, dets=[weak]) == []


def test_non_target_category_ignored():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3))
    assert feed(rule, [[near(CUP_OTHER)]] * 10, dets=[CUP_OTHER]) == []


def test_long_hold_triggers_once_and_cooldown():
    cfg = TriggerConfig(consecutive_frames=5, cooldown_frames=50)
    rule = TriggerRule(cfg)
    seq = [[near(POMELO)]] * 40 + [[FAR]] * 3 + [[near(POMELO)]] * 10  # 冷卻期內再次碰觸
    assert len(feed(rule, seq)) == 1
    # 冷卻結束後再碰 → 可以再觸發
    rule2 = TriggerRule(TriggerConfig(consecutive_frames=5, cooldown_frames=10))
    seq2 = [[near(POMELO)]] * 6 + [[FAR]] * 20 + [[near(POMELO)]] * 6
    assert len(feed(rule2, seq2)) == 2


def test_event_lists_all_items_in_keyframe():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3))
    ev = feed(rule, [[near(PILL)]] * 3)
    assert len(ev) == 1
    e = ev[0]
    assert e.interacted_label == "藥盒" and e.interacted_category == "medicine"
    assert e.detected_foods == ["柚子"] and e.detected_medicines == ["藥盒"]


def test_exactly_one_keyframe_kept_and_released():
    rule = TriggerRule(TriggerConfig(consecutive_frames=4))
    frames = [np.full((480, 640, 3), i, np.uint8) for i in range(4)]
    events = []
    for i, f in enumerate(frames):
        events += rule.update(i, i, SHAPE, [POMELO], [near(POMELO)], f)
    assert len(events) == 1
    kf = events[0].keyframe
    assert isinstance(kf, np.ndarray) and kf.shape == (480, 640, 3)
    # 觸發規則內部不再持有任何影格
    assert all(s.best_frame is None for s in rule._streaks.values())


def test_two_hands_closest_wrist_used():
    rule = TriggerRule(TriggerConfig(consecutive_frames=3))
    p = Person(left_wrist=(620, 20, 0.9), right_wrist=(150, 350, 0.9))
    assert len(feed(rule, [[p]] * 3)) == 1


def test_threshold_boundary():
    # 手腕距離柚子框 40px；對角線 800 → 0.05
    p = Person(right_wrist=(240, 350, 0.9))
    assert len(feed(TriggerRule(TriggerConfig(consecutive_frames=3, distance_threshold=0.06)), [[p]] * 3)) == 1
    assert feed(TriggerRule(TriggerConfig(consecutive_frames=3, distance_threshold=0.04)), [[p]] * 3) == []


def test_fired_labels_while_hand_stays():
    from elder_med_monitor.config import TriggerConfig as TC
    from elder_med_monitor.schemas import Detection as D, Person as P

    rule = TriggerRule(TC(consecutive_frames=3))
    det = [D("香蕉", "food", 0.9, (100, 100, 200, 200))]
    hand = [P(right_wrist=(150, 150, 0.9))]
    for i in range(3):
        rule.update(i, i, (480, 640), det, hand)
    assert rule.fired_labels() == ["香蕉"] and rule.progress() == {}
    rule.update(3, 3, (480, 640), det, [])  # 手離開
    assert rule.fired_labels() == []
