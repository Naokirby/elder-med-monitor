"""合成情境：在沒有真實影片時，產生「偵測結果＋手腕軌跡＋示意影格」來測試觸發與整個流程。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from .schemas import Detection, Person

W, H = 640, 480

# 中文品項 → 示意圖用的英文字與顏色（OpenCV 無法直接畫中文）
_DRAW = {
    "柚子": ("POMELO", (60, 200, 230)), "柳橙": ("ORANGE", (0, 140, 255)), "蘋果": ("APPLE", (40, 40, 220)),
    "菠菜": ("SPINACH", (40, 160, 40)), "牛奶": ("MILK", (240, 240, 240)), "酒": ("WINE", (80, 0, 120)),
    "咖啡": ("COFFEE", (30, 60, 100)), "香蕉": ("BANANA", (60, 230, 255)), "藥盒": ("PILLBOX", (200, 120, 60)),
}


@dataclass
class SceneObject:
    label: str
    category: str
    bbox: tuple[float, float, float, float]
    confidence: float = 0.85


@dataclass
class Scenario:
    name: str
    description: str
    elder_file: str
    objects: list[SceneObject]
    wrist_track: list[Optional[tuple[float, float]]]   # 每幀右手腕位置；None 表示姿態沒偵測到
    expect_trigger: bool
    expect_risk: Optional[str] = None                  # 觸發時預期的風險等級
    expect_trigger_count: int = field(default=-1)      # -1 表示 expect_trigger 為 True 時應為 1

    def frames(self, render: bool = True) -> Iterator[tuple[int, float, np.ndarray | None, list[Detection], list[Person]]]:
        for i, wrist in enumerate(self.wrist_track):
            dets = [Detection(o.label, o.category, o.confidence, o.bbox, raw_label=o.label) for o in self.objects]
            persons = [Person(right_wrist=(wrist[0], wrist[1], 0.9))] if wrist else []
            img = render_frame(self.objects, wrist) if render else None
            yield i, i / 30.0, img, dets, persons


def render_frame(objects: list[SceneObject], wrist: Optional[tuple[float, float]]) -> np.ndarray:
    import cv2

    img = np.full((H, W, 3), (205, 215, 225), np.uint8)
    cv2.rectangle(img, (0, 300), (W, H), (120, 150, 180), -1)  # 桌面
    for o in objects:
        x1, y1, x2, y2 = map(int, o.bbox)
        text, color = _DRAW.get(o.label, (o.label.encode("ascii", "ignore").decode() or "ITEM", (150, 150, 150)))
        if o.category == "medicine":
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        else:
            cv2.ellipse(img, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, color, -1)
        cv2.putText(img, text, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    if wrist:
        cv2.circle(img, (int(wrist[0]), int(wrist[1])), 10, (0, 0, 255), -1)
        cv2.putText(img, "wrist", (int(wrist[0]) + 12, int(wrist[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return img


def _approach(target: tuple[float, float], hold: int, start=(320.0, 60.0), steps: int = 8, leave: int = 6):
    """手從畫面上方移到目標、停留 hold 幀、再離開。"""
    track: list[Optional[tuple[float, float]]] = []
    for s in range(steps):
        t = s / steps
        track.append((start[0] + (target[0] - start[0]) * t, start[1] + (target[1] - start[1]) * t))
    track += [target] * hold
    for s in range(1, leave + 1):
        t = s / leave
        track.append((target[0] + (start[0] - target[0]) * t, target[1] + (start[1] - target[1]) * t))
    return track


POMELO = SceneObject("柚子", "food", (120, 320, 220, 410))
ORANGE = SceneObject("柳橙", "food", (120, 330, 190, 400))
APPLE = SceneObject("蘋果", "food", (120, 330, 190, 400))
SPINACH = SceneObject("菠菜", "food", (120, 320, 240, 400))
MILK = SceneObject("牛奶", "food", (130, 290, 190, 410))
WINE = SceneObject("酒", "food", (140, 260, 180, 410))
COFFEE = SceneObject("咖啡", "food", (130, 340, 190, 400))
PILLBOX = SceneObject("藥盒", "medicine", (420, 350, 520, 400), 0.8)


def _c(o: SceneObject) -> tuple[float, float]:
    return ((o.bbox[0] + o.bbox[2]) / 2, (o.bbox[1] + o.bbox[3]) / 2)


def default_scenarios() -> list[Scenario]:
    e1, e2, e3 = "elder_001.json", "elder_002.json", "elder_003.json"
    return [
        Scenario("pomelo_statin", "服用降血脂藥的長者拿起柚子（規格書典型情境）", e1,
                 [POMELO, PILLBOX], _approach(_c(POMELO), 12), True, "high"),
        Scenario("pick_pill_pomelo_on_table", "長者拿藥盒，桌上有柚子", e1,
                 [POMELO, PILLBOX], _approach(_c(PILLBOX), 12), True, "high"),
        Scenario("orange_statin", "服用降血脂藥的長者拿柳橙（與柚子區分）", e1,
                 [ORANGE, PILLBOX], _approach(_c(ORANGE), 12), True, "low"),
        Scenario("apple_no_evidence", "拿蘋果，知識庫無相關證據", e1,
                 [APPLE, PILLBOX], _approach(_c(APPLE), 12), True, "uncertain"),
        Scenario("spinach_warfarin", "服用抗凝血劑的長者拿菠菜", e2,
                 [SPINACH], _approach(_c(SPINACH), 12), True, "medium"),
        Scenario("milk_levothyroxine", "服用甲狀腺素的長者拿牛奶", e2,
                 [MILK], _approach(_c(MILK), 12), True, "medium"),
        Scenario("wine_lorazepam", "服用安眠藥的長者拿酒", e3,
                 [WINE], _approach(_c(WINE), 12), True, "high"),
        Scenario("coffee_alendronate", "服用骨鬆藥的長者拿咖啡", e3,
                 [COFFEE], _approach(_c(COFFEE), 12), True, "medium"),
        Scenario("pomelo_no_interacting_med", "長者沒有服用會與柚子交互作用的藥", e3,
                 [POMELO], _approach(_c(POMELO), 12), True, "uncertain"),
        Scenario("brief_pass", "手只短暫掠過柚子（少於 N 幀）→ 不應觸發", e1,
                 [POMELO, PILLBOX], [(560.0, 80.0)] * 5 + [_c(POMELO)] * 3 + [(560.0, 80.0)] * 10, False),
        Scenario("flicker_contact", "手反覆短暫碰觸（每次 3 幀，中間離開）→ 不應觸發", e1,
                 [POMELO, PILLBOX], ([_c(POMELO)] * 3 + [(560.0, 80.0)] * 3) * 4, False),
        Scenario("hand_far_away", "手一直在遠處 → 不應觸發", e1,
                 [POMELO, PILLBOX], [(560.0, 80.0)] * 30, False),
        Scenario("pose_missing", "姿態偵測不到手腕 → 不應觸發", e1,
                 [POMELO, PILLBOX], [None] * 30, False),
        Scenario("long_hold_once", "長時間拿著柚子 → 只觸發一次（冷卻）", e1,
                 [POMELO, PILLBOX], _approach(_c(POMELO), 60), True, "high", expect_trigger_count=1),
    ]
