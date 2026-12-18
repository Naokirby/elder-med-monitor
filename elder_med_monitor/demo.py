"""筆電鏡頭即時展示：畫出偵測框、手腕、觸發進度與風險提醒。

  python -m elder_med_monitor demo --meds data/medications/elder_demo.json

按 q 或 Esc 離開。畫面不錄影，只有觸發時存 1 張關鍵影格（可加 --no-save-keyframe 關閉）。
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import SystemConfig
from .edge.trigger import normalized_distance
from .schemas import Detection, Person
from .system import MonitoringSystem, PipelineResult, load_profile, make_cross_checker

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/mingliu.ttc",
    "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
RISK_COLOR = {  # RGB
    "high": (220, 40, 40), "medium": (240, 150, 0), "low": (40, 160, 80), "uncertain": (110, 110, 110),
}
RISK_ZH = {"high": "高風險", "medium": "中度風險", "low": "低風險", "uncertain": "無法確定"}
CAT_COLOR = {"food": (255, 170, 0), "medicine": (0, 140, 255)}  # BGR


def _font(size: int):
    from PIL import ImageFont

    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


@dataclass
class AlertView:
    level: str
    title: str
    body: str


class Overlay:
    def __init__(self) -> None:
        self.f_small = _font(16)
        self.f_big = _font(22)
        self.alert: Optional[PipelineResult] = None
        self.view: Optional[AlertView] = None
        self.alert_until = 0.0

    def set_alert(self, res: PipelineResult, seconds: float = 6.0) -> None:
        """顯示這位長者的風險判斷。"""
        self.alert = res
        a = res.assessment
        item = res.event.interacted_label if res.event else ""
        self.view = AlertView(a.risk_level, f"【{RISK_ZH.get(a.risk_level, a.risk_level)}】{item}   證據：{','.join(a.evidence) or '無'}",
                              a.reason)
        self.alert_until = time.time() + seconds

    def draw(self, frame: np.ndarray, dets: list[Detection], persons: list[Person], progress: dict[str, int],
             n_required: int, threshold: float, fps: float, status: str = "") -> np.ndarray:
        from PIL import Image, ImageDraw

        h, w = frame.shape[:2]
        wrists = [p for person in persons for p in person.wrists()]
        targets = [d for d in dets if d.category in CAT_COLOR]
        pil = Image.fromarray(draw_scene(frame, dets, persons, threshold, self.f_small)[:, :, ::-1])
        dr = ImageDraw.Draw(pil, "RGBA")

        # 左上：狀態列
        lines = [f"FPS {fps:4.1f}   手腕 {len(wrists)}   物品 {len(targets)}   門檻 {threshold:.2f}"]
        if status:
            lines.append(status)
        for label, cnt in progress.items():
            lines.append(f"{label}：{'■' * cnt}{'□' * max(n_required - cnt, 0)} {cnt}/{n_required}")
        dr.rectangle([0, 0, 380, 8 + 22 * len(lines)], fill=(0, 0, 0, 150))
        for i, t in enumerate(lines):
            dr.text((8, 4 + 22 * i), t, font=self.f_small, fill=(255, 255, 255))

        # 下方：最近一次風險判斷
        if self.view and time.time() < self.alert_until:
            color = RISK_COLOR.get(self.view.level, (110, 110, 110))
            title = self.view.title
            body = _wrap(self.view.body, max(10, (w - 20) // 16))
            box_h = 40 + 26 * len(body)
            dr.rectangle([0, h - box_h, w, h], fill=color + (190,))
            dr.text((10, h - box_h + 6), title, font=self.f_big, fill=(255, 255, 255))
            for i, t in enumerate(body):
                dr.text((10, h - box_h + 36 + 26 * i), t, font=self.f_small, fill=(255, 255, 255))
        else:
            dr.text((10, h - 26), "把手放到藥物或食物上，持續約 1–2 秒即觸發；q 離開", font=self.f_small, fill=(255, 255, 0))
        return np.asarray(pil)[:, :, ::-1].copy()


def draw_scene(frame: np.ndarray, dets: list[Detection], persons: list[Person], threshold: float,
               font=None) -> np.ndarray:
    """在影像上畫偵測框（藍＝食物、橘＝藥物）、手腕（紅點）、手腕到最近物品的連線（綠＝夠近）與中文標籤。"""
    import cv2
    from PIL import Image, ImageDraw

    font = font or _font(16)
    h, w = frame.shape[:2]
    img = frame.copy()
    wrists = [p for person in persons for p in person.wrists()]
    targets = [d for d in dets if d.category in CAT_COLOR]
    for d in targets:
        x1, y1, x2, y2 = map(int, d.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), CAT_COLOR[d.category], 2)
    for (x, y) in wrists:
        cv2.circle(img, (int(x), int(y)), 8, (0, 0, 255), -1)
        if targets:
            best = min(targets, key=lambda d: normalized_distance(x, y, d.bbox, w, h))
            dist = normalized_distance(x, y, best.bbox, w, h)
            bx = min(max(x, best.bbox[0]), best.bbox[2])
            by = min(max(y, best.bbox[1]), best.bbox[3])
            color = (0, 200, 0) if dist <= threshold else (180, 180, 180)
            cv2.line(img, (int(x), int(y)), (int(bx), int(by)), color, 2)
    if not targets:
        return img
    pil = Image.fromarray(img[:, :, ::-1])
    dr = ImageDraw.Draw(pil, "RGBA")
    for d in targets:
        x1, y1 = int(d.bbox[0]), int(d.bbox[1])
        text = f"{d.label} {d.confidence:.2f}"
        tw = int(dr.textlength(text, font=font)) if hasattr(dr, "textlength") else 16 * len(text)
        dr.rectangle([x1, max(y1 - 22, 0), x1 + tw + 8, max(y1, 22)], fill=(0, 0, 0, 160))
        dr.text((x1 + 4, max(y1 - 21, 1)), text, font=font, fill=(255, 255, 255))
    return np.asarray(pil)[:, :, ::-1].copy()


def _wrap(text: str, width: int, max_lines: int = 4) -> list[str]:
    out = [text[i: i + width] for i in range(0, len(text), width)]
    if len(out) > max_lines:
        out = out[:max_lines]
        out[-1] = out[-1][:-1] + "…"
    return out


def run_demo(cfg: SystemConfig, meds: str, source: str = "0", mirror: bool = True, window: bool = True,
             max_frames: int = 0, width: int = 640, height: int = 480) -> list[PipelineResult]:
    import cv2

    from .edge.detector import UltralyticsAnalyzer

    from .rag.embedder import make_embedder
    from .rag.retriever import PersonalizedRetriever

    profile = load_profile(meds)
    # BGE-M3 在背景載入，鏡頭不用等它；第一次觸發時若還沒載完才會等
    retriever = PersonalizedRetriever(cfg.rag, embedder=make_embedder(cfg.rag.embedder, background=True))
    retriever.wait_for_embedder = False  # 模型還沒載完時先用精確查詢，觸發不用等
    system = MonitoringSystem(profile, cfg, retriever=retriever)
    print(f"載入模型中（{cfg.detector.backend} + pose）…")
    analyzer = UltralyticsAnalyzer(cfg.detector)
    analyzer.warmup()  # 第一次辨識的初始化先做掉
    system.verifier = make_cross_checker(cfg)  # 要提醒前用 YOLO11n 再確認一次物品
    overlay = Overlay()

    is_cam = str(source).isdigit()
    is_image = Path(str(source)).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    still = None
    cap = None
    if is_image:
        still = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_COLOR)
        if still is None:
            raise SystemExit(f"無法讀取影像：{source}")
    else:
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if is_cam else cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise SystemExit(f"無法開啟鏡頭／影片：{source}（鏡頭被其他程式占用？或改用 --source 1）")
        if is_cam:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    win = "Elder Medication Monitor (q to quit)"
    results: list[PipelineResult] = []
    idx, fps, t_prev = 0, 0.0, time.perf_counter()
    print(f"長者：{profile.name}；用藥：{'、'.join(m.name for m in profile.medications)}")
    try:
        while True:
            if still is not None:
                frame = still.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                if is_cam and mirror:
                    frame = cv2.flip(frame, 1)
            dets, persons = analyzer.analyze(frame)
            for res in system.process_frame(idx, time.time(), frame.shape[:2], dets, persons, frame):
                results.append(res)
                overlay.set_alert(res)
                a = res.assessment
                print(f"[觸發] 幀 {idx}：{res.event.interacted_label} → {a.risk_level}｜{a.reason}"
                      f"（RAG+VLM {res.timings_ms['total']} ms）")
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if idx else 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            if window:
                loading = not getattr(retriever.embedder, "ready", True)
                view = overlay.draw(frame, dets, persons, system.trigger.progress(),
                                    cfg.trigger.consecutive_frames, cfg.trigger.distance_threshold, fps,
                                    status="語意模型（BGE-M3）背景載入中，此時觸發需稍等" if loading else "")
                cv2.imshow(win, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            idx += 1
            if max_frames and idx >= max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
        if window:
            cv2.destroyAllWindows()
    print(f"結束：共 {idx} 幀，觸發 {len(results)} 次，平均 {fps:.1f} FPS")
    return results
