"""量測圖形介面（app 指令）的畫面 FPS 與辨識速度 → outputs/gui_fps.json

  python scripts/gui_fps.py outputs/keyframes/某張圖片.jpg            # 預設量 75 秒
  python scripts/gui_fps.py 0 --seconds 60                           # 用鏡頭 0 量（請先確認畫面中的人同意）

量測時不發聲、不存關鍵影格、不發通知。會開一個視窗，結束後自動關閉。
注意：圖片來源的畫面上限是 15 FPS（程式刻意限制），鏡頭則由鏡頭本身決定（通常 30 FPS）。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def display_cost(image_path: str, runs: int = 200) -> dict:
    """畫面執行緒每幀的成本：疊偵測框＋縮放＋轉色（不含辨識）。"""
    import cv2
    import numpy as np

    from elder_med_monitor.demo import _font, draw_scene
    from elder_med_monitor.schemas import Detection, Person

    img = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((480, 640, 3), np.uint8)
    h, w = img.shape[:2]
    font = _font(16)
    dets = [Detection(label="香蕉", category="food", confidence=0.6, bbox=(w * 0.2, h * 0.5, w * 0.5, h * 0.9))]
    persons = [Person(left_wrist=(w * 0.5, h * 0.5, 0.9))]
    out = {"input": f"{w}x{h}"}
    for tw, th in ((1440, 1080), (960, 720)):
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            v = draw_scene(img, dets, persons, 0.12, font)
            s = min(tw / w, th / h)
            v = cv2.resize(v, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.cvtColor(v, cv2.COLOR_BGR2RGB)
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        out[f"{tw}x{th}"] = {"median_ms": round(ts[len(ts) // 2], 1), "p95_ms": round(ts[int(len(ts) * 0.95)], 1)}
    return out


def measure_app(source: str, seconds: float) -> dict:
    import tkinter as tk

    from elder_med_monitor.app import MonitorApp
    from elder_med_monitor.config import SystemConfig
    from elder_med_monitor.tts import NullSpeaker

    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    cfg = SystemConfig()
    cfg.save_keyframes = False
    cfg.notify.channels = ()
    root = tk.Tk()
    t0 = time.time()
    app = MonitorApp(root, cfg, str(ROOT / "data/medications/elder_demo.json"), source=source, speaker=NullSpeaker())
    frames: list[float] = []
    dets: list[float] = []
    marks: dict[str, float] = {}
    samples: list[dict] = []
    render, process = app._render_frame, app._process

    def on_render(state):
        frames.append(time.time() - t0)
        render(state)

    def on_process(frame, d, p):
        process(frame, d, p)
        dets.append(time.time() - t0)

    app._render_frame, app._process = on_render, on_process
    events: list[dict] = []
    handle = app._handle_event

    def on_event(kind, payload):  # 記錄狀態變化與錯誤（例如鏡頭中斷）
        if kind in ("status", "error"):
            events.append({"t": round(time.time() - t0, 1), "kind": kind, "detail": str(payload)[:300]})
        handle(kind, payload)

    app._handle_event = on_event

    def tick():
        t = time.time() - t0
        emb = getattr(app.retriever, "embedder", None)
        ready = bool(emb is not None and getattr(emb, "ready", False))
        for name, cond in (("first_frame", app._photo is not None), ("running", app.status_text == "監測中"),
                           ("first_detection", bool(dets)), ("bge_ready", ready), ("first_alert", bool(app.history))):
            if cond and name not in marks:
                marks[name] = t
        samples.append({"t": round(t, 1), "bge": ready, "reader_alive": bool(app._reader and app._reader.is_alive()),
                        "detect_alive": app._worker.is_alive()})
        if t > seconds:
            app.close()
            return
        root.after(500, tick)

    root.after(500, tick)
    root.mainloop()

    def rate(xs: list[float], a: float, b: float):
        n = [x for x in xs if a <= x < b]
        return round(len(n) / (b - a), 1) if n and b > a else None

    start = marks.get("first_detection", marks.get("running", 0)) + 2
    bge = marks.get("bge_ready", seconds)
    return {
        "marks_s": {k: round(v, 1) for k, v in marks.items()},
        "display_fps": {"bge_loading": rate(frames, start, bge), "bge_ready": rate(frames, bge + 3, seconds)},
        "detections_per_s": {"bge_loading": rate(dets, start, bge), "bge_ready": rate(dets, bge + 3, seconds)},
        "detection_count": len(dets),
        "events": events,
        "threads_at_end": samples[-1] if samples else None,
        # 每 5 秒一段：看速度是在什麼時候變化的
        "timeline_5s": [{"t": a, "display_fps": rate(frames, a, a + 5) or 0, "detections_per_s": rate(dets, a, a + 5) or 0}
                        for a in range(0, int(seconds) - 4, 5)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="圖片、影片或鏡頭編號")
    ap.add_argument("--seconds", type=float, default=75.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "gui_fps.json"))
    args = ap.parse_args()
    rep = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": Path(args.source).name}
    if Path(args.source).is_file():
        rep["display_cost"] = display_cost(args.source)
    rep["app"] = measure_app(args.source, args.seconds)
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
