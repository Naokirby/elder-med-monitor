"""圖形介面：鏡頭畫面＋長者資料＋偵測進度＋風險提醒卡＋今日紀錄，並用語音念出提醒。

  python -m elder_med_monitor app --meds data/medications/elder_002.json
  python -m elder_med_monitor app --source sim                 # 不用鏡頭：播放合成情境
  python -m elder_med_monitor app --source sim:pomelo_statin   # 只播放某個情境

執行緒：
- UI（Tk 主執行緒）：只負責畫面，每 40 ms 從佇列取最新畫面與事件。
- 監測執行緒：讀鏡頭 → YOLO 偵測＋手腕 → 觸發規則。
- 分析執行緒：觸發後的檢索與判斷（可能要等 BGE-M3 載完），不會卡住鏡頭畫面。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .config import DATA_DIR, SystemConfig
from .demo import _font, draw_scene
from .schemas import Detection, ElderProfile, Person, TriggerEvent
from .system import MonitoringSystem, PipelineResult, ProfileError, load_profile
from .tts import NullSpeaker, Speaker, make_speaker, speech_text

log = logging.getLogger(__name__)
MED_DIR = DATA_DIR / "medications"

# ---- 外觀 ----
TEAL = "#2f8f8f"
TEAL_DARK = "#226b6b"
BG = "#eef3f3"
CARD = "#ffffff"
TEXT = "#1f2d2d"
MUTED = "#5f6f6f"
FONT = "Microsoft JhengHei UI"
RISK_STYLE = {  # 主色、淺底色、中文
    "high": ("#c62828", "#fdecec", "高風險"),
    "medium": ("#d9730d", "#fff3e0", "中度風險"),
    "low": ("#2e8b57", "#e8f6ee", "低風險"),
    "uncertain": ("#5f6b75", "#eef1f3", "無法確定"),
}
ALERT_LEVELS = ("high", "medium")       # 要念出來、要按「我知道了」的等級
AUTO_CLEAR_S = 12.0                     # 低風險／無法確定的卡片停留秒數


# ======================================================================
# 影像來源
# ======================================================================
class FrameSource:
    """鏡頭（數字）、影片檔、圖片檔，或 sim / sim:<情境名稱>（合成情境，直接提供偵測結果，不需要 YOLO）。"""

    def __init__(self, source: str, mirror: bool = True, width: int = 640, height: int = 480):
        import cv2

        self.source = str(source)
        self.mirror = mirror
        self.cap = None
        self.still: Optional[np.ndarray] = None
        self._sim: Optional[Iterator] = None
        self.fps_limit: Optional[float] = None
        s = self.source
        if s == "sim" or s.startswith("sim:"):
            self.kind = "sim"
            self._sim = self._sim_frames(s.split(":", 1)[1] if ":" in s else "")
            self.fps_limit = 8.0
        elif s.isdigit():
            self.kind = "camera"
            self.cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(int(s))
            if not self.cap.isOpened():
                raise RuntimeError(f"無法開啟鏡頭 {s}（被其他程式占用？或改用 --source 1）")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif Path(s).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            self.kind = "image"
            self.still = cv2.imdecode(np.fromfile(s, np.uint8), cv2.IMREAD_COLOR)
            if self.still is None:
                raise RuntimeError(f"無法讀取影像：{s}")
            self.fps_limit = 8.0
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(s)
            if not self.cap.isOpened():
                raise RuntimeError(f"無法開啟影片：{s}")

    @property
    def needs_detector(self) -> bool:
        return self.kind != "sim"

    @staticmethod
    def _sim_frames(name: str):
        from .simulation import default_scenarios

        scs = [s for s in default_scenarios() if not name or s.name == name]
        if not scs:  # 立即檢查（不要等到讀第一幀才發現）
            names = "、".join(s.name for s in default_scenarios())
            raise RuntimeError(f"找不到情境：{name}。可用：{names}")

        def gen():
            while True:  # 循環播放
                for sc in scs:
                    for _, _, img, dets, persons in sc.frames(render=True):
                        yield img, dets, persons

        return gen()

    def read(self) -> tuple[bool, Optional[np.ndarray], Optional[list[Detection]], Optional[list[Person]]]:
        import cv2

        if self._sim is not None:
            img, dets, persons = next(self._sim)
            return True, img, dets, persons
        if self.still is not None:
            return True, self.still.copy(), None, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None, None, None
        if self.kind == "camera" and self.mirror:
            frame = cv2.flip(frame, 1)
        return True, frame, None, None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ======================================================================
# 給畫面用的資料
# ======================================================================
@dataclass
class FrameState:
    image: np.ndarray                 # 已畫好偵測框的 BGR 影像
    targets: list[str]                # 畫面中的食物／藥物
    wrists: int
    progress: dict[str, int]
    fps: float
    fired: list[str] = field(default_factory=list)   # 手還在上面、已判斷過的物品


@dataclass
class AlertRecord:
    when: datetime
    profile: ElderProfile
    item: str
    result: PipelineResult
    thumb: Optional[np.ndarray] = None
    speech: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def level(self) -> str:
        return self.result.assessment.risk_level


def alert_speech(res: PipelineResult) -> Optional[str]:
    """要念給長者聽的句子：只有系統決定提醒長者（high／medium）時才念。"""
    elder = next((n for n in res.notifications if n.audience == "elder"), None)
    if elder is None:
        return None
    text = elder.message
    if any(n.audience == "family" for n in res.notifications):
        text += " 已同時通知家人。"
    return speech_text(text)


def list_profiles(med_dir: Path = MED_DIR) -> list[tuple[Path, ElderProfile]]:
    out = []
    for p in sorted(Path(med_dir).glob("*.json")):
        try:
            out.append((p, load_profile(p)))
        except ProfileError as e:
            log.warning("略過：%s", e)
    return out


# ======================================================================
# 主視窗
# ======================================================================
class MonitorApp:
    def __init__(self, root, cfg: SystemConfig, meds: str, source: str = "0", speaker: Optional[Speaker] = None,
                 mirror: bool = True, repeat_after_s: float = 15.0, max_repeats: int = 1):
        import tkinter as tk
        from tkinter import font as tkfont

        self.tk = tk
        self.root = root
        self.cfg = cfg
        self.speaker: Speaker = speaker or NullSpeaker()
        self.repeat_after_s = repeat_after_s
        self.max_repeats = max_repeats
        self.source_name = source
        self.mirror = mirror

        self.profiles = list_profiles()
        meds_path = Path(meds).resolve()
        if not any(p.resolve() == meds_path for p, _ in self.profiles):
            self.profiles.append((meds_path, load_profile(meds_path)))
        self.profile_path = meds_path
        self.profile = next(pr for p, pr in self.profiles if p.resolve() == meds_path)

        self.system: Optional[MonitoringSystem] = None
        self.retriever = None
        self._stop = threading.Event()
        self._frame_q: "queue.Queue[FrameState]" = queue.Queue(maxsize=1)
        self._event_q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analyze")
        self._photo = None
        self._thumb_photo = None
        self.current: Optional[AlertRecord] = None
        self.history: list[AlertRecord] = []
        self._repeat_at = 0.0
        self._repeats_left = 0
        self._clear_at = 0.0
        self._acked: Optional[AlertRecord] = None
        self._last_fps = 0.0
        self.status_text = "準備中"

        self.f = {
            "title": tkfont.Font(family=FONT, size=18, weight="bold"),
            "h2": tkfont.Font(family=FONT, size=13, weight="bold"),
            "body": tkfont.Font(family=FONT, size=12),
            "small": tkfont.Font(family=FONT, size=10),
            "alert_title": tkfont.Font(family=FONT, size=24, weight="bold"),
            "alert_body": tkfont.Font(family=FONT, size=15),
            "button": tkfont.Font(family=FONT, size=13, weight="bold"),
        }
        self._pil_font = _font(16)
        self._build()
        self._show_profile()
        self._set_idle()
        self._worker = threading.Thread(target=self._worker_loop, name="monitor", daemon=True)
        self._worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(40, self._poll)

    # ------------------------------------------------------------------ 版面
    def _build(self) -> None:
        tk = self.tk
        from tkinter import ttk

        r = self.root
        r.title("長者用藥監測系統")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.geometry(f"{min(1360, sw - 40)}x{min(880, sh - 90)}+10+10")
        r.minsize(min(1100, sw - 40), min(700, sh - 90))
        try:
            r.state("zoomed")  # Windows：最大化，狀態列不會被工作列擋住
        except tk.TclError:
            pass
        style = ttk.Style(r)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", font=self.f["small"], rowheight=28, background=CARD, fieldbackground=CARD)
        style.configure("Treeview.Heading", font=self.f["small"])
        style.configure("TCombobox", padding=4)

        # 標題列
        head = tk.Frame(r, bg=TEAL, height=64)
        head.pack(fill="x")
        tk.Label(head, text="💊 長者用藥監測系統", font=self.f["title"], bg=TEAL, fg="white").pack(side="left", padx=18, pady=12)
        self.clock = tk.Label(head, font=self.f["h2"], bg=TEAL, fg="white")
        self.clock.pack(side="right", padx=18)
        self.status_dot = tk.Label(head, text="● 準備中", font=self.f["h2"], bg=TEAL, fg="#ffd36b")
        self.status_dot.pack(side="right", padx=12)
        self.elder_var = tk.StringVar()
        names = [self._profile_label(p, pr) for p, pr in self.profiles]
        self.elder_box = ttk.Combobox(head, textvariable=self.elder_var, values=names, state="readonly", width=28,
                                      font=self.f["body"])
        self.elder_box.pack(side="right", padx=6)
        self.elder_box.bind("<<ComboboxSelected>>", self._on_select_elder)
        tk.Label(head, text="長者：", font=self.f["h2"], bg=TEAL, fg="white").pack(side="right")

        # 狀態列
        bar = tk.Frame(r, bg="#dfe9e9")
        bar.pack(fill="x", side="bottom")  # 先放，避免被主體擠掉
        self.status = tk.Label(bar, font=self.f["small"], bg="#dfe9e9", fg=TEXT, anchor="w")
        self.status.pack(side="left", padx=14, pady=6)
        self.tts_var = tk.BooleanVar(value=not isinstance(self.speaker, NullSpeaker))
        tk.Checkbutton(bar, text="語音提醒", variable=self.tts_var, font=self.f["small"], bg="#dfe9e9",
                       command=self._on_toggle_tts).pack(side="right", padx=10)
        self.n_var = tk.IntVar(value=self.cfg.trigger.consecutive_frames)
        tk.Spinbox(bar, from_=2, to=20, width=3, textvariable=self.n_var, font=self.f["small"],
                   command=self._on_settings).pack(side="right")
        tk.Label(bar, text="連續幀數", font=self.f["small"], bg="#dfe9e9").pack(side="right", padx=(12, 4))
        self.th_var = tk.DoubleVar(value=self.cfg.trigger.distance_threshold)
        tk.Scale(bar, from_=0.02, to=0.30, resolution=0.01, orient="horizontal", length=160, variable=self.th_var,
                 showvalue=True, bg="#dfe9e9", highlightthickness=0, font=self.f["small"],
                 command=lambda _v: self._on_settings()).pack(side="right")
        tk.Label(bar, text="距離門檻", font=self.f["small"], bg="#dfe9e9").pack(side="right", padx=(12, 4))

        # 主體：右（資料、偵測、紀錄）先放，左（鏡頭＋提醒卡）占用剩下的空間
        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        right = tk.Frame(body, bg=BG, width=420)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        # 提醒卡（先放在下方，鏡頭畫面占用其餘空間）
        self.alert = tk.Frame(left, bg=CARD, highlightthickness=2, highlightbackground="#d5e2e2")
        self.alert.pack(side="bottom", fill="x", pady=(12, 0))
        self.alert_bar = tk.Frame(self.alert, width=14, bg=TEAL)
        self.alert_bar.pack(side="left", fill="y")
        self.alert_thumb = tk.Label(self.alert, bg=CARD)
        self.alert_thumb.pack(side="right", padx=12, pady=10)
        inner = tk.Frame(self.alert, bg=CARD)
        inner.pack(side="left", fill="both", expand=True, padx=16, pady=10)
        self.alert_inner = inner
        self.alert_title = tk.Label(inner, font=self.f["alert_title"], bg=CARD, fg=TEXT, anchor="w")
        self.alert_title.pack(fill="x")
        self.alert_body = tk.Label(inner, font=self.f["alert_body"], bg=CARD, fg=TEXT, anchor="w", justify="left",
                                   wraplength=620)
        self.alert_body.pack(fill="x", pady=(4, 2))
        self.alert_meta = tk.Label(inner, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w", justify="left")
        self.alert_meta.pack(fill="x")
        btns = tk.Frame(inner, bg=CARD)
        btns.pack(fill="x", pady=(8, 0))
        self.alert_btns = btns
        self.btn_ack = tk.Button(btns, text="✓ 我知道了", font=self.f["button"], bg=TEAL, fg="white",
                                 activebackground=TEAL_DARK, activeforeground="white", relief="flat", padx=18, pady=6,
                                 command=self.acknowledge, cursor="hand2")
        self.btn_replay = tk.Button(btns, text="🔊 再念一次", font=self.f["button"], bg="#e3eeee", fg=TEXT,
                                    relief="flat", padx=18, pady=6, command=self.replay, cursor="hand2")
        inner.bind("<Configure>", lambda e: (self.alert_body.config(wraplength=max(e.width - 10, 200)),
                                             self.alert_meta.config(wraplength=max(e.width - 10, 200))))

        vid_card = tk.Frame(left, bg="#101818", highlightthickness=0)
        vid_card.pack(fill="both", expand=True)
        self.video = tk.Canvas(vid_card, bg="#101818", highlightthickness=0, width=640, height=400)
        self.video.pack(fill="both", expand=True)

        # 右側：長者資料
        self.info = self._panel(right, "長者資料")
        self.info_name = tk.Label(self.info, font=self.f["h2"], bg=CARD, fg=TEXT, anchor="w", justify="left",
                                  wraplength=380)
        self.info_name.pack(fill="x")
        self.info_detail = tk.Label(self.info, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w", justify="left",
                                    wraplength=380)
        self.info_detail.pack(fill="x", pady=(2, 6))
        self.info_meds = tk.Label(self.info, font=self.f["body"], bg=CARD, fg=TEXT, anchor="w", justify="left",
                                  wraplength=380)
        self.info_meds.pack(fill="x")

        # 右側：目前偵測
        det = self._panel(right, "目前偵測")
        self.det_summary = tk.Label(det, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w", justify="left")
        self.det_summary.pack(fill="x")
        self.det_canvas = tk.Canvas(det, bg=CARD, height=96, highlightthickness=0)
        self.det_canvas.pack(fill="x", pady=(4, 0))

        # 右側：今日紀錄
        hist = self._panel(right, "今日紀錄", expand=True)
        self.tree = ttk.Treeview(hist, columns=("time", "item", "risk"), show="headings", height=8)
        for col, text, w in (("time", "時間", 70), ("item", "物品", 110), ("risk", "結果", 120)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=w, anchor="w")
        for lvl, (fg, bg, _) in RISK_STYLE.items():
            self.tree.tag_configure(lvl, foreground=fg, background=bg)
        self.tree.tag_configure("sep", foreground=MUTED)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_history_select)

    def _panel(self, parent, title: str, expand: bool = False):
        tk = self.tk
        outer = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground="#d5e2e2")
        outer.pack(fill="both" if expand else "x", expand=expand, pady=(0, 12))
        tk.Label(outer, text=title, font=self.f["h2"], bg=CARD, fg=TEAL_DARK, anchor="w").pack(fill="x", padx=14, pady=(10, 4))
        inner = tk.Frame(outer, bg=CARD)
        inner.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        return inner

    @staticmethod
    def _profile_label(path: Path, p: ElderProfile) -> str:
        return f"{p.name}（{path.stem}）"

    def _show_profile(self) -> None:
        p = self.profile
        self.elder_var.set(self._profile_label(self.profile_path, p))
        self.info_name.config(text=p.name)
        detail = [f"{p.age} 歲" + ("・獨居" if p.living_alone else "")]
        if p.conditions:
            detail.append("疾病：" + "、".join(p.conditions))
        if p.caregivers:
            detail.append("通知對象：" + "、".join(f"{c.get('name', '')}（{c.get('relation', '')}）" for c in p.caregivers))
        self.info_detail.config(text="\n".join(detail))
        meds = [f"• {m.name}" + (f"\n    {'・'.join(x for x in (m.dose, m.schedule) if x)}" if (m.dose or m.schedule) else "")
                for m in p.medications] or ["（無用藥資料）"]
        self.info_meds.config(text="\n".join(meds))

    # ------------------------------------------------------------------ 背景工作
    def _post(self, kind: str, payload: Any = None) -> None:
        self._event_q.put((kind, payload))

    def _make_system(self, profile: ElderProfile) -> MonitoringSystem:
        if self.retriever is None:
            from .rag.embedder import make_embedder
            from .rag.retriever import PersonalizedRetriever

            # BGE-M3 在背景載入；鏡頭不用等它
            self.retriever = PersonalizedRetriever(self.cfg.rag, embedder=make_embedder(self.cfg.rag.embedder, background=True))
            self.retriever.wait_for_embedder = False  # 模型還沒載完時先用精確查詢，提醒不用等
        if self.system is None:
            return MonitoringSystem(profile, self.cfg, retriever=self.retriever)
        return MonitoringSystem(profile, self.cfg, retriever=self.retriever, vlm=self.system.vlm,
                                notifier=self.system.notifier)

    def _worker_loop(self) -> None:
        source = None
        try:
            self._post("status", ("loading", "準備知識庫…"))
            self.system = self._make_system(self.profile)
            source = FrameSource(self.source_name, mirror=self.mirror)
            analyzer = None
            if source.needs_detector:
                self._post("status", ("loading", "載入辨識模型…"))
                from .edge.detector import UltralyticsAnalyzer

                analyzer = UltralyticsAnalyzer(self.cfg.detector)
            self._post("status", ("running", "監測中"))
            idx, fps, t_prev = 0, 0.0, time.perf_counter()
            while not self._stop.is_set():
                t_start = time.perf_counter()
                ok, frame, dets, persons = source.read()
                if not ok:
                    self._post("status", ("stopped", "影片已播放完畢"))
                    break
                if analyzer is not None:
                    dets, persons = analyzer.analyze(frame)
                if self.system.profile is not self.profile:  # UI 切換了長者
                    self.system = self._make_system(self.profile)
                system = self.system
                for ev in system.trigger.update(idx, time.time(), frame.shape[:2], dets, persons, frame):
                    self._submit(system, ev)
                shown = [d for d in dets if d.confidence >= self.cfg.trigger.min_det_conf]  # 只畫系統實際採用的偵測
                view = draw_scene(frame, shown, persons, self.cfg.trigger.distance_threshold, self._pil_font)
                now = time.perf_counter()
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps = inst if idx == 0 else 0.85 * fps + 0.15 * inst
                t_prev = now
                state = FrameState(view, list(dict.fromkeys(d.label for d in shown if d.category in ("food", "medicine"))),
                                   sum(len(p.wrists(self.cfg.trigger.min_wrist_conf)) for p in persons),
                                   system.trigger.progress(), fps, system.trigger.fired_labels())
                try:
                    self._frame_q.get_nowait()
                except queue.Empty:
                    pass
                self._frame_q.put(state)
                idx += 1
                if source.fps_limit:
                    wait = 1.0 / source.fps_limit - (time.perf_counter() - t_start)
                    if wait > 0:
                        self._stop.wait(wait)
        except Exception as e:  # 顯示在畫面上，不讓程式無聲當掉
            log.exception("監測執行緒錯誤")
            self._post("error", str(e))
        finally:
            if source is not None:
                source.close()

    def _submit(self, system: MonitoringSystem, ev: TriggerEvent) -> None:
        import cv2

        thumb = None
        if ev.keyframe is not None:
            h, w = ev.keyframe.shape[:2]
            thumb = cv2.resize(ev.keyframe, (180, int(180 * h / w)))
        profile = system.profile
        self._post("analyzing", ev.interacted_label)
        fut = self._executor.submit(system.handle_event, ev)
        fut.add_done_callback(lambda f: self._post("result", (profile, ev.interacted_label, thumb, f)))

    # ------------------------------------------------------------------ UI 更新（主執行緒）
    def _poll(self) -> None:
        if self._stop.is_set():
            return
        try:
            state = self._frame_q.get_nowait()
            self._render_frame(state)
        except queue.Empty:
            pass
        while True:
            try:
                kind, payload = self._event_q.get_nowait()
            except queue.Empty:
                break
            self._handle_event(kind, payload)
        now = time.time()
        if self.current is not None and self.current.level in ALERT_LEVELS and self._repeats_left > 0 \
                and now >= self._repeat_at:
            self._repeats_left -= 1
            self._repeat_at = now + self.repeat_after_s
            self._say(self.current.speech)
            self.alert_meta.config(text=self.alert_meta.cget("text").split("\n")[0] + "\n尚未確認，已再提醒一次")
        if self._clear_at and now >= self._clear_at:
            self._set_idle()
        self.clock.config(text=datetime.now().strftime("%m/%d %H:%M:%S"))
        self._update_status()
        self.root.after(40, self._poll)

    def _handle_event(self, kind: str, payload: Any) -> None:
        if kind == "status":
            state, text = payload
            self.status_text = text
            color = {"running": "#7dffb0", "loading": "#ffd36b", "stopped": "#d0d0d0"}.get(state, "white")
            self.status_dot.config(text=f"● {text}", fg=color)
            if state == "loading":
                self._video_message(text)
        elif kind == "error":
            self.status_dot.config(text="● 發生錯誤", fg="#ffb0b0")
            self._video_message(f"發生錯誤：{payload}")
        elif kind == "analyzing":
            if self.current is None or self.current.level not in ALERT_LEVELS:
                self._show_card("uncertain", f"正在分析「{payload}」…", "查詢這位長者的用藥與交互作用資料中。",
                                "", buttons=False, bar=TEAL)
        elif kind == "result":
            profile, item, thumb, fut = payload
            try:
                res: PipelineResult = fut.result()
            except Exception as e:
                log.exception("分析失敗")
                self._show_card("uncertain", "分析失敗", str(e), "", buttons=False)
                return
            self._on_result(AlertRecord(datetime.now(), profile, item, res, thumb, alert_speech(res)))

    def _on_result(self, rec: AlertRecord) -> None:
        self.history.append(rec)
        _, _, zh = RISK_STYLE.get(rec.level, RISK_STYLE["uncertain"])
        self.tree.insert("", 0, iid=str(len(self.history) - 1), values=(rec.when.strftime("%H:%M:%S"), rec.item, zh),
                         tags=(rec.level,))
        # 還沒按「我知道了」的高／中風險提醒，不被較低等級的結果蓋掉（新的高／中風險則直接取代）
        if self.awaiting_ack and rec.level not in ALERT_LEVELS:
            return
        self._present(rec, speak=True)

    @property
    def awaiting_ack(self) -> bool:
        return self.current is not None and self.current.level in ALERT_LEVELS and self._acked is not self.current

    def _present(self, rec: AlertRecord, speak: bool) -> None:
        self.current = rec
        a = rec.result.assessment
        ev_ids = {e.eid: e for e in rec.result.evidence}
        cited = [ev_ids[i] for i in a.evidence if i in ev_ids]
        meta = f"{rec.when.strftime('%H:%M:%S')}　{rec.profile.name}"
        if cited:
            meds = "、".join(dict.fromkeys(e.matched_medication for e in cited if e.matched_medication))
            meta += f"　・相關用藥：{meds}　・依據：{'、'.join(f'{e.eid}（{e.kb_id}）' for e in cited)}"
        notified = [n.audience for n in rec.result.notifications]
        if "family" in notified:
            meta += "　・已通知家人"
        title = f"{RISK_STYLE.get(rec.level, RISK_STYLE['uncertain'])[2]}　{rec.item}"
        alert = rec.level in ALERT_LEVELS
        self._show_card(rec.level, title, a.reason, meta, buttons=alert, thumb=rec.thumb)
        if alert:
            self._repeats_left = self.max_repeats
            self._repeat_at = time.time() + self.repeat_after_s
            self._clear_at = 0.0
            if speak:
                self._say(rec.speech)
        else:
            self._repeats_left = 0
            self._clear_at = time.time() + AUTO_CLEAR_S

    def _show_card(self, level: str, title: str, body: str, meta: str, buttons: bool,
                   thumb: Optional[np.ndarray] = None, bar: Optional[str] = None) -> None:
        fg, bg, _ = RISK_STYLE.get(level, RISK_STYLE["uncertain"])
        for w in (self.alert, self.alert_inner, self.alert_title, self.alert_body, self.alert_meta, self.alert_btns,
                  self.alert_thumb):
            w.config(bg=bg)
        self.alert.config(highlightbackground=fg)
        self.alert_bar.config(bg=bar or fg)
        self.alert_title.config(text=title, fg=fg)
        self.alert_body.config(text=body)
        self.alert_meta.config(text=meta)
        if buttons:
            self.btn_ack.pack(side="left")
            self.btn_replay.pack(side="left", padx=10)
        else:
            self.btn_ack.pack_forget()
            self.btn_replay.pack_forget()
        if thumb is not None:
            from PIL import Image, ImageTk

            self._thumb_photo = ImageTk.PhotoImage(Image.fromarray(np.ascontiguousarray(thumb[:, :, ::-1])))
            self.alert_thumb.config(image=self._thumb_photo)
        else:
            self._thumb_photo = None
            self.alert_thumb.config(image="")

    def _set_idle(self) -> None:
        self.current = None
        self._clear_at = 0.0
        self._repeats_left = 0
        self.alert.config(bg=CARD)
        for w in (self.alert, self.alert_inner, self.alert_title, self.alert_body, self.alert_meta, self.alert_btns,
                  self.alert_thumb):
            w.config(bg="#f3f9f9")
        self.alert.config(highlightbackground="#d5e2e2")
        self.alert_bar.config(bg=TEAL)
        self.alert_title.config(text="監測中", fg=TEAL_DARK)
        self.alert_body.config(text="拿起食物或藥物時，手停留在物品上約 1–2 秒，系統會自動判斷是否與目前用藥有交互作用。")
        self.alert_meta.config(text="高風險、中度風險會以語音提醒並通知家人；低風險與無法確定只記錄。")
        self.btn_ack.pack_forget()
        self.btn_replay.pack_forget()
        self._thumb_photo = None
        self.alert_thumb.config(image="")

    def _render_frame(self, st: FrameState) -> None:
        from PIL import Image, ImageTk

        cw, ch = max(self.video.winfo_width(), 320), max(self.video.winfo_height(), 240)
        h, w = st.image.shape[:2]
        scale = min(cw / w, ch / h)
        img = Image.fromarray(np.ascontiguousarray(st.image[:, :, ::-1])).resize(
            (max(1, int(w * scale)), max(1, int(h * scale))))
        self._photo = ImageTk.PhotoImage(img)
        self.video.delete("all")
        self.video.create_image(cw // 2, ch // 2, image=self._photo)
        self._last_fps = st.fps
        # 偵測面板
        n = self.cfg.trigger.consecutive_frames
        self.det_summary.config(text=f"手腕：{st.wrists} 個　　物品：{'、'.join(st.targets) or '（無）'}")
        c = self.det_canvas
        c.delete("all")
        width = max(c.winfo_width(), 300)
        rows = [(label, n, True) for label in st.fired] + \
               [(label, cnt, False) for label, cnt in sorted(st.progress.items(), key=lambda kv: -kv[1])]
        if not rows:
            c.create_text(4, 16, text="手還沒有靠近任何物品", anchor="w", font=self.f["small"], fill=MUTED)
        for i, (label, cnt, fired) in enumerate(rows[:3]):
            y = 14 + i * 30
            c.create_text(4, y, text=label, anchor="w", font=self.f["body"], fill=TEXT)
            x0, x1 = 100, width - 80
            c.create_rectangle(x0, y - 8, x1, y + 8, fill="#e3eeee", outline="")
            frac = min(cnt / max(n, 1), 1.0)
            c.create_rectangle(x0, y - 8, x0 + (x1 - x0) * frac, y + 8, fill="#9cc9c9" if fired else TEAL, outline="")
            c.create_text(width - 6, y, text="✓ 已判斷" if fired else f"{cnt}/{n}", anchor="e", font=self.f["small"],
                          fill=TEAL_DARK if fired else MUTED)

    def _video_message(self, text: str) -> None:
        self.video.delete("all")
        cw, ch = max(self.video.winfo_width(), 320), max(self.video.winfo_height(), 240)
        self.video.create_text(cw // 2, ch // 2, text=text, fill="#cfe6e6", font=self.f["h2"])

    def _update_status(self) -> None:
        emb = getattr(self.retriever, "embedder", None) if self.retriever is not None else None
        if emb is None:
            sem = "準備中"
        elif getattr(emb, "ready", True):
            sem = "就緒"
        else:
            sem = "背景載入中（先用精確比對，判斷結果不受影響）"
        det = {"yolo-world": "YOLO-World", "yolo11n": "YOLO11n"}.get(self.cfg.detector.backend, self.cfg.detector.backend)
        src = "合成情境" if self.source_name.startswith("sim") else f"來源 {self.source_name}"
        voice = getattr(self.speaker, "voice_name", "") or ("關閉" if isinstance(self.speaker, NullSpeaker) else self.speaker.name)
        fps = self._last_fps
        self.status.config(text=f"{src}　｜　偵測 {det}　{fps:4.1f} FPS　｜　語意模型 {sem}　｜　語音 {voice}")

    # ------------------------------------------------------------------ 使用者操作
    def _say(self, text: Optional[str]) -> None:
        if text and self.tts_var.get():
            self.speaker.speak(text)

    def acknowledge(self) -> None:
        """長者／家屬按「我知道了」：停止語音、不再重複提醒。"""
        self.speaker.stop()
        self._repeats_left = 0
        if self.current is not None:
            self._acked = self.current
            self.btn_ack.pack_forget()
            self.btn_replay.pack_forget()
            self.alert_meta.config(text=self.alert_meta.cget("text").split("\n")[0] + "\n✓ 已確認")
            self._clear_at = time.time() + 5.0

    def replay(self) -> None:
        if self.current is not None:
            self._say(self.current.speech)

    def _on_toggle_tts(self) -> None:
        if not self.tts_var.get():
            self.speaker.stop()

    def _on_settings(self) -> None:
        try:
            self.cfg.trigger.distance_threshold = round(float(self.th_var.get()), 3)
            self.cfg.trigger.consecutive_frames = max(2, int(self.n_var.get()))
        except (ValueError, self.tk.TclError):
            pass

    def _on_select_elder(self, _evt=None) -> None:
        label = self.elder_var.get()
        for path, prof in self.profiles:
            if self._profile_label(path, prof) == label:
                if path == self.profile_path:
                    return
                self.select_elder(path)
                return

    def select_elder(self, path: Path) -> None:
        path = Path(path)
        prof = next((pr for p, pr in self.profiles if p == path), None) or load_profile(path)
        self.profile_path, self.profile = path, prof  # 監測執行緒會在下一幀換成這位長者
        self._show_profile()
        self.speaker.stop()
        self._set_idle()
        self.tree.insert("", 0, values=(datetime.now().strftime("%H:%M:%S"), f"— 切換為 {prof.name} —", ""), tags=("sep",))

    def _on_history_select(self, _evt=None) -> None:
        sel = self.tree.selection()
        if sel and sel[0].isdigit():
            rec = self.history[int(sel[0])]
            self._present(rec, speak=False)
            self._repeats_left = 0  # 回顧舊紀錄不重複念

    def close(self) -> None:
        self._stop.set()
        try:
            self.speaker.close()
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._worker.join(timeout=2.0)
        self.root.destroy()


def run_app(cfg: SystemConfig, meds: str, source: str = "0", tts: bool = True, voice: str = "", rate: int = -1,
            mirror: bool = True) -> None:
    import tkinter as tk

    try:  # 高解析度螢幕不模糊
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    speaker = make_speaker(tts, voice=voice, rate=rate)
    MonitorApp(root, cfg, meds, source=source, speaker=speaker, mirror=mirror)
    root.mainloop()
