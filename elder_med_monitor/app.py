"""圖形介面：鏡頭畫面＋長者資料＋偵測進度＋風險提醒卡＋今日紀錄，並用語音念出提醒。

  python -m elder_med_monitor app --meds data/medications/elder_002.json
  python -m elder_med_monitor app --source sim                 # 不用鏡頭：播放合成情境
  python -m elder_med_monitor app --source sim:pomelo_statin   # 只播放某個情境

執行緒（畫面不會被辨識拖慢）：
- UI（Tk 主執行緒）：只負責顯示，每 15 ms 取最新畫面與事件。
- 畫面執行緒：持續讀鏡頭、疊上「最近一次」的偵測結果、縮放成視窗大小 → 畫面維持鏡頭原本的流暢度。
- 辨識執行緒：取最新一幀跑 YOLO 偵測＋手腕 → 觸發規則（約每秒 2–5 次，不影響畫面）。
- 分析執行緒：觸發後的檢索與判斷。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from .config import DATA_DIR, SystemConfig
from .demo import _font, draw_scene
from .schemas import Detection, ElderProfile, Person, TriggerEvent
from .system import MonitoringSystem, PipelineResult, ProfileError, load_profile, make_cross_checker
from .tts import DEFAULT_RATE, NullSpeaker, Speaker, make_speaker, speech_text

log = logging.getLogger(__name__)
MED_DIR = DATA_DIR / "medications"

# ---- 外觀 ----
HEADER = "#134e4a"
PRIMARY = "#0f766e"
PRIMARY_DARK = "#115e59"
PRIMARY_SOFT = "#ccfbf1"
BG = "#eef2f1"
CARD = "#ffffff"
BORDER = "#dbe4e2"
TEXT = "#1e293b"
MUTED = "#64748b"
TRACK = "#e2e8f0"
VIDEO_BG = "#0b1416"
FONT = "Microsoft JhengHei UI"
RISK_STYLE = {  # 主色、淺底色、中文、圖示
    "high": ("#dc2626", "#fef2f2", "高風險", "!"),
    "medium": ("#ea580c", "#fff7ed", "中度風險", "!"),
    "low": ("#16a34a", "#f0fdf4", "低風險", "✓"),
    "uncertain": ("#64748b", "#f1f5f9", "無法確定", "?"),
}
ALERT_LEVELS = ("high", "medium")       # 要念出來、要按「我知道了」的等級
AUTO_CLEAR_S = 12.0                     # 低風險／無法確定的卡片停留秒數
POLL_MS = 15


def _style(level: str) -> tuple[str, str, str, str]:
    return RISK_STYLE.get(level, RISK_STYLE["uncertain"])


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
        self.fps_limit: Optional[float] = None   # None：由鏡頭本身的速度決定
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
            self.fps_limit = 15.0
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(s)
            if not self.cap.isOpened():
                raise RuntimeError(f"無法開啟影片：{s}")
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
            self.fps_limit = fps if 1 <= fps <= 60 else 25.0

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
class Detected:
    """最近一次辨識的結果（畫面執行緒用它疊圖，右側面板用它顯示進度）。"""
    shown: list[Detection]
    persons: list[Person]
    targets: list[str]
    wrists: int
    progress: dict[str, int]
    fired: list[str]


@dataclass
class FrameState:
    image: np.ndarray                 # 已畫好偵測框、縮放成視窗大小的 RGB 影像
    targets: list[str]                # 畫面中的食物／藥物
    wrists: int
    progress: dict[str, int]
    fps: float                        # 畫面更新速度
    fired: list[str] = field(default_factory=list)   # 手還在上面、已判斷過的物品
    det_fps: float = 0.0              # 辨識速度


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
# 小元件：圓角卡片、圓角按鈕、圓形圖示
# ======================================================================
def round_rect(c: tk.Canvas, x0: float, y0: float, x1: float, y1: float, r: float, **kw) -> int:
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    pts = [x0 + r, y0, x0 + r, y0, x1 - r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y0 + r, x1, y1 - r, x1, y1 - r,
           x1, y1, x1 - r, y1, x1 - r, y1, x0 + r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y1 - r, x0, y0 + r,
           x0, y0 + r, x0, y0]
    return c.create_polygon(pts, smooth=True, **kw)


class RoundCard(tk.Canvas):
    """圓角卡片。內容放在 .body；fit=True 時高度跟著內容，否則填滿可用空間。"""

    def __init__(self, parent, fill: str = CARD, outline: str = BORDER, radius: int = 16, pad: int = 16,
                 parent_bg: str = BG, fit: bool = True, border: int = 1):
        super().__init__(parent, bg=parent_bg, highlightthickness=0, bd=0, height=40)
        self.fill, self.outline, self.radius, self.pad, self.fit, self.border = fill, outline, radius, pad, fit, border
        self.body = tk.Frame(self, bg=fill)
        self._win = self.create_window(pad, pad, window=self.body, anchor="nw")
        self.bind("<Configure>", self._redraw)
        if fit:
            self.body.bind("<Configure>", self._fit, add="+")

    def _fit(self, _e=None) -> None:
        h = self.body.winfo_reqheight() + 2 * self.pad
        if int(float(self.cget("height"))) != h:
            self.config(height=h)

    def _redraw(self, _e=None) -> None:
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        self.delete("bg")
        b = self.border
        round_rect(self, b, b, w - b - 1, h - b - 1, self.radius, fill=self.fill,
                   outline=self.outline if b else self.fill, width=max(b, 1), tags="bg")
        self.tag_lower("bg")
        self.itemconfig(self._win, width=max(w - 2 * self.pad, 10))
        if not self.fit:
            self.itemconfig(self._win, height=max(h - 2 * self.pad, 10))

    def set_colors(self, fill: str, outline: str) -> None:
        self.fill, self.outline = fill, outline
        self.body.config(bg=fill)
        self._redraw()


class PillButton(tk.Canvas):
    """圓角按鈕（滑過會變色）。"""

    def __init__(self, parent, text: str, command: Callable[[], None], font, fill: str, fg: str, hover: str,
                 parent_bg: str = CARD, padx: int = 22, pady: int = 10):
        tw, th = font.measure(text), font.metrics("linespace")
        w, h = tw + 2 * padx, th + 2 * pady
        super().__init__(parent, width=w, height=h, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self.fill, self.hover, self.command = fill, hover, command
        self._shape = round_rect(self, 1, 1, w - 1, h - 1, h / 2, fill=fill, outline=fill)
        self.create_text(w / 2, h / 2, text=text, font=font, fill=fg)
        self.bind("<Enter>", lambda _e: self.itemconfig(self._shape, fill=self.hover, outline=self.hover))
        self.bind("<Leave>", lambda _e: self.itemconfig(self._shape, fill=self.fill, outline=self.fill))
        self.bind("<ButtonRelease-1>", lambda _e: self.command())


def badge(c: tk.Canvas, size: int, color: str, text: str, font, bg: str) -> None:
    """圓形圖示（風險燈號、頭像）。"""
    c.delete("all")
    c.config(bg=bg)
    c.create_oval(2, 2, size - 2, size - 2, fill=color, outline=color)
    c.create_text(size / 2, size / 2 + 1, text=text, font=font, fill="white")


# ======================================================================
# 主視窗
# ======================================================================
class MonitorApp:
    def __init__(self, root, cfg: SystemConfig, meds: str, source: str = "0", speaker: Optional[Speaker] = None,
                 mirror: bool = True, repeat_after_s: float = 15.0, max_repeats: int = 1, med_dir: Path = MED_DIR):
        from tkinter import font as tkfont

        self.tk = tk
        self.root = root
        self.cfg = cfg
        self.speaker: Speaker = speaker or NullSpeaker()
        self.repeat_after_s = repeat_after_s
        self.max_repeats = max_repeats
        self.source_name = source
        self.mirror = mirror
        self.med_dir = Path(med_dir)
        self.editor = None             # 開著的「新增／編輯長者」表單

        self.profiles = list_profiles(self.med_dir)
        meds_path = Path(meds).resolve()
        if not any(p.resolve() == meds_path for p, _ in self.profiles):
            self.profiles.append((meds_path, load_profile(meds_path)))
        self.profile_path = meds_path
        self.profile = next(pr for p, pr in self.profiles if p.resolve() == meds_path)

        self.system: Optional[MonitoringSystem] = None
        self.retriever = None
        self.verifier = None           # 交叉確認（接真實 YOLO-World 時才會設定）
        self._stop = threading.Event()
        self._frame_q: "queue.Queue[FrameState]" = queue.Queue(maxsize=1)
        self._event_q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analyze")
        self._raw_cond = threading.Condition()
        self._raw: Optional[np.ndarray] = None
        self._raw_id = 0
        self._detected: Optional[Detected] = None
        self._det_fps = 0.0
        self._idx = 0
        self._view_size = (960, 600)
        self._reader: Optional[threading.Thread] = None
        self._photo = None
        self._thumb_photo = None
        self.current: Optional[AlertRecord] = None
        self.history: list[AlertRecord] = []
        self._repeat_at = 0.0
        self._repeats_left = 0
        self._clear_at = 0.0
        self._acked: Optional[AlertRecord] = None
        self._last_fps = 0.0
        self._last_panel = None
        self._next_status = 0.0
        self._state = "loading"
        self.status_text = "準備中"

        self.f = {
            "title": tkfont.Font(family=FONT, size=17, weight="bold"),
            "subtitle": tkfont.Font(family=FONT, size=10),
            "h2": tkfont.Font(family=FONT, size=13, weight="bold"),
            "h3": tkfont.Font(family=FONT, size=12, weight="bold"),
            "body": tkfont.Font(family=FONT, size=12),
            "small": tkfont.Font(family=FONT, size=10),
            "tiny": tkfont.Font(family=FONT, size=9),
            "alert_title": tkfont.Font(family=FONT, size=24, weight="bold"),
            "alert_body": tkfont.Font(family=FONT, size=15),
            "button": tkfont.Font(family=FONT, size=13, weight="bold"),
            "badge": tkfont.Font(family=FONT, size=26, weight="bold"),
            "avatar": tkfont.Font(family=FONT, size=18, weight="bold"),
        }
        self._pil_font = _font(16)
        self._build()
        self._show_profile()
        self._set_idle()
        self._worker = threading.Thread(target=self._worker_loop, name="detect", daemon=True)
        self._worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(POLL_MS, self._poll)

    # ------------------------------------------------------------------ 版面
    def _build(self) -> None:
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
        self._styles(ttk)

        # ---- 標題列
        head = tk.Frame(r, bg=HEADER)
        head.pack(fill="x")
        logo = tk.Canvas(head, width=44, height=44, bg=HEADER, highlightthickness=0)
        logo.pack(side="left", padx=(20, 12), pady=14)
        badge(logo, 44, PRIMARY, "藥", self.f["h2"], HEADER)
        titles = tk.Frame(head, bg=HEADER)
        titles.pack(side="left", pady=8)
        tk.Label(titles, text="長者用藥監測系統", font=self.f["title"], bg=HEADER, fg="white").pack(anchor="w")
        tk.Label(titles, text="拿起食物時，即時檢查是否與目前用藥相衝", font=self.f["subtitle"], bg=HEADER,
                 fg="#99d5cf").pack(anchor="w")

        self.clock = tk.Label(head, font=self.f["h2"], bg=HEADER, fg="white")
        self.clock.pack(side="right", padx=(10, 22))
        self.status_dot = tk.Label(head, text="● 準備中", font=self.f["h3"], bg="#1f5f5a", fg="#fcd34d", padx=14, pady=5)
        self.status_dot.pack(side="right", padx=10)
        self.elder_var = tk.StringVar()
        names = [self._profile_label(p, pr) for p, pr in self.profiles]
        self.elder_box = ttk.Combobox(head, textvariable=self.elder_var, values=names, state="readonly", width=32,
                                      font=self.f["body"], style="Elder.TCombobox")
        self.elder_box.pack(side="right", padx=(4, 14))
        self.elder_box.bind("<<ComboboxSelected>>", self._on_select_elder)
        PillButton(head, "＋ 新增", self.open_new_elder, self.f["small"], "#1f5f5a", "white", PRIMARY,
                   parent_bg=HEADER, padx=12, pady=6).pack(side="right", padx=(0, 6))
        PillButton(head, "✎ 編輯", self.open_edit_elder, self.f["small"], "#1f5f5a", "white", PRIMARY,
                   parent_bg=HEADER, padx=12, pady=6).pack(side="right", padx=(0, 6))
        tk.Label(head, text="目前長者", font=self.f["small"], bg=HEADER, fg="#99d5cf").pack(side="right", padx=(0, 6))

        # ---- 底部：狀態與設定（先放，避免被主體擠掉）
        foot = tk.Frame(r, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        foot.pack(fill="x", side="bottom")
        self.tts_var = tk.BooleanVar(value=not isinstance(self.speaker, NullSpeaker))
        ttk.Checkbutton(foot, text="語音提醒", variable=self.tts_var, command=self._on_toggle_tts,
                        style="Foot.TCheckbutton").pack(side="right", padx=(8, 18))
        self.rate_var = tk.IntVar(value=int(getattr(self.speaker, "rate", DEFAULT_RATE)))
        self.rate_val = self._slider(foot, "語速", self.rate_var, -5, 8, self._on_rate, 110, lambda v: f"{v:+d}")
        self.n_var = tk.IntVar(value=self.cfg.trigger.consecutive_frames)
        ttk.Spinbox(foot, from_=2, to=20, width=3, textvariable=self.n_var, font=self.f["small"],
                    command=self._on_settings, style="Foot.TSpinbox").pack(side="right", padx=(0, 10))
        self.n_var.trace_add("write", lambda *_: self._on_settings())
        tk.Label(foot, text="連續幀數", font=self.f["small"], bg=CARD, fg=TEXT).pack(side="right", padx=(16, 6))
        self.th_var = tk.DoubleVar(value=self.cfg.trigger.distance_threshold)
        self.th_val = self._slider(foot, "距離門檻", self.th_var, 0.02, 0.30, self._on_settings, 150,
                                   lambda v: f"{v:.2f}")
        # 狀態文字最後放：視窗太窄時被截掉的是它，不是設定
        self.status = tk.Label(foot, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w")
        self.status.pack(side="left", fill="x", expand=True, padx=18, pady=10)

        # ---- 主體：右（資料、偵測、紀錄）先放，左（鏡頭＋提醒卡）占用剩下的空間
        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=18, pady=16)
        right = tk.Frame(body, bg=BG, width=410)
        right.pack(side="right", fill="y", padx=(16, 0))
        right.pack_propagate(False)
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        self._build_alert(left)
        vid = RoundCard(left, fill=VIDEO_BG, outline=VIDEO_BG, radius=18, pad=8, fit=False, border=0)
        vid.pack(fill="both", expand=True)
        self.video = tk.Canvas(vid.body, bg=VIDEO_BG, highlightthickness=0, width=640, height=400)
        self.video.pack(fill="both", expand=True)
        self._vid_item = self.video.create_image(0, 0, anchor="center")
        self._live_bg = round_rect(self.video, 12, 12, 128, 44, 16, fill="#111c1f", outline="")
        self._live_txt = self.video.create_text(26, 28, text="● 即時畫面", anchor="w", font=self.f["small"], fill="#f87171")
        self._fps_txt = self.video.create_text(0, 28, text="", anchor="e", font=self.f["small"], fill="#cbd5e1")
        self._msg_bg = None
        self._msg_txt = self.video.create_text(0, 0, text="", font=self.f["h2"], fill="#e2e8f0")
        self.video.bind("<Configure>", self._on_video_resize)

        self._build_info(right)
        self._build_detect(right)
        self._build_history(right, ttk)

    def _styles(self, ttk) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("H.Treeview", font=self.f["small"], rowheight=36, background=CARD, fieldbackground=CARD,
                        foreground=TEXT, borderwidth=0, relief="flat")
        style.layout("H.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.map("H.Treeview", background=[("selected", PRIMARY_SOFT)], foreground=[("selected", TEXT)])
        style.configure("H.Treeview.Heading", font=self.f["tiny"], background=CARD, foreground=MUTED, relief="flat",
                        borderwidth=0, padding=(4, 6))
        style.map("H.Treeview.Heading", background=[("active", CARD)])
        style.configure("Elder.TCombobox", padding=6, fieldbackground="white", background="white", arrowsize=16)
        style.configure("Foot.TCheckbutton", background=CARD, font=self.f["small"], foreground=TEXT)
        style.map("Foot.TCheckbutton", background=[("active", CARD)], indicatorcolor=[("selected", PRIMARY)])
        style.configure("Foot.Horizontal.TScale", background=PRIMARY, troughcolor=TRACK, sliderthickness=16,
                        borderwidth=0, lightcolor=PRIMARY, darkcolor=PRIMARY, bordercolor=CARD)
        style.configure("Foot.TSpinbox", arrowsize=12, padding=2)
        style.configure("Vertical.TScrollbar", background=TRACK, troughcolor=CARD, borderwidth=0, arrowsize=0)

    def _slider(self, parent, label: str, var, lo, hi, on_change, length: int, fmt) -> tk.Label:
        from tkinter import ttk

        val = tk.Label(parent, text=fmt(var.get()), font=self.f["h3"], bg=CARD, fg=PRIMARY_DARK, width=5, anchor="w")
        val.pack(side="right")

        def changed(_v=None):
            if isinstance(var, tk.IntVar):
                var.set(int(round(float(var.get()))))
            val.config(text=fmt(var.get()))
            on_change()

        ttk.Scale(parent, from_=lo, to=hi, orient="horizontal", length=length, variable=var, command=changed,
                  style="Foot.Horizontal.TScale").pack(side="right", padx=(0, 6))
        tk.Label(parent, text=label, font=self.f["small"], bg=CARD, fg=TEXT).pack(side="right", padx=(16, 6))
        return val

    def _section(self, parent, title: str, hint: str = "", expand: bool = False) -> tk.Frame:
        card = RoundCard(parent, fit=not expand, pad=14)
        card.pack(fill="both" if expand else "x", expand=expand, pady=(0, 12))
        top = tk.Frame(card.body, bg=CARD)
        top.pack(fill="x", pady=(0, 8))
        tk.Frame(top, bg=PRIMARY, width=4, height=18).pack(side="left", padx=(0, 8))
        tk.Label(top, text=title, font=self.f["h2"], bg=CARD, fg=TEXT).pack(side="left")
        hint_lbl = tk.Label(top, text=hint, font=self.f["tiny"], bg=CARD, fg=MUTED)
        hint_lbl.pack(side="right")
        inner = tk.Frame(card.body, bg=CARD)
        inner.pack(fill="both", expand=True)
        inner.hint = hint_lbl  # type: ignore[attr-defined]
        return inner

    def _build_alert(self, left) -> None:
        self.alert_card = RoundCard(left, radius=18, pad=18, border=2)
        self.alert_card.pack(side="bottom", fill="x", pady=(14, 0))
        self.alert = self.alert_card.body
        self.alert_icon = tk.Canvas(self.alert, width=72, height=72, highlightthickness=0)
        self.alert_icon.pack(side="left", anchor="n", padx=(0, 16))
        self.alert_thumb = tk.Label(self.alert, bd=0)
        self.alert_thumb.pack(side="right", anchor="n", padx=(14, 0))
        inner = tk.Frame(self.alert)
        inner.pack(side="left", fill="both", expand=True)
        self.alert_inner = inner
        self.alert_title = tk.Label(inner, font=self.f["alert_title"], anchor="w")
        self.alert_title.pack(fill="x")
        self.alert_body = tk.Label(inner, font=self.f["alert_body"], fg=TEXT, anchor="w", justify="left",
                                   wraplength=620)
        self.alert_body.pack(fill="x", pady=(4, 4))
        self.alert_meta = tk.Label(inner, font=self.f["small"], fg=MUTED, anchor="w", justify="left")
        self.alert_meta.pack(fill="x")
        btns = tk.Frame(inner)
        btns.pack(fill="x", pady=(10, 0))
        self.alert_btns = btns
        self.btn_ack = PillButton(btns, "✓  我知道了", self.acknowledge, self.f["button"], PRIMARY, "white",
                                  PRIMARY_DARK)
        self.btn_replay = PillButton(btns, "🔊  再念一次", self.replay, self.f["button"], "#e2e8f0", TEXT, "#cbd5e1")
        inner.bind("<Configure>", lambda e: (self.alert_body.config(wraplength=max(e.width - 10, 200)),
                                             self.alert_meta.config(wraplength=max(e.width - 10, 200))))

    def _build_info(self, right) -> None:
        box = self._section(right, "長者資料")
        top = tk.Frame(box, bg=CARD)
        top.pack(fill="x")
        self.avatar = tk.Canvas(top, width=52, height=52, highlightthickness=0, bg=CARD)
        self.avatar.pack(side="left", padx=(0, 12))
        col = tk.Frame(top, bg=CARD)
        col.pack(side="left", fill="x", expand=True)
        self.info_name = tk.Label(col, font=self.f["h2"], bg=CARD, fg=TEXT, anchor="w", justify="left", wraplength=300)
        self.info_name.pack(fill="x")
        self.info_chips = tk.Frame(col, bg=CARD)
        self.info_chips.pack(fill="x", pady=(4, 0))
        self.info_detail = tk.Label(box, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w", justify="left",
                                    wraplength=360)
        self.info_detail.pack(fill="x", pady=(10, 8))
        tk.Frame(box, bg=BORDER, height=1).pack(fill="x", pady=(0, 8))
        tk.Label(box, text="目前用藥", font=self.f["tiny"], bg=CARD, fg=MUTED, anchor="w").pack(fill="x")
        self.info_meds = tk.Frame(box, bg=CARD)
        self.info_meds.pack(fill="x", pady=(4, 0))

    def _build_detect(self, right) -> None:
        det = self._section(right, "目前偵測", "手靠近物品並停留，進度滿了就會判斷")
        self.det_summary = tk.Label(det, font=self.f["small"], bg=CARD, fg=MUTED, anchor="w", justify="left")
        self.det_summary.pack(fill="x")
        self.det_canvas = tk.Canvas(det, bg=CARD, height=36, highlightthickness=0)
        self.det_canvas.pack(fill="x", pady=(6, 0))

    def _build_history(self, right, ttk) -> None:
        hist = self._section(right, "今日紀錄", "點一下可回顧", expand=True)
        self.history_hint = hist.hint
        self.tree = ttk.Treeview(hist, columns=("time", "item", "risk"), show="headings", height=8, style="H.Treeview")
        for col, text, w in (("time", "時間", 80), ("item", "物品", 120), ("risk", "結果", 130)):
            self.tree.heading(col, text=text, anchor="w")
            self.tree.column(col, width=w, anchor="w")
        for lvl, (fg, _bg, _zh, _ic) in RISK_STYLE.items():
            self.tree.tag_configure(lvl, foreground=fg)
        self.tree.tag_configure("sep", foreground=MUTED, background="#f8fafc")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_history_select)

    @staticmethod
    def _profile_label(path: Path, p: ElderProfile) -> str:
        return f"{p.name}（{path.stem}）"

    def _chip(self, parent, text: str, fg: str = PRIMARY_DARK, bg: str = "#e6f4f1") -> None:
        tk.Label(parent, text=text, font=self.f["tiny"], bg=bg, fg=fg, padx=8, pady=2).pack(side="left", padx=(0, 6))

    def _show_profile(self) -> None:
        p = self.profile
        self.elder_var.set(self._profile_label(self.profile_path, p))
        name = p.name.split("（")[0] or p.name
        badge(self.avatar, 52, PRIMARY, name[:1], self.f["avatar"], CARD)
        self.info_name.config(text=p.name)
        for w in self.info_chips.winfo_children():
            w.destroy()
        self._chip(self.info_chips, f"{p.age} 歲")
        if p.living_alone:
            self._chip(self.info_chips, "獨居", "#9a3412", "#ffedd5")
        self._chip(self.info_chips, f"用藥 {len(p.medications)} 種")
        detail = []
        if p.conditions:
            detail.append("疾病：" + "、".join(p.conditions))
        if p.caregivers:
            detail.append("通知對象：" + "、".join(f"{c.get('name', '')}（{c.get('relation', '')}）" for c in p.caregivers))
        self.info_detail.config(text="\n".join(detail) or "—")
        for w in self.info_meds.winfo_children():
            w.destroy()
        if not p.medications:
            tk.Label(self.info_meds, text="（無用藥資料）", font=self.f["body"], bg=CARD, fg=MUTED).pack(anchor="w")
        for m in p.medications:
            row = tk.Frame(self.info_meds, bg=CARD)
            row.pack(fill="x", pady=3)
            dot = tk.Canvas(row, width=12, height=12, bg=CARD, highlightthickness=0)
            dot.create_oval(2, 2, 11, 11, fill=PRIMARY, outline="")
            dot.pack(side="left", anchor="n", pady=(7, 0), padx=(0, 8))
            sub = "・".join(x for x in (m.dose, m.schedule) if x)
            # 放得下就把劑量與時間放同一行右側（清單比較短），放不下才換到下一行
            one_line = self.f["body"].measure(m.name) + self.f["small"].measure(sub) + 40 <= 340
            col = tk.Frame(row, bg=CARD)
            col.pack(side="left", fill="x", expand=True)
            tk.Label(col, text=m.name, font=self.f["body"], bg=CARD, fg=TEXT, anchor="w", justify="left",
                     wraplength=330).pack(side="left" if one_line else "top", fill="x")
            if sub:
                tk.Label(col, text=sub, font=self.f["small"], bg=CARD, fg=MUTED, anchor="e" if one_line else "w") \
                    .pack(side="right" if one_line else "top", fill="x", pady=(3, 0) if one_line else 0)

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
            return MonitoringSystem(profile, self.cfg, retriever=self.retriever, verifier=self.verifier)
        return MonitoringSystem(profile, self.cfg, retriever=self.retriever, vlm=self.system.vlm,
                                notifier=self.system.notifier, verifier=self.verifier)

    def _worker_loop(self) -> None:
        """辨識執行緒：先開影像來源（畫面馬上出現），再準備知識庫與模型，之後不斷辨識最新一幀。"""
        try:
            source = FrameSource(self.source_name, mirror=self.mirror)
        except Exception as e:
            log.exception("無法開啟影像來源")
            self._post("error", str(e))
            return
        self._reader = threading.Thread(target=self._reader_loop, args=(source,), name="frames", daemon=True)
        self._reader.start()
        try:
            self._post("status", ("loading", "準備知識庫…"))
            self.system = self._make_system(self.profile)
            if not source.needs_detector:  # 合成情境：偵測結果由畫面執行緒直接處理
                self._post("status", ("running", "監測中"))
                return
            self._post("status", ("loading", "載入辨識模型…"))
            from .edge.detector import UltralyticsAnalyzer

            analyzer = UltralyticsAnalyzer(self.cfg.detector)
            self._post("status", ("loading", "模型暖機中…"))
            analyzer.warmup()  # 暖機完才顯示「監測中」，之後手拿食物馬上會累積進度
            self.verifier = make_cross_checker(self.cfg)
            if self.system is not None:
                self.system.verifier = self.verifier
            self._post("status", ("running", "監測中"))
            last_id, t_prev, det_dt = 0, time.perf_counter(), None
            while not self._stop.is_set():
                with self._raw_cond:
                    if self._raw_id == last_id:
                        self._raw_cond.wait(0.3)
                    if self._raw_id == last_id or self._raw is None:
                        if self._reader is not None and not self._reader.is_alive():
                            break
                        continue
                    frame, last_id = self._raw, self._raw_id
                dets, persons = analyzer.analyze(frame)
                self._process(frame, dets, persons)
                now = time.perf_counter()
                dt = now - t_prev  # 平均「間隔」再取倒數；直接平均瞬間速度會高估
                det_dt = dt if det_dt is None else 0.8 * det_dt + 0.2 * dt
                self._det_fps = 1.0 / max(det_dt, 1e-6)
                t_prev = now
        except Exception as e:  # 顯示在畫面上，不讓程式無聲當掉
            log.exception("辨識執行緒錯誤")
            self._post("error", str(e))

    def _process(self, frame: np.ndarray, dets: list[Detection], persons: list[Person]) -> None:
        """一次辨識結果 → 觸發規則；更新給畫面疊圖用的最新結果。"""
        if self.system is None:
            return
        if self.system.profile is not self.profile:  # UI 切換了長者
            self.system = self._make_system(self.profile)
        system = self.system
        for ev in system.trigger.update(self._idx, time.time(), frame.shape[:2], dets, persons, frame):
            self._submit(system, ev)
        self._idx += 1
        shown = [d for d in dets if d.confidence >= self.cfg.trigger.min_det_conf]  # 只畫系統實際採用的偵測
        self._detected = Detected(
            shown, persons, list(dict.fromkeys(d.label for d in shown if d.category in ("food", "medicine"))),
            sum(len(p.wrists(self.cfg.trigger.min_wrist_conf)) for p in persons),
            system.trigger.progress(), system.trigger.fired_labels())

    def _reader_loop(self, source: FrameSource) -> None:
        """畫面執行緒：讀每一幀、疊上最近的偵測結果、縮放成視窗大小。"""
        import cv2

        fps, avg_dt, t_prev, first = 0.0, 0.0, time.perf_counter(), True
        try:
            while not self._stop.is_set():
                t_start = time.perf_counter()
                ok, frame, dets, persons = source.read()
                if not ok:
                    self._post("status", ("stopped", "影片已播放完畢"))
                    break
                if dets is not None:  # 合成情境：每幀都有偵測結果
                    self._process(frame, dets, persons)
                    det_fps = fps
                else:
                    with self._raw_cond:
                        self._raw, self._raw_id = frame, self._raw_id + 1
                        self._raw_cond.notify()
                    det_fps = self._det_fps
                d = self._detected
                view = draw_scene(frame, d.shown, d.persons, self.cfg.trigger.distance_threshold, self._pil_font) \
                    if d is not None else frame
                cw, ch = self._view_size
                h, w = view.shape[:2]
                scale = min(cw / w, ch / h)
                size = (max(1, int(w * scale)), max(1, int(h * scale)))
                view = cv2.resize(view, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
                now = time.perf_counter()
                dt = now - t_prev
                avg_dt = dt if first else 0.85 * avg_dt + 0.15 * dt
                fps = 1.0 / max(avg_dt, 1e-6)
                t_prev, first = now, False
                state = FrameState(view, d.targets if d else [], d.wrists if d else 0, d.progress if d else {}, fps,
                                   d.fired if d else [], det_fps)
                try:
                    self._frame_q.get_nowait()
                except queue.Empty:
                    pass
                self._frame_q.put(state)
                if source.fps_limit:
                    wait = 1.0 / source.fps_limit - (time.perf_counter() - t_start)
                    if wait > 0:
                        self._stop.wait(wait)
        except Exception as e:
            log.exception("畫面執行緒錯誤")
            self._post("error", str(e))
        finally:
            source.close()
            with self._raw_cond:
                self._raw_cond.notify_all()

    def _submit(self, system: MonitoringSystem, ev: TriggerEvent) -> None:
        import cv2

        thumb = None
        if ev.keyframe is not None:
            h, w = ev.keyframe.shape[:2]
            thumb = cv2.resize(ev.keyframe, (200, int(200 * h / w)))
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
        if now >= self._next_status:  # 時鐘與狀態列每 0.5 秒更新一次就夠
            self._next_status = now + 0.5
            self.clock.config(text=datetime.now().strftime("%m/%d  %H:%M:%S"))
            self._update_status()
        self.root.after(POLL_MS, self._poll)

    def _handle_event(self, kind: str, payload: Any) -> None:
        if kind == "status":
            state, text = payload
            self._state = state
            self.status_text = text
            fg, bg = {"running": ("#86efac", "#1f5f5a"), "loading": ("#fcd34d", "#1f5f5a"),
                      "stopped": ("#e2e8f0", "#1f5f5a")}.get(state, ("white", "#1f5f5a"))
            self.status_dot.config(text=f"● {text}", fg=fg, bg=bg)
            self._video_message("" if state == "running" else text)
        elif kind == "error":
            self._state = "error"
            self.status_dot.config(text="● 發生錯誤", fg="#fecaca", bg="#7f1d1d")
            self._video_message(f"發生錯誤：{payload}")
        elif kind == "analyzing":
            if self.current is None or self.current.level not in ALERT_LEVELS:
                self._show_card("uncertain", f"正在分析「{payload}」…", "查詢這位長者的用藥與交互作用資料中。",
                                "", buttons=False, icon=("…", PRIMARY), colors=(CARD, PRIMARY))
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
        _, _, zh, _ = _style(rec.level)
        self.tree.insert("", 0, iid=str(len(self.history) - 1),
                         values=(rec.when.strftime("%H:%M:%S"), rec.item, f"●  {zh}"), tags=(rec.level,))
        self.history_hint.config(text=f"共 {len(self.history)} 筆・點一下可回顧")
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
        parts = [rec.when.strftime("%H:%M:%S"), rec.profile.name]
        if cited:
            meds = "、".join(dict.fromkeys(e.matched_medication for e in cited if e.matched_medication))
            if meds:
                parts.append(f"相關用藥：{meds}")
            parts.append(f"依據：{'、'.join(f'{e.eid}（{e.kb_id}）' for e in cited)}")
        if any(n.audience == "family" for n in rec.result.notifications):
            parts.append("已通知家人")
        title = f"{_style(rec.level)[2]}　{rec.item}"
        alert = rec.level in ALERT_LEVELS
        self._show_card(rec.level, title, a.reason, "　・　".join(parts), buttons=alert, thumb=rec.thumb)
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
                   thumb: Optional[np.ndarray] = None, icon: Optional[tuple[str, str]] = None,
                   colors: Optional[tuple[str, str]] = None) -> None:
        fg, bg, _, sym = _style(level)
        fill, outline = colors or (bg, fg)
        self.alert_card.set_colors(fill, outline)
        for w in (self.alert_inner, self.alert_title, self.alert_body, self.alert_meta, self.alert_btns,
                  self.alert_thumb):
            w.config(bg=fill)
        for b in (self.btn_ack, self.btn_replay):
            b.config(bg=fill)
        sym, color = icon or (sym, fg)
        badge(self.alert_icon, 72, color, sym, self.f["badge"], fill)
        self.alert_title.config(text=title, fg=color)
        self.alert_body.config(text=body)
        self.alert_meta.config(text=meta)
        self._show_buttons(buttons)
        if thumb is not None:
            from PIL import Image, ImageTk

            self._thumb_photo = ImageTk.PhotoImage(Image.fromarray(np.ascontiguousarray(thumb[:, :, ::-1])))
            self.alert_thumb.config(image=self._thumb_photo)
        else:
            self._thumb_photo = None
            self.alert_thumb.config(image="")

    def _show_buttons(self, show: bool) -> None:
        # 整排按鈕一起收起來，卡片才會縮回去（空的 Frame 會保留原本高度）
        if show:
            self.alert_btns.pack(fill="x", pady=(10, 0))
            self.btn_ack.pack(side="left")
            self.btn_replay.pack(side="left", padx=12)
        else:
            self.btn_ack.pack_forget()
            self.btn_replay.pack_forget()
            self.alert_btns.pack_forget()

    def _set_idle(self) -> None:
        self.current = None
        self._clear_at = 0.0
        self._repeats_left = 0
        self._show_card("low", "監測中", "拿起食物或藥物時，手停留在物品上約 1–2 秒，系統會自動判斷是否與目前用藥有交互作用。",
                        "高風險、中度風險會以語音提醒並通知家人；低風險與無法確定只記錄。", buttons=False,
                        icon=("✓", PRIMARY), colors=("#f0fdfa", "#99f6e4"))
        self.alert_title.config(fg=PRIMARY_DARK)

    # ---- 鏡頭畫面
    def _on_video_resize(self, e) -> None:
        self._view_size = (max(e.width, 320), max(e.height, 240))
        self.video.coords(self._vid_item, e.width // 2, e.height // 2)
        self.video.coords(self._fps_txt, e.width - 18, 28)
        self._place_message()

    def _render_frame(self, st: FrameState) -> None:
        from PIL import Image, ImageTk

        img = Image.fromarray(st.image)
        if self._photo is not None and (self._photo.width(), self._photo.height()) == img.size:
            self._photo.paste(img)  # 同尺寸直接覆寫，比每幀建新圖快
        else:
            self._photo = ImageTk.PhotoImage(img)
            self.video.itemconfig(self._vid_item, image=self._photo)
        self._last_fps = st.fps
        det = "" if self.source_name.startswith("sim") else f"　辨識 {st.det_fps:.1f} 次/秒"
        self.video.itemconfig(self._fps_txt, text=f"畫面 {st.fps:.0f} FPS{det}")
        self._render_panel(st)

    def _render_panel(self, st: FrameState) -> None:
        n = self.cfg.trigger.consecutive_frames
        key = (tuple(st.targets), st.wrists, tuple(sorted(st.progress.items())), tuple(st.fired), n)
        if key == self._last_panel:  # 沒變就不重畫
            return
        self._last_panel = key
        self.det_summary.config(text=f"✋ 手腕 {st.wrists} 個　　🍽 物品：{'、'.join(st.targets) or '（無）'}")
        c = self.det_canvas
        c.delete("all")
        width = max(c.winfo_width(), 300)
        rows = [(label, n, True) for label in st.fired] + \
               [(label, cnt, False) for label, cnt in sorted(st.progress.items(), key=lambda kv: -kv[1])]
        height = 32 * max(1, min(len(rows), 3)) + 4  # 有幾列就多高，留空間給今日紀錄
        if int(float(c.cget("height"))) != height:
            c.config(height=height)
        if not rows:
            c.create_text(4, 18, text="手還沒有靠近任何物品", anchor="w", font=self.f["small"], fill=MUTED)
        for i, (label, cnt, fired) in enumerate(rows[:3]):
            y = 16 + i * 32
            c.create_text(4, y, text=label, anchor="w", font=self.f["body"], fill=TEXT)
            x0, x1 = 96, width - 86
            c.create_line(x0, y, x1, y, width=12, capstyle="round", fill=TRACK)
            frac = min(cnt / max(n, 1), 1.0)
            if frac > 0:
                c.create_line(x0, y, x0 + max((x1 - x0) * frac, 1), y, width=12, capstyle="round",
                              fill="#5eead4" if fired else PRIMARY)
            c.create_text(width - 4, y, text="✓ 已判斷" if fired else f"{cnt} / {n}", anchor="e",
                          font=self.f["small"], fill=PRIMARY_DARK if fired else MUTED)

    def _video_message(self, text: str) -> None:
        self.video.itemconfig(self._msg_txt, text=text)
        self._place_message()

    def _place_message(self) -> None:
        if self._msg_bg is not None:
            self.video.delete(self._msg_bg)
            self._msg_bg = None
        text = self.video.itemcget(self._msg_txt, "text")
        cw, ch = max(self.video.winfo_width(), 320), max(self.video.winfo_height(), 240)
        # 畫面已經出現時，訊息放在下方；還沒有畫面時放正中間
        y = ch - 48 if self._photo is not None else ch // 2
        self.video.coords(self._msg_txt, cw // 2, y)
        if text:
            tw = self.f["h2"].measure(text)
            self._msg_bg = round_rect(self.video, cw // 2 - tw // 2 - 22, y - 22, cw // 2 + tw // 2 + 22, y + 22, 22,
                                      fill="#0f172a", outline="")
            self.video.tag_raise(self._msg_txt)

    def _update_status(self) -> None:
        emb = getattr(self.retriever, "embedder", None) if self.retriever is not None else None
        if emb is None:
            sem = "準備中"
        elif getattr(emb, "ready", True):
            sem = "就緒"
        else:
            sem = "載入中（先用精確比對）"
        det = {"yolo-world": "YOLO-World", "yolo11n": "YOLO11n"}.get(self.cfg.detector.backend, self.cfg.detector.backend)
        src = "合成情境" if self.source_name.startswith("sim") else (
            f"鏡頭 {self.source_name}" if self.source_name.isdigit() else Path(self.source_name).name[:24])
        voice = getattr(self.speaker, "voice_name", "") or ("關閉" if isinstance(self.speaker, NullSpeaker) else self.speaker.name)
        self.status.config(text=f"來源：{src}　　偵測：{det}　　語意模型：{sem}　　語音：{voice}")
        if self._photo is not None and self._state == "loading":  # 畫面出現後，把載入訊息移到下方
            self._place_message()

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
            self._show_buttons(False)
            self.alert_meta.config(text=self.alert_meta.cget("text").split("\n")[0] + "\n✓ 已確認")
            self._clear_at = time.time() + 5.0

    def replay(self) -> None:
        if self.current is not None:
            self._say(self.current.speech)

    def _on_toggle_tts(self) -> None:
        if not self.tts_var.get():
            self.speaker.stop()

    def _on_rate(self) -> None:
        set_rate = getattr(self.speaker, "set_rate", None)
        if set_rate is not None:
            set_rate(int(self.rate_var.get()))

    def _on_settings(self) -> None:
        try:
            self.cfg.trigger.distance_threshold = round(float(self.th_var.get()), 3)
            self.cfg.trigger.consecutive_frames = max(2, int(self.n_var.get()))
        except (ValueError, tk.TclError):
            pass
        if hasattr(self, "th_val"):
            self.th_val.config(text=f"{self.cfg.trigger.distance_threshold:.2f}")

    def _on_select_elder(self, _evt=None) -> None:
        label = self.elder_var.get()
        for path, prof in self.profiles:
            if self._profile_label(path, prof) == label:
                if Path(path).resolve() == Path(self.profile_path).resolve():
                    return
                self.select_elder(path)
                return

    # ---- 新增／編輯長者
    def open_new_elder(self) -> None:
        self._open_editor(None)

    def open_edit_elder(self) -> None:
        self._open_editor(self.profile)

    def _open_editor(self, profile: Optional[ElderProfile]):
        from .profile_editor import ProfileEditor

        if self.editor is not None and self.editor.winfo_exists():
            self.editor.lift()
            return self.editor
        self.editor = ProfileEditor(self.root, self.f, self._on_profile_saved, profile=profile,
                                    path=self.profile_path if profile is not None else None, med_dir=self.med_dir)
        return self.editor

    def _on_profile_saved(self, path: Path, profile: ElderProfile) -> None:
        """表單存檔後：更新選單；新增的長者直接切換過去，編輯目前長者則立即改用新資料。"""
        path = Path(path).resolve()
        self.profiles = list_profiles(self.med_dir)
        if not any(p.resolve() == path for p, _ in self.profiles):
            self.profiles.append((path, profile))
        self.profiles = [(p, profile if p.resolve() == path else pr) for p, pr in self.profiles]
        self.elder_box.config(values=[self._profile_label(p, pr) for p, pr in self.profiles])
        if path == Path(self.profile_path).resolve():
            self.profile_path, self.profile = path, profile   # 辨識執行緒會在下一幀改用新資料
            self._show_profile()
            self.tree.insert("", 0, values=(datetime.now().strftime("%H:%M:%S"), f"— 已更新 {profile.name} 的資料 —", ""),
                             tags=("sep",))
        else:
            self.select_elder(path)

    def select_elder(self, path: Path) -> None:
        path = Path(path).resolve()
        prof = next((pr for p, pr in self.profiles if p.resolve() == path), None) or load_profile(path)
        self.profile_path, self.profile = path, prof  # 辨識執行緒會在下一幀換成這位長者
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
        with self._raw_cond:
            self._raw_cond.notify_all()
        try:
            self.speaker.close()
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._worker.join(timeout=2.0)
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        self.root.destroy()


def run_app(cfg: SystemConfig, meds: str, source: str = "0", tts: bool = True, voice: str = "",
            rate: int = DEFAULT_RATE, mirror: bool = True) -> None:
    try:  # 高解析度螢幕不模糊
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    speaker = make_speaker(tts, voice=voice, rate=rate)
    MonitorApp(root, cfg, meds, source=source, speaker=speaker, mirror=mirror)
    root.mainloop()
