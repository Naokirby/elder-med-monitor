"""用真實拍攝的影片評估：漏報、誤報、風險等級正確率、觸發時間。

  python -m elder_med_monitor eval-videos                      # 讀 data/eval_videos/labels.csv
  python -m elder_med_monitor eval-videos --det-fps 4          # 模擬每秒辨識幾次（介面實測約 4 次）

labels.csv（用 Excel 編輯即可，存成 UTF-8 CSV）：
  file,meds,expect_item,expect_risk,note
  pomelo_01.mp4,elder_001.json,柚子,high,手拿柚子停留約 2 秒
  walk_01.mp4,elder_001.json,,,只是走過桌子，不該觸發

- expect_item 留空：這段影片不應該觸發任何判斷。
- expect_risk 可留空：只檢查有沒有觸發到對的物品。
- meds 寫 data/medications/ 裡的檔名。

流程與介面相同：YOLO-World 偵測＋手腕 → 觸發規則 → 檢索 → 判斷 → 交叉確認。
不發通知、不存影格。影片不會被修改或上傳。
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import DATA_DIR, SystemConfig
from .notify.notifier import Notifier
from .system import MonitoringSystem, load_profile

VIDEO_DIR = DATA_DIR / "eval_videos"
MED_DIR = DATA_DIR / "medications"
LABEL_FIELDS = ["file", "meds", "expect_item", "expect_risk", "note"]


@dataclass
class Label:
    file: str
    meds: str
    expect_item: str = ""
    expect_risk: str = ""
    note: str = ""


@dataclass
class VideoResult:
    file: str
    meds: str
    expect_item: str
    expect_risk: str
    note: str
    duration_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)   # 每次觸發：時間、物品、風險、是否被交叉確認擋下
    hit: Optional[bool] = None          # 有預期物品時：有沒有觸發到它
    false_triggers: int = 0             # 觸發到不該觸發的物品（或不該觸發的影片卻觸發）
    false_alerts: int = 0               # 其中真的發出提醒（high／medium）的次數：長者和家人實際會收到的錯誤提醒
    duplicates: int = 0                 # 同一個預期物品觸發超過一次
    risk: Optional[str] = None          # 預期物品第一次觸發時的風險等級
    risk_ok: Optional[bool] = None
    first_trigger_s: Optional[float] = None
    error: str = ""

    @property
    def passed(self) -> bool:
        if self.error:
            return False
        if not self.expect_item:
            return self.false_triggers == 0
        return bool(self.hit) and self.false_triggers == 0 and self.risk_ok is not False


def read_labels(path: Path) -> list[Label]:
    with open(path, encoding="utf-8-sig", newline="") as f:   # Excel 存的 CSV 會帶 BOM
        rows = list(csv.DictReader(f))
    if rows and "file" not in rows[0]:
        raise ValueError(f"{path} 第一行要是欄位名稱：{','.join(LABEL_FIELDS)}")
    out = []
    for r in rows:
        if not (r.get("file") or "").strip() or r["file"].strip().startswith("#"):
            continue
        out.append(Label(**{k: (r.get(k) or "").strip() for k in LABEL_FIELDS}))
    return out


def write_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(LABEL_FIELDS)
        w.writerow(["# 範例：pomelo_01.mp4", "elder_001.json", "柚子", "high", "手拿柚子停留約 2 秒（# 開頭的行會被略過）"])
        w.writerow(["# 範例：walk_01.mp4", "elder_001.json", "", "", "只是走過桌子，不該觸發"])


def evaluate_video(path: Path, label: Label, cfg: SystemConfig, analyzer, verifier=None, retriever=None,
                   det_fps: float = 4.0) -> VideoResult:
    """跑完一段影片。每秒只辨識 det_fps 張（模擬介面上的實際速度），觸發規則看的是這些幀。"""
    import cv2

    res = VideoResult(**asdict(label))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        res.error = f"無法開啟影片：{path}"
        return res
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 1 <= fps <= 240 else 30.0
    step = max(1, round(fps / det_fps))
    profile = load_profile(MED_DIR / label.meds if not Path(label.meds).is_absolute() else label.meds)
    system = MonitoringSystem(profile, cfg, retriever=retriever, notifier=Notifier(cfg.notify, channels=[]),
                              verifier=verifier)
    raw_idx = idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_idx % step == 0:
                t = raw_idx / fps
                dets, persons = analyzer.analyze(frame)
                for r in system.process_frame(idx, t, frame.shape[:2], dets, persons, frame):
                    a = r.assessment
                    res.events.append({"t": round(t, 2), "item": r.event.interacted_label, "risk": a.risk_level,
                                       "cross_check_blocked": a.model.endswith("+cross-check"),
                                       "reason": a.reason})
                idx += 1
            raw_idx += 1
    finally:
        cap.release()
    res.duration_s = round(raw_idx / fps, 2)
    target = [e for e in res.events if label.expect_item and e["item"] == label.expect_item]
    res.false_triggers = len(res.events) - len(target)
    res.false_alerts = sum(1 for e in res.events if e not in target and e["risk"] in ("high", "medium"))
    if label.expect_item:
        res.hit = bool(target)
        res.duplicates = max(len(target) - 1, 0)
        if target:
            res.first_trigger_s = target[0]["t"]
            res.risk = target[0]["risk"]
            res.risk_ok = (res.risk == label.expect_risk) if label.expect_risk else None
    return res


def summarize(results: list[VideoResult], det_fps: float, elapsed_s: float) -> dict[str, Any]:
    pos = [r for r in results if r.expect_item and not r.error]
    neg = [r for r in results if not r.expect_item and not r.error]
    with_risk = [r for r in pos if r.risk_ok is not None]
    times = [r.first_trigger_s for r in pos if r.first_trigger_s is not None]
    return {
        "videos": len(results),
        "errors": sum(1 for r in results if r.error),
        "passed": sum(r.passed for r in results),
        "positive_videos": len(pos),
        "hits": sum(bool(r.hit) for r in pos),
        "misses": sum(not r.hit for r in pos),
        "recall": round(sum(bool(r.hit) for r in pos) / len(pos), 4) if pos else None,
        "negative_videos": len(neg),
        "negative_with_trigger": sum(r.false_triggers > 0 for r in neg),
        "false_triggers_total": sum(r.false_triggers for r in results),
        "false_alerts_total": sum(r.false_alerts for r in results),
        "duplicate_triggers": sum(r.duplicates for r in pos),
        "risk_correct": f"{sum(bool(r.risk_ok) for r in with_risk)}/{len(with_risk)}" if with_risk else None,
        "blocked_by_cross_check": sum(e["cross_check_blocked"] for r in results for e in r.events),
        "first_trigger_s_mean": round(sum(times) / len(times), 2) if times else None,
        "det_fps": det_fps,
        "elapsed_s": round(elapsed_s, 1),
    }


def to_markdown(results: list[VideoResult], summary: dict[str, Any]) -> str:
    s = summary
    lines = [
        "| 項目 | 結果 |", "|---|---|",
        f"| 影片數 | {s['videos']}（通過 {s['passed']}，無法讀取 {s['errors']}） |",
        f"| 應觸發的影片：抓到 | {s['hits']} / {s['positive_videos']}（漏報 {s['misses']}） |",
        f"| 不該觸發的影片：誤觸發 | {s['negative_with_trigger']} / {s['negative_videos']} |",
        f"| 觸發到錯的物品（全部影片） | {s['false_triggers_total']} 次 |",
        f"| 其中真的發出錯誤提醒（高／中風險） | {s['false_alerts_total']} 次 |",
        f"| 風險等級正確 | {s['risk_correct'] or '—'} |",
        f"| 被交叉確認擋下 | {s['blocked_by_cross_check']} 次 |",
        f"| 影片開始到第一次觸發（平均） | {s['first_trigger_s_mean'] if s['first_trigger_s_mean'] is not None else '—'} 秒 |",
        f"| 模擬辨識速度 | 每秒 {s['det_fps']} 次 |",
        "", "| 影片 | 長者 | 預期 | 觸發（秒：物品→風險） | 結果 |", "|---|---|---|---|---|",
    ]
    for r in results:
        exp = f"{r.expect_item}／{r.expect_risk or '不限'}" if r.expect_item else "不該觸發"
        ev = "、".join(f"{e['t']}s：{e['item']}→{e['risk']}{'（交叉確認擋下）' if e['cross_check_blocked'] else ''}"
                      for e in r.events) or "—"
        verdict = f"❌ {r.error}" if r.error else ("✅" if r.passed else "❌")
        lines.append(f"| {r.file} | {r.meds} | {exp} | {ev} | {verdict} |")
    return "\n".join(lines) + "\n"


def run(cfg: SystemConfig, labels_path: Path = VIDEO_DIR / "labels.csv", video_dir: Optional[Path] = None,
        det_fps: float = 4.0, out_dir: Optional[Path] = None, analyzer=None, verifier=None) -> dict[str, Any]:
    from .rag.retriever import PersonalizedRetriever
    from .system import make_cross_checker

    labels_path = Path(labels_path)
    video_dir = Path(video_dir) if video_dir else labels_path.parent
    if not labels_path.exists():
        write_template(labels_path)
        raise FileNotFoundError(f"已建立範本 {labels_path}，請填入影片清單後再執行")
    labels = read_labels(labels_path)
    if not labels:
        raise ValueError(f"{labels_path} 裡沒有影片（# 開頭的範例行會被略過）")
    cfg.save_keyframes = False
    if analyzer is None:
        from .edge.detector import UltralyticsAnalyzer

        analyzer = UltralyticsAnalyzer(cfg.detector)
        analyzer.warmup()
        verifier = make_cross_checker(cfg)
    retriever = PersonalizedRetriever(cfg.rag)
    t0 = time.perf_counter()
    results = []
    for lb in labels:
        p = video_dir / lb.file
        if not p.exists():
            r = VideoResult(**asdict(lb))
            r.error = "找不到影片檔"
        else:
            r = evaluate_video(p, lb, cfg, analyzer, verifier, retriever, det_fps)
        results.append(r)
        print(f"{'✅' if r.passed else '❌'} {lb.file}：{len(r.events)} 次觸發 {r.error}", flush=True)
    summary = summarize(results, det_fps, time.perf_counter() - t0)
    rep = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary,
           "videos": [{**asdict(r), "passed": r.passed} for r in results]}
    out_dir = Path(out_dir) if out_dir else DATA_DIR.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_videos.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "eval_videos.md").write_text(to_markdown(results, summary), encoding="utf-8")
    return rep
