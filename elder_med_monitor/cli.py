"""命令列入口。

  python -m elder_med_monitor offline  --meds data/medications/elder_001.json --items 柚子 [--image x.jpg]
  python -m elder_med_monitor simulate [--scenario pomelo_statin]
  python -m elder_med_monitor evaluate
  python -m elder_med_monitor run      --meds data/medications/elder_001.json --source 0|video.mp4
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from .config import DATA_DIR, PROJECT_ROOT, SystemConfig
from .system import MonitoringSystem, PipelineResult, ProfileError, load_profile, make_cross_checker

MED_DIR = DATA_DIR / "medications"


def _read_image(path: str) -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)  # 支援中文路徑
    if img is None:
        raise SystemExit(f"無法讀取影像：{path}")
    return img


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _items_from_args(args, cfg: SystemConfig) -> tuple[list[str], np.ndarray | None, tuple | None]:
    """--items 優先；沒有時用 YOLO 從 --image 偵測食物（信心高的排前面）。
    回傳 (物品, 影像, 信心最高那個食物的框)；框只有自動偵測時才有，交叉確認要用。"""
    image = _read_image(args.image) if args.image else None
    items = [s.strip() for s in (args.items or "").replace("，", ",").split(",") if s.strip()]
    bbox = None
    if not items:
        if image is None:
            raise SystemExit("請提供 --items，或提供 --image 讓偵測器辨識物品")
        from .edge.detector import UltralyticsAnalyzer

        foods = sorted((d for d in UltralyticsAnalyzer(cfg.detector).detect(image) if d.category == "food"),
                       key=lambda d: -d.confidence)
        items = list(dict.fromkeys(d.label for d in foods))
        bbox = tuple(foods[0].bbox) if foods else None
        print(f"偵測到的食物：{'、'.join(items) or '（無）'}", file=sys.stderr)
    return items, image, bbox


def cmd_offline(args, cfg: SystemConfig) -> int:
    profile = load_profile(args.meds)
    items, image, bbox = _items_from_args(args, cfg)
    system = MonitoringSystem(profile, cfg)
    if bbox is not None:  # 由 YOLO 從照片偵測時，和即時模式一樣，要提醒前用 YOLO11n 再確認一次
        system.verifier = make_cross_checker(cfg)
    res = system.analyze_offline(items, image, bbox=bbox)
    _print(res.assessment.to_dict() if args.json_only else res.to_dict())
    return 0


def run_scenario(sc, cfg: SystemConfig, system_cache: dict | None = None) -> dict:
    profile = load_profile(MED_DIR / sc.elder_file)
    system = MonitoringSystem(profile, cfg)
    results: list[PipelineResult] = []
    edge_ms: list[float] = []
    for idx, ts, img, dets, persons in sc.frames(render=True):
        t0 = time.perf_counter()
        events = system.trigger.update(idx, ts, (img.shape[0], img.shape[1]), dets, persons, img)
        edge_ms.append((time.perf_counter() - t0) * 1e3)
        for ev in events:
            results.append(system.handle_event(ev))
    return {
        "scenario": sc.name,
        "description": sc.description,
        "elder": profile.name,
        "frames": len(sc.wrist_track),
        "triggered": len(results),
        "results": [r.to_dict() for r in results],
        "edge_ms_per_frame": round(float(np.mean(edge_ms)), 4) if edge_ms else 0.0,
    }


def cmd_simulate(args, cfg: SystemConfig) -> int:
    from .simulation import default_scenarios

    scs = [s for s in default_scenarios() if not args.scenario or s.name == args.scenario]
    if not scs:
        raise SystemExit(f"找不到情境 {args.scenario}")
    out = [run_scenario(s, cfg) for s in scs]
    _print(out)
    return 0


def evaluate(cfg: SystemConfig) -> dict:
    """以合成情境計算：觸發誤報／漏報、風險等級正確率、各階段延遲。"""
    from .simulation import default_scenarios

    rows = []
    tp = fp = fn = tn = 0
    risk_ok = risk_total = 0
    latencies, edge = [], []
    for sc in default_scenarios():
        r = run_scenario(sc, cfg)
        n = r["triggered"]
        expected_n = (sc.expect_trigger_count if sc.expect_trigger_count >= 0 else 1) if sc.expect_trigger else 0
        if sc.expect_trigger:
            tp += min(n, 1)
            fn += 0 if n else 1
            fp += max(n - expected_n, 0)  # 多餘的重複觸發也算誤報
        else:
            fp += n
            tn += 0 if n else 1
        got = r["results"][0]["assessment"]["risk_level"] if r["results"] else None
        if sc.expect_trigger and sc.expect_risk:
            risk_total += 1
            risk_ok += int(got == sc.expect_risk)
        for res in r["results"]:
            latencies.append(res["timings_ms"]["total"])
        edge.append(r["edge_ms_per_frame"])
        rows.append({
            "scenario": sc.name, "description": sc.description,
            "expect_trigger": expected_n, "triggered": n,
            "expect_risk": sc.expect_risk, "risk": got,
            "pass": n == expected_n and (not sc.expect_risk or got == sc.expect_risk),
        })
    pos = tp + fn
    return {
        "scenarios": rows,
        "metrics": {
            "trigger_recall": round(tp / pos, 4) if pos else None,
            "miss_rate": round(fn / pos, 4) if pos else None,
            "false_triggers": fp,
            "negative_scenarios_correct": f"{tn}/{sum(1 for s in default_scenarios() if not s.expect_trigger)}",
            "risk_accuracy": round(risk_ok / risk_total, 4) if risk_total else None,
            "mean_pipeline_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
            "mean_edge_trigger_ms_per_frame": round(float(np.mean(edge)), 4) if edge else None,
            "vlm_backend": cfg.vlm.backend,
        },
    }


def cmd_evaluate(args, cfg: SystemConfig) -> int:
    rep = evaluate(cfg)
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _print(rep["metrics"])
    passed = sum(r["pass"] for r in rep["scenarios"])
    print(f"情境通過：{passed}/{len(rep['scenarios'])}")
    return 0 if passed == len(rep["scenarios"]) else 1


def cmd_run(args, cfg: SystemConfig) -> int:
    """即時流程：攝影機／影片 → YOLO 偵測＋姿態 → 觸發 → RAG → VLM → 通知。"""
    import cv2

    from .edge.detector import UltralyticsAnalyzer
    from .rag.embedder import make_embedder
    from .rag.retriever import PersonalizedRetriever

    retriever = PersonalizedRetriever(cfg.rag, embedder=make_embedder(cfg.rag.embedder, background=True))
    retriever.wait_for_embedder = False  # 模型還沒載完時先用精確查詢，觸發不用等
    system = MonitoringSystem(load_profile(args.meds), cfg, retriever=retriever)
    analyzer = UltralyticsAnalyzer(cfg.detector)
    analyzer.warmup()  # 第一次辨識的初始化先做掉
    system.verifier = make_cross_checker(cfg)  # 要提醒前用 YOLO11n 再確認一次物品
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"無法開啟影像來源：{args.source}")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets, persons = analyzer.analyze(frame)
            for res in system.process_frame(idx, time.time(), frame.shape[:2], dets, persons, frame):
                _print(res.to_dict())
            idx += 1
            if args.max_frames and idx >= args.max_frames:
                break
    finally:
        cap.release()
    print(f"共處理 {idx} 幀", file=sys.stderr)
    return 0


def cmd_demo(args, cfg: SystemConfig) -> int:
    """筆電鏡頭即時展示（有畫面）。"""
    from .demo import run_demo

    if args.n:
        cfg.trigger.consecutive_frames = args.n
    if args.threshold:
        cfg.trigger.distance_threshold = args.threshold
    run_demo(cfg, args.meds, source=args.source, mirror=not args.no_mirror, window=not args.no_window,
             max_frames=args.max_frames)
    return 0


def cmd_eval_videos(args, cfg: SystemConfig) -> int:
    """用真實影片評估漏報、誤報、風險正確率（見 video_eval.py）。"""
    from .video_eval import VIDEO_DIR, run

    try:
        rep = run(cfg, Path(args.labels) if args.labels else VIDEO_DIR / "labels.csv",
                  Path(args.video_dir) if args.video_dir else None, det_fps=args.det_fps)
    except (FileNotFoundError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    _print(rep["summary"])
    print("詳細結果：outputs/eval_videos.json、outputs/eval_videos.md（表格可直接貼進報告）", file=sys.stderr)
    return 0


def cmd_app(args, cfg: SystemConfig) -> int:
    """圖形介面＋語音提醒。"""
    from .app import run_app

    if args.n:
        cfg.trigger.consecutive_frames = args.n
    if args.threshold:
        cfg.trigger.distance_threshold = args.threshold
    run_app(cfg, args.meds, source=args.source, tts=not args.no_tts, voice=args.voice, rate=args.rate,
            mirror=not args.no_mirror)
    return 0


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="JSON 設定檔（覆寫預設值）")
    common.add_argument("--vlm", choices=["rule", "gemini", "openai", "qwen-local"], help="覆寫 VLM 後端")
    common.add_argument("--embedder", choices=["auto", "bge-m3", "hashing"], help="覆寫嵌入模型")
    common.add_argument("--detector", choices=["yolo-world", "yolo11n"], help="覆寫偵測器")
    common.add_argument("--no-save-keyframe", action="store_true", help="不儲存關鍵影格")
    common.add_argument("-v", "--verbose", action="store_true")
    p = argparse.ArgumentParser(prog="elder_med_monitor", description="長者用藥監測系統")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_parser(name: str, **kw):
        return sub.add_parser(name, parents=[common], **kw)

    o = add_parser("offline", help="離線原型：一張影像＋用藥清單 → JSON")
    o.add_argument("--meds", required=True, help="這位長者的用藥檔案")
    o.add_argument("--image")
    o.add_argument("--items", help="偵測到的物品，逗號分隔；省略則用 YOLO 從 --image 偵測")
    o.add_argument("--json-only", action="store_true", help="只輸出規格書的三欄位 JSON")

    s = add_parser("simulate", help="跑合成情境（不需鏡頭）")
    s.add_argument("--scenario")

    add_parser("evaluate", help="以合成情境計算誤報、漏報、延遲")

    r = add_parser("run", help="即時：攝影機或影片")
    r.add_argument("--meds", required=True, help="這位長者的用藥檔案")
    r.add_argument("--source", default="0")
    r.add_argument("--max-frames", type=int, default=0)

    dm = add_parser("demo", help="舊版純 OpenCV 鏡頭視窗（備用；平常請用 app）")
    dm.add_argument("--meds", default=str(MED_DIR / "elder_demo.json"),
                    help="這位長者的用藥檔案（預設為展示用長者）")
    dm.add_argument("--source", default="0", help="鏡頭編號（0 為內建鏡頭）、影片檔或圖片")
    dm.add_argument("--n", type=int, default=0, help="連續幀數 N（覆寫設定）")
    dm.add_argument("--threshold", type=float, default=0.0, help="距離門檻（覆寫設定）")
    dm.add_argument("--no-mirror", action="store_true", help="不要左右翻轉畫面")
    dm.add_argument("--no-window", action="store_true", help="不開視窗（測試用）")
    dm.add_argument("--max-frames", type=int, default=0)

    for stream in (sys.stdout, sys.stderr):  # Windows cp950 主控台遇到少數字元時不要整個崩潰
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(errors="replace")
    ap = add_parser("app", help="圖形介面：鏡頭畫面、長者資料、風險提醒卡、今日紀錄，並以語音念出提醒")
    ap.add_argument("--meds", default=str(MED_DIR / "elder_demo.json"), help="這位長者的用藥檔案（介面中也可切換）")
    ap.add_argument("--source", default="0", help="鏡頭編號、影片檔、圖片，或 sim／sim:<情境> 播放合成情境")
    ap.add_argument("--n", type=int, default=0, help="連續幀數 N（覆寫設定）")
    ap.add_argument("--threshold", type=float, default=0.0, help="距離門檻（覆寫設定）")
    ap.add_argument("--no-tts", action="store_true", help="關閉語音")
    ap.add_argument("--voice", default="", help="指定 Windows 語音名稱（預設自動選台灣中文）")
    ap.add_argument("--rate", type=int, default=2, help="語速 -10（慢）～10（快），預設 2；介面下方也可即時調整")
    ap.add_argument("--no-mirror", action="store_true", help="不要左右翻轉畫面")

    ev = add_parser("eval-videos", help="用真實影片評估漏報、誤報、風險正確率（影片清單：data/eval_videos/labels.csv）")
    ev.add_argument("--labels", default="", help="影片清單 CSV（預設 data/eval_videos/labels.csv）")
    ev.add_argument("--video-dir", default="", help="影片所在資料夾（預設與清單相同）")
    ev.add_argument("--det-fps", type=float, default=4.0, help="每秒辨識幾次（介面實測約 4 次）")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg = SystemConfig.load(args.config)
    if args.vlm:
        cfg.vlm.backend = args.vlm
    if args.embedder:
        cfg.rag.embedder = args.embedder
    if args.detector:
        cfg.detector.backend = args.detector
    if args.no_save_keyframe:
        cfg.save_keyframes = False
    if not cfg.notify.source:  # 每筆通知紀錄標上來源，之後分析時可以只看真實使用（鏡頭／影片）
        from .notify.notifier import source_kind

        cfg.notify.source = {"offline": "offline", "simulate": "sim", "evaluate": "sim", "eval-videos": "video"}.get(args.cmd) \
            or source_kind(getattr(args, "source", "0"))
    cmds = {"offline": cmd_offline, "simulate": cmd_simulate, "evaluate": cmd_evaluate,
            "run": cmd_run, "demo": cmd_demo, "app": cmd_app, "eval-videos": cmd_eval_videos}
    try:
        return cmds[args.cmd](args, cfg)
    except ProfileError as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
