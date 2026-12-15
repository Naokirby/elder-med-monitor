"""產生評估報告用的數據：準確率、時間、樣本結果。結果存到 outputs/benchmark.json。

  python scripts/benchmark.py                 # 全部（需要 ultralytics 與 BGE-M3）
  python scripts/benchmark.py --skip-yolo     # 不跑真實影像與 YOLO 計時

量測時不發通知、不存關鍵影格，不會污染 outputs/notifications.jsonl。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from elder_med_monitor.cli import run_scenario  # noqa: E402
from elder_med_monitor.config import SystemConfig  # noqa: E402
from elder_med_monitor.rag.embedder import make_embedder  # noqa: E402
from elder_med_monitor.rag.retriever import PersonalizedRetriever  # noqa: E402
from elder_med_monitor.schemas import SEVERITY_RANK  # noqa: E402
from elder_med_monitor.simulation import default_scenarios  # noqa: E402
from elder_med_monitor.system import MonitoringSystem, load_profile  # noqa: E402
from elder_med_monitor.vlm import RuleBasedReasoner  # noqa: E402

MED = ROOT / "data" / "medications"
KF = ROOT / "outputs" / "keyframes"

# 真實鏡頭／照片樣本：人工看過影像後標註的實際物品（ground truth）
REAL_SAMPLES = [
    ("DEMO_20261213_211400_264578_香蕉_f547.jpg", "香蕉", "筆電鏡頭；手拿手機，螢幕上是香蕉圖片"),
    ("E002_20261214_184045_732869_香蕉_f32.jpg", "香蕉", "筆電鏡頭；手握香蕉，近距離"),
    ("E002_20261214_184130_100301_香蕉_f242.jpg", "香蕉", "筆電鏡頭；手拿香蕉"),
    ("E002_20261214_184857_757903_香蕉_f16.jpg", "香蕉", "筆電鏡頭；手拿香蕉"),
    ("E002_20261214_184946_275815_香蕉_f245.jpg", "香蕉", "筆電鏡頭；手拿香蕉（橫拿）"),
    ("E002_20261214_184953_535359_酒_f281.jpg", "香蕉", "筆電鏡頭；手拿香蕉（當時系統判為「酒」）"),
    ("E002_20261214_185822_419328_香蕉_f15.jpg", "香蕉", "筆電鏡頭；手拿香蕉，手臂伸長"),
    ("E002_20261213_210051_482942_綠花椰菜_f0.jpg", "綠花椰菜", "網路照片；竹篩上的綠花椰菜，無人"),
]

FOODS = ["柚子", "柳橙", "菠菜", "綠花椰菜", "蔓越莓", "牛奶", "咖啡", "起司", "香蕉", "酒", "甘草", "蘋果", "三明治"]

SYNONYMS = [  # (長者檔, 輸入名稱, 預期風險, 說明)
    ("elder_001", "葡萄柚", "high", "同義詞 → 柚子"),
    ("elder_001", "文旦", "high", "同義詞 → 柚子"),
    ("elder_001", "柚子汁", "high", "同義詞 → 柚子"),
    ("elder_001", "柳丁", "low", "同義詞 → 柳橙"),
    ("elder_001", "橘子", "uncertain", "只是外觀相似（柚子／柳橙），規則推理不下結論"),
    ("elder_002", "鮮奶", "medium", "同義詞 → 牛奶（甲狀腺素）"),
    ("elder_002", "優格", "medium", "同義詞 → 牛奶"),
    ("elder_002", "青花菜", "medium", "同義詞 → 綠花椰菜（Warfarin）"),
    ("elder_002", "蔓越莓汁", "medium", "同義詞 → 蔓越莓（Warfarin）"),
    ("elder_002", "杯裝飲品", "uncertain", "YOLO11n 的 cup，只能相似比對咖啡／牛奶"),
    ("elder_003", "啤酒", "high", "同義詞 → 酒（安眠藥）"),
    ("elder_003", "紅酒", "high", "同義詞 → 酒"),
    ("elder_003", "高粱", "high", "同義詞 → 酒"),
    ("elder_003", "拿鐵", "medium", "同義詞 → 咖啡（骨鬆藥）"),
]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, round(q / 100 * (len(xs) - 1))))
    return round(xs[i], 2)


def stats(xs):
    return {"n": len(xs), "mean": round(statistics.mean(xs), 2), "p50": pct(xs, 50), "p95": pct(xs, 95),
            "min": round(min(xs), 2), "max": round(max(xs), 2)} if xs else {"n": 0}


def quiet_cfg(embedder: str) -> SystemConfig:
    cfg = SystemConfig()
    cfg.rag.embedder = embedder
    cfg.notify.channels = ()
    cfg.save_keyframes = False
    return cfg


# ---------- 1. 合成情境 ----------
def scenario_eval(embedder: str) -> dict:
    cfg = quiet_cfg(embedder)
    make_embedder(embedder)  # 先載入，不算進延遲
    rows, rag, vlm, total, edge = [], [], [], [], []
    tp = fn = fp = tn = 0
    ok = n_risk = 0
    for sc in default_scenarios():
        r = run_scenario(sc, cfg)
        exp_n = (sc.expect_trigger_count if sc.expect_trigger_count >= 0 else 1) if sc.expect_trigger else 0
        n = r["triggered"]
        if sc.expect_trigger:
            tp += min(n, 1); fn += 0 if n else 1; fp += max(n - exp_n, 0)
        else:
            fp += n; tn += 0 if n else 1
        got = r["results"][0]["assessment"]["risk_level"] if r["results"] else None
        if sc.expect_trigger and sc.expect_risk:
            n_risk += 1; ok += int(got == sc.expect_risk)
        for res in r["results"]:
            t = res["timings_ms"]; rag.append(t["rag"]); vlm.append(t["vlm"]); total.append(t["total"])
        edge.append(r["edge_ms_per_frame"])
        ev = r["results"][0]["evidence"] if r["results"] else []
        rows.append({"scenario": sc.name, "description": sc.description, "elder": sc.elder_file,
                     "frames": r["frames"], "expect_trigger": exp_n, "triggered": n,
                     "expect_risk": sc.expect_risk, "risk": got,
                     "evidence": [f'{e["id"]}={e["kb_id"]}' for e in ev[:3]],
                     "reason": r["results"][0]["assessment"]["reason"] if r["results"] else "",
                     "pass": n == exp_n and (not sc.expect_risk or got == sc.expect_risk)})
    pos = tp + fn
    return {"embedder": embedder, "rows": rows,
            "metrics": {"trigger_recall": tp / pos, "miss_rate": fn / pos, "false_triggers": fp,
                        "negatives_correct": f"{tn}/{sum(not s.expect_trigger for s in default_scenarios())}",
                        "risk_accuracy": ok / n_risk, "risk_correct": f"{ok}/{n_risk}",
                        "pass": f"{sum(r['pass'] for r in rows)}/{len(rows)}"},
            "timing_ms": {"rag": stats(rag), "reasoner": stats(vlm), "pipeline_total": stats(total),
                          "trigger_rule_per_frame": stats(edge)}}


# ---------- 2. 知識庫樣本矩陣（長者 × 食物）----------
def expected_level(retriever: PersonalizedRetriever, profile, food: str) -> tuple[str, list[str]]:
    canon = retriever.aliases.canonical(food)
    gens = {m.generic.lower() for m in profile.medications}
    hits = [e for e in retriever.entries.values() if e.food == canon and gens & {d.lower() for d in e.drugs}]
    if not hits:
        return "uncertain", []
    top = max(SEVERITY_RANK[e.severity] for e in hits)
    return next(k for k, v in SEVERITY_RANK.items() if v == top), sorted(e.id for e in hits if SEVERITY_RANK[e.severity] == top)


def kb_matrix(embedder: str) -> dict:
    cfg = quiet_cfg(embedder)
    r = PersonalizedRetriever(cfg.rag, embedder=make_embedder(embedder))
    vlm = RuleBasedReasoner()
    rows, times = [], []
    for stem in ["elder_001", "elder_002", "elder_003", "elder_demo"]:
        p = load_profile(MED / f"{stem}.json")
        for food in FOODS:
            t0 = time.perf_counter()
            ev = r.retrieve([food], p)
            a = vlm.assess(None, p, [food], food, ev)
            times.append((time.perf_counter() - t0) * 1e3)
            exp, exp_ids = expected_level(r, p, food)
            e1 = ev[0].kb_id if ev else None
            rows.append({"elder": stem, "food": food, "expected": exp, "got": a.risk_level,
                         "level_ok": a.risk_level == exp,
                         "e1": e1, "e1_ok": (e1 in exp_ids) if exp_ids else None,
                         "cited": a.evidence})
    pos = [x for x in rows if x["expected"] != "uncertain"]
    neg = [x for x in rows if x["expected"] == "uncertain"]
    return {"rows": rows,
            "metrics": {"cases": len(rows), "level_accuracy": sum(x["level_ok"] for x in rows) / len(rows),
                        "positives": len(pos), "positives_correct": sum(x["level_ok"] for x in pos),
                        "negatives": len(neg), "negatives_correct": sum(x["level_ok"] for x in neg),
                        "e1_top1_accuracy": sum(bool(x["e1_ok"]) for x in pos) / len(pos),
                        "false_alerts": sum(x["got"] in ("high", "medium") and x["expected"] not in ("high", "medium") for x in rows)},
            "timing_ms": stats(times)}


def synonym_eval(embedder: str) -> dict:
    cfg = quiet_cfg(embedder)
    r = PersonalizedRetriever(cfg.rag, embedder=make_embedder(embedder))
    rows = []
    for stem, item, exp, note in SYNONYMS:
        p = load_profile(MED / f"{stem}.json")
        a = RuleBasedReasoner().assess(None, p, [item], item, r.retrieve([item], p))
        rows.append({"elder": stem, "input": item, "canonical": r.aliases.canonical(item), "expected": exp,
                     "got": a.risk_level, "ok": a.risk_level == exp, "note": note})
    return {"rows": rows, "accuracy": sum(x["ok"] for x in rows) / len(rows)}


# ---------- 3. 真實影像（YOLO）＋計時 ----------
def real_images() -> dict:
    import cv2

    from elder_med_monitor.edge.detector import UltralyticsAnalyzer

    out = {}
    for backend in ["yolo-world", "yolo11n"]:
        cfg = SystemConfig()
        cfg.detector.backend = backend
        an = UltralyticsAnalyzer(cfg.detector)
        rows, det_t, pose_t = [], [], []
        for fname, truth, note in REAL_SAMPLES:
            img = cv2.imdecode(np.fromfile(str(KF / fname), np.uint8), cv2.IMREAD_COLOR)
            an.analyze(img)  # 暖機
            dets = []
            for _ in range(3):
                t0 = time.perf_counter(); dets = an.detect(img); det_t.append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter(); persons = an.pose(img); pose_t.append((time.perf_counter() - t0) * 1e3)
            foods = sorted({(d.label, round(d.confidence, 2)) for d in dets
                            if d.category in ("food", "medicine") and d.confidence >= cfg.trigger.min_det_conf},
                           key=lambda x: -x[1])
            wrists = sum(len(p.wrists(cfg.trigger.min_wrist_conf)) for p in persons)
            labels = [f for f, _ in foods]
            rows.append({"file": fname, "truth": truth, "note": note, "detected": foods,
                         "top": labels[0] if labels else None,
                         "hit": truth in labels, "top_ok": bool(labels) and labels[0] == truth,
                         "wrong_labels": [f for f in labels if f != truth], "wrists": wrists,
                         "size": f"{img.shape[1]}x{img.shape[0]}"})
        out[backend] = {"rows": rows,
                        "recall": sum(r["hit"] for r in rows) / len(rows),
                        "top1": sum(r["top_ok"] for r in rows) / len(rows),
                        "with_wrong_label": sum(bool(r["wrong_labels"]) for r in rows),
                        "timing_ms": {"detect": stats(det_t), "pose": stats(pose_t),
                                      "per_frame": round(statistics.mean(det_t) + statistics.mean(pose_t), 1),
                                      "fps_estimate": round(1000 / (statistics.mean(det_t) + statistics.mean(pose_t)), 1)}}
    return out


def startup_time(runs: int = 2) -> dict:
    """從下指令到第一幀處理完（demo、不開視窗），各跑幾次。"""
    img = KF / REAL_SAMPLES[1][0]
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-m", "elder_med_monitor", "demo", "--meds", str(MED / "elder_002.json"),
                        "--source", str(img), "--no-window", "--max-frames", "1", "--no-save-keyframe"],
                       cwd=ROOT, capture_output=True, check=True)
        times.append(round(time.perf_counter() - t0, 1))
    return {"runs_s": times}


def bge_load_time() -> float:
    code = ("import time;t=time.perf_counter();from elder_med_monitor.rag.embedder import BGEM3Embedder;"
            "BGEM3Embedder();print(round(time.perf_counter()-t,1))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return float(r.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-yolo", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    rep = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    print("1/5 合成情境（BGE-M3）…", flush=True); rep["scenarios_bge"] = scenario_eval("bge-m3")
    print("2/5 合成情境（hashing）…", flush=True); rep["scenarios_hashing"] = scenario_eval("hashing")
    print("3/5 知識庫樣本矩陣、同義詞…", flush=True)
    rep["kb_matrix"] = {"bge-m3": kb_matrix("bge-m3"), "hashing": kb_matrix("hashing")}
    rep["synonyms"] = {"bge-m3": synonym_eval("bge-m3"), "hashing": synonym_eval("hashing")}
    if not args.skip_yolo:
        print("4/5 真實影像（YOLO-World、YOLO11n）…", flush=True); rep["real_images"] = real_images()
        print("5/5 啟動時間…", flush=True)
        rep["startup"] = startup_time(); rep["startup"]["bge_m3_load_s"] = bge_load_time()
    rep["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "outputs" / "benchmark.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成（{rep['elapsed_s']} 秒）→ {out}")


if __name__ == "__main__":
    main()
