"""影片評估工具：用合成情境做成影片檔，再用假的偵測器（回放情境的偵測結果）跑完整流程。"""
import csv
import json

import cv2
import pytest

from elder_med_monitor.simulation import default_scenarios
from elder_med_monitor.video_eval import Label, read_labels, run, summarize, write_template

SC = {s.name: s for s in default_scenarios()}


class ReplayAnalyzer:
    """依序回放每段影片的偵測結果（取代 YOLO）。"""

    def __init__(self):
        self.queue = []

    def load(self, scenario):
        self.queue = [(dets, persons) for _, _, _, dets, persons in scenario.frames(render=False)]

    def analyze(self, frame):
        return self.queue.pop(0) if self.queue else ([], [])


def _write_video(path, scenario, fps=8):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480))
    for _, _, img, _, _ in scenario.frames(render=True):
        w.write(img)
    w.release()


def test_labels_template_and_parsing(tmp_path):
    p = tmp_path / "labels.csv"
    write_template(p)
    assert read_labels(p) == []                       # 範例行（# 開頭）會被略過
    with open(p, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["a.mp4", "elder_001.json", "柚子", "high", ""])
    assert read_labels(p) == [Label("a.mp4", "elder_001.json", "柚子", "high", "")]


def test_run_counts_hits_misses_and_false_triggers(test_cfg, tmp_path, monkeypatch):
    rows = [  # 影片檔名, 情境, 預期物品, 預期風險
        ("pomelo.avi", "pomelo_statin", "柚子", "high"),      # 抓到、風險正確
        ("orange.avi", "orange_statin", "柳橙", "high"),      # 抓到，但風險實際是 low → 風險錯
        ("brief.avi", "brief_pass", "", ""),                  # 不該觸發，也沒觸發
        ("wrong.avi", "pomelo_statin", "香蕉", ""),            # 預期香蕉卻觸發柚子 → 漏報＋誤觸發
    ]
    with open(tmp_path / "labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "meds", "expect_item", "expect_risk", "note"])
        for file, sc, item, risk in rows:
            _write_video(tmp_path / file, SC[sc])
            w.writerow([file, SC[sc].elder_file, item, risk, ""])
        w.writerow(["missing.mp4", "elder_001.json", "柚子", "high", ""])   # 檔案不存在

    replay = ReplayAnalyzer()
    order = iter([SC[sc] for _, sc, _, _ in rows])
    import elder_med_monitor.video_eval as ve

    real_eval = ve.evaluate_video

    def eval_with_replay(path, label, *a, **kw):
        replay.load(next(order))
        return real_eval(path, label, *a, **kw)

    monkeypatch.setattr(ve, "evaluate_video", eval_with_replay)
    rep = run(test_cfg, tmp_path / "labels.csv", det_fps=8, out_dir=tmp_path, analyzer=replay)
    s = rep["summary"]
    by = {v["file"]: v for v in rep["videos"]}
    assert by["pomelo.avi"]["passed"] and by["pomelo.avi"]["risk"] == "high"
    assert by["pomelo.avi"]["first_trigger_s"] is not None
    assert not by["orange.avi"]["passed"] and by["orange.avi"]["risk"] == "low"
    assert by["brief.avi"]["passed"] and not by["brief.avi"]["events"]
    assert not by["wrong.avi"]["hit"] and by["wrong.avi"]["false_triggers"] == 1
    assert by["wrong.avi"]["false_alerts"] == 1   # 王阿嬤拿柚子是高風險：這次是真的發出錯誤提醒
    assert by["missing.mp4"]["error"] == "找不到影片檔"
    assert (s["hits"], s["misses"], s["negative_with_trigger"], s["errors"]) == (2, 1, 0, 1)
    assert s["risk_correct"] == "1/2" and s["passed"] == 2
    md = (tmp_path / "eval_videos.md").read_text(encoding="utf-8")
    assert "| pomelo.avi |" in md and "不該觸發" in md
    assert json.loads((tmp_path / "eval_videos.json").read_text(encoding="utf-8"))["summary"]["videos"] == 5


def test_missing_labels_creates_template(test_cfg, tmp_path):
    with pytest.raises(FileNotFoundError, match="已建立範本"):
        run(test_cfg, tmp_path / "labels.csv", analyzer=ReplayAnalyzer())
    assert (tmp_path / "labels.csv").exists()


def test_summary_handles_no_videos():
    s = summarize([], 4.0, 0.0)
    assert s["recall"] is None and s["videos"] == 0
