"""整合測試：觸發 → 檢索 → 推理 → 通知，以及隱私、設定、CLI。"""
import json
from pathlib import Path

import pytest

from elder_med_monitor.cli import evaluate, main
from elder_med_monitor.config import SystemConfig
from elder_med_monitor.notify.notifier import JsonlChannel, Notifier
from elder_med_monitor.simulation import default_scenarios
from elder_med_monitor.system import MonitoringSystem


def _run(sc, cfg, profiles, notifier):
    sys_ = MonitoringSystem(profiles[Path(sc.elder_file).stem], cfg, notifier=notifier)
    results = []
    for idx, ts, img, dets, persons in sc.frames():
        results += sys_.process_frame(idx, ts, img.shape[:2], dets, persons, img)
    return results


@pytest.mark.parametrize("sc", default_scenarios(), ids=lambda s: s.name)
def test_scenario(sc, test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    results = _run(sc, test_cfg, profiles, notifier)
    expected = (sc.expect_trigger_count if sc.expect_trigger_count >= 0 else 1) if sc.expect_trigger else 0
    assert len(results) == expected
    if sc.expect_risk:
        assert results[0].assessment.risk_level == sc.expect_risk


def test_notification_policy(test_cfg, profiles, console_notifier):
    notifier, ch = console_notifier
    sc = {s.name: s for s in default_scenarios()}
    _run(sc["pomelo_statin"], test_cfg, profiles, notifier)
    assert {n.audience for n in ch.sent} == {"elder", "family"}
    assert "獨居" in next(n.title for n in ch.sent if n.audience == "family")
    ch.sent.clear()
    _run(sc["apple_no_evidence"], test_cfg, profiles, notifier)
    assert [n.audience for n in ch.sent] == ["log"]  # uncertain 不打擾家人（低誤報）


def test_only_one_keyframe_saved_per_event(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    sc = {s.name: s for s in default_scenarios()}["long_hold_once"]
    results = _run(sc, test_cfg, profiles, notifier)
    files = list(Path(test_cfg.keyframe_dir).glob("*.jpg"))
    assert len(files) == len(results) == 1
    assert results[0].event.keyframe is None  # 處理完已釋放


def test_privacy_mode_saves_nothing(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    test_cfg.save_keyframes = False
    _run(default_scenarios()[0], test_cfg, profiles, notifier)
    assert not Path(test_cfg.keyframe_dir).exists()


def test_jsonl_log(tmp_path, test_cfg, profiles):
    p = tmp_path / "n.jsonl"
    _run(default_scenarios()[0], test_cfg, profiles, Notifier(channels=[JsonlChannel(str(p))]))
    lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and lines[0]["risk_level"] == "high"


def test_offline_prototype_output_json(test_cfg, profiles, console_notifier):
    notifier, _ = console_notifier
    res = MonitoringSystem(profiles["elder_001"], test_cfg, notifier=notifier).analyze_offline(["葡萄柚"])
    d = res.to_dict()
    assert d["assessment"]["risk_level"] == "high"
    assert d["evidence"][0]["id"] == "E1"
    json.dumps(d, ensure_ascii=False)  # 可序列化


def test_config_override(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"trigger": {"consecutive_frames": 8}, "rag": {"top_k": 3}, "save_keyframes": False}), encoding="utf-8")
    cfg = SystemConfig.load(p)
    assert cfg.trigger.consecutive_frames == 8 and cfg.rag.top_k == 3 and cfg.save_keyframes is False
    p.write_text(json.dumps({"trigger": {"nope": 1}}), encoding="utf-8")
    with pytest.raises(KeyError):
        SystemConfig.load(p)


def test_evaluation_metrics(test_cfg, monkeypatch, capsys):
    rep = evaluate(test_cfg)
    m = rep["metrics"]
    assert m["miss_rate"] == 0 and m["false_triggers"] == 0 and m["risk_accuracy"] == 1.0
    assert all(r["pass"] for r in rep["scenarios"])


def _tmp_config(tmp_path) -> str:
    """通知紀錄寫到暫存資料夾，不要混進 outputs/notifications.jsonl（真實使用的紀錄）。"""
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"notify": {"jsonl_path": str(tmp_path / "n.jsonl")}}), encoding="utf-8")
    return str(p)


def test_cli_offline(capsys, tmp_path):
    rc = main(["offline", "--config", _tmp_config(tmp_path), "--embedder", "hashing", "--no-save-keyframe", "--json-only",
               "--meds", "data/medications/elder_003.json", "--items", "啤酒"])
    assert rc == 0
    out = capsys.readouterr().out
    d = json.loads(out[out.index("{"):])
    assert d["risk_level"] == "high" and d["evidence"]



# ---- 用藥檔案驗證、CLI 輸出（v0.2）----
def test_load_profile_errors(tmp_path):
    from elder_med_monitor.system import ProfileError, load_profile

    med = Path(__file__).resolve().parent.parent / "data" / "medications"
    with pytest.raises(ProfileError, match="找不到"):
        load_profile(tmp_path / "none.json")
    p = tmp_path / "x.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProfileError, match="不是有效的 JSON"):
        load_profile(p)
    p.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ProfileError, match="elder_id"):
        load_profile(p)
    p.write_text(json.dumps({"elder_id": "X", "medications": [{"name": "a"}]}), encoding="utf-8")
    with pytest.raises(ProfileError, match="缺少欄位"):
        load_profile(p)
    p.write_bytes("\ufeff".encode("utf-8") + (med / "elder_002.json").read_bytes())
    assert load_profile(p).elder_id == "E002"  # 記事本存的 BOM 也能讀
    p.write_text(json.dumps({"elder_id": "X", "medications": [{"name": "a", "generic": "b", "drug_class": "c", "note": "多的"}]}),
                 encoding="utf-8")
    assert load_profile(p).medications[0].generic == "b"  # 多餘欄位不會讓程式崩潰


def test_cli_stdout_is_pure_json(capsys, tmp_path):
    rc = main(["offline", "--config", _tmp_config(tmp_path), "--embedder", "hashing", "--no-save-keyframe", "--json-only",
               "--meds", "data/medications/elder_002.json", "--items", "綠花椰菜"])
    assert rc == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["risk_level"] == "medium"  # stdout 只有 JSON
    assert "通知" in cap.err                              # 提醒訊息在 stderr
    assert (tmp_path / "n.jsonl").exists()                # 紀錄寫在暫存資料夾
    rows = [json.loads(x) for x in (tmp_path / "n.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(r["source"] == "offline" for r in rows)   # 自動標上來源


def test_cli_missing_meds_file(capsys):
    rc = main(["offline", "--embedder", "hashing", "--meds", "data/medications/none.json", "--items", "酒"])
    assert rc == 2 and "找不到用藥檔案" in capsys.readouterr().err
