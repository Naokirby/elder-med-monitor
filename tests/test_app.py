"""圖形介面：用合成情境跑一次完整流程（不需要鏡頭、不發出聲音）。"""
import time

import pytest

from elder_med_monitor.app import ALERT_LEVELS, FrameSource, MonitorApp, alert_speech
from elder_med_monitor.tts import NullSpeaker


def _tk():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        return root
    except Exception as e:  # 沒有顯示器（例如 CI）
        pytest.skip(f"無法開啟視窗：{e}")


def _run_until(root, cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        root.update()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_sim_source_provides_detections():
    src = FrameSource("sim:pomelo_statin")
    assert not src.needs_detector
    ok, frame, dets, persons = src.read()
    assert ok and frame.shape == (480, 640, 3) and dets[0].label == "柚子"
    with pytest.raises(RuntimeError):
        FrameSource("sim:沒有這個情境")


def test_app_alert_speech_repeat_ack_and_switch(test_cfg):
    test_cfg.notify.channels = ()
    root = _tk()
    spk = NullSpeaker()
    app = MonitorApp(root, test_cfg, "data/medications/elder_001.json", source="sim:pomelo_statin", speaker=spk,
                     repeat_after_s=1.0)
    app.tts_var.set(True)
    try:
        # 1. 王阿嬤拿柚子 → 高風險：卡片、紀錄、語音
        assert _run_until(root, lambda: app.current is not None and app.current.level == "high")
        assert app.awaiting_ack and app.btn_ack.winfo_manager() == "pack"
        assert len(spk.spoken) == 1 and spk.spoken[0].startswith("王阿嬤，請先暫停") and "通知家人" in spk.spoken[0]
        assert "合成資料" not in spk.spoken[0]
        assert app.tree.get_children() and app.history[0].thumb is not None
        # 2. 沒按「我知道了」→ 再提醒一次（最多 1 次）
        assert _run_until(root, lambda: len(spk.spoken) == 2, timeout=5)
        assert "再提醒" in app.alert_meta.cget("text")
        # 3. 按「我知道了」→ 停止語音、不再重複
        app.acknowledge()
        assert spk.stops >= 1 and not app.awaiting_ack
        root.update()
        assert app.btn_ack.winfo_manager() == ""
        n = len(spk.spoken)
        # 4. 切換為李阿公（沒有降血脂藥）→ 同一顆柚子為無法確定，不念
        app.select_elder(app.profiles[1][0])
        assert app.profile.elder_id == "E002"
        assert _run_until(root, lambda: app.current is not None and app.current.profile.elder_id == "E002")
        assert app.current.level == "uncertain" and len(spk.spoken) == n
        # 5. 調整門檻立即生效
        app.th_var.set(0.2)
        app._on_settings()
        assert test_cfg.trigger.distance_threshold == 0.2
    finally:
        app.close()


def test_alert_speech_only_for_elder_reminders(test_cfg, profiles, console_notifier):
    from elder_med_monitor.system import MonitoringSystem

    notifier, _ = console_notifier
    sysm = MonitoringSystem(profiles["elder_001"], test_cfg, notifier=notifier)
    high = sysm.analyze_offline(["柚子"])
    low = sysm.analyze_offline(["柳橙"])
    assert high.assessment.risk_level in ALERT_LEVELS and alert_speech(high)
    assert low.assessment.risk_level == "low" and alert_speech(low) is None  # 低風險不念
