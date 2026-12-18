"""語音提醒（TTS）。"""
import sys
import wave

import pytest

from elder_med_monitor.tts import NullSpeaker, make_speaker, speech_text


def test_speech_text_cleanup():
    t = speech_text("王阿嬤（合成資料），請先暫停。【高風險】降血脂藥（他汀類）｜偵測到柚子 ")
    assert "合成資料" not in t and "（" not in t and "【" not in t and "｜" not in t
    assert t.startswith("王阿嬤，請先暫停") and t.endswith("偵測到柚子")


def test_null_speaker_and_disabled():
    s = make_speaker(enabled=False)
    assert isinstance(s, NullSpeaker)
    s.speak("你好")
    s.stop()
    assert s.spoken == ["你好"] and s.stops == 1


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="只在 Windows 測內建語音")
def test_windows_chinese_voice_to_wav(tmp_path):
    """用 Windows 內建語音念一句中文，輸出到 WAV（測試時不發出聲音）。"""
    from elder_med_monitor.tts import SapiSpeaker

    wav = tmp_path / "t.wav"
    try:
        s = SapiSpeaker(wav_path=str(wav))
    except RuntimeError as e:
        pytest.skip(f"這台電腦沒有可用的語音：{e}")
    s.speak("王阿嬤，請先暫停。偵測到柚子。")
    s.close()
    with wave.open(str(wav)) as w:
        seconds = w.getnframes() / w.getframerate()
    assert seconds > 1.0
    if not s.culture.lower().startswith("zh"):
        pytest.skip(f"沒有中文語音（目前 {s.voice_name}）")


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="只在 Windows 測內建語音")
def test_set_rate_makes_speech_faster(tmp_path):
    """介面上拖動語速：同一句話，語速調快後念的時間變短。"""
    from elder_med_monitor.tts import SapiSpeaker

    text = "王阿嬤，請先暫停。偵測到柚子，與降血脂藥有交互作用。"
    seconds = {}
    for rate in (-2, 6):
        wav = tmp_path / f"r{rate}.wav"
        try:
            s = SapiSpeaker(wav_path=str(wav), rate=0)
        except RuntimeError as e:
            pytest.skip(f"這台電腦沒有可用的語音：{e}")
        s.set_rate(rate)  # 啟動後再改，模擬介面上的語速滑桿
        s.speak(text)
        s.close()
        with wave.open(str(wav)) as w:
            seconds[rate] = w.getnframes() / w.getframerate()
    assert seconds[6] < seconds[-2] * 0.8