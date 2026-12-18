"""語音提醒（TTS）。

預設使用 Windows 內建的中文語音（System.Speech／SAPI，例如 Microsoft Hanhan，台灣中文）：
離線、免安裝套件、文字不會上傳到任何服務。其他作業系統或沒有語音時改用 NullSpeaker（只記錄、不發聲）。

實作：啟動一個常駐的 PowerShell 程序，之後每句話以 base64 傳入（避免中文編碼問題），
新的提醒會打斷還沒念完的上一句。
"""
from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import sys
import threading
from typing import Optional, Protocol

log = logging.getLogger(__name__)
DEFAULT_RATE = 2  # 語速 -10（最慢）～10（最快）；0 為 Windows 預設速度


class Speaker(Protocol):
    name: str

    def speak(self, text: str) -> None: ...

    def stop(self) -> None: ...

    def set_rate(self, rate: int) -> None: ...

    def close(self) -> None: ...


def speech_text(text: str) -> str:
    """把畫面文字整理成適合念的句子：去掉括號註記（例如「（合成資料）」「（長者目前獨居）」）與多餘符號。"""
    t = re.sub(r"[（(][^）)]*[）)]", "", text)
    t = t.replace("｜", "，").replace("【", "").replace("】", "，")
    t = re.sub(r"\s+", " ", t)
    return t.strip(" ，")


class NullSpeaker:
    """不發聲；記錄要念的句子（測試或關閉語音時使用）。"""

    name = "none"

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self.rate = DEFAULT_RATE

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1

    def set_rate(self, rate: int) -> None:
        self.rate = rate

    def close(self) -> None:
        pass


_PS_TEMPLATE = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet, [System.Speech.Synthesis.VoiceAge]::NotSet, 0, [Globalization.CultureInfo]'zh-TW') } catch {}
$want = '__VOICE__'
if ($want) { try { $s.SelectVoice($want) } catch {} }
$s.Rate = __RATE__
$wav = '__WAV__'
if ($wav) { $s.SetOutputToWaveFile($wav) }
[Console]::Out.WriteLine('READY|' + $s.Voice.Name + '|' + $s.Voice.Culture)
[Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ($line -eq 'X') { $s.SpeakAsyncCancelAll(); continue }
  if ($line.StartsWith('R:')) { $s.Rate = [int]$line.Substring(2); continue }
  if ($line.StartsWith('S:')) {
    $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line.Substring(2)))
    $s.SpeakAsyncCancelAll()
    if ($wav) { $s.Speak($text) } else { [void]$s.SpeakAsync($text) }
  }
}
$s.Dispose()
"""


class SapiSpeaker:
    """Windows 內建語音。rate：-10（最慢）～10（最快），預設 2（比正常稍快，念起來不拖）。"""

    def __init__(self, voice: str = "", rate: int = DEFAULT_RATE, wav_path: Optional[str] = None, timeout: float = 20.0):
        exe = shutil.which("powershell.exe") or shutil.which("powershell")
        if not exe:
            raise RuntimeError("找不到 PowerShell")
        script = (_PS_TEMPLATE.replace("__VOICE__", voice.replace("'", ""))
                  .replace("__RATE__", str(max(-10, min(10, int(rate)))))
                  .replace("__WAV__", str(wav_path or "").replace("'", "")))
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", creationflags=flags,
        )
        ready: list[str] = []
        t = threading.Thread(target=lambda: ready.append(self._proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        line = ready[0].strip() if ready else ""
        if not line.startswith("READY|"):
            err = ""
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() or "")[-300:]
            self._kill()
            raise RuntimeError(f"Windows 語音無法啟動：{err or '逾時'}")
        _, self.voice_name, self.culture = (line.split("|") + ["", ""])[:3]
        self.name = f"sapi:{self.voice_name}"
        self._lock = threading.Lock()
        self.rate = max(-10, min(10, int(rate)))
        if not self.culture.lower().startswith("zh"):
            log.warning("沒有找到中文語音，目前使用 %s（%s）；中文可能念不出來。"
                        "可到 Windows 設定 → 時間與語言 → 語音 新增「中文（台灣）」語音。", self.voice_name, self.culture)

    def _send(self, line: str) -> None:
        with self._lock:
            if self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            except OSError as e:
                log.warning("語音程序已結束：%s", e)

    def speak(self, text: str) -> None:
        text = text.strip()
        if text:
            self._send("S:" + base64.b64encode(text.encode("utf-8")).decode("ascii"))

    def stop(self) -> None:
        self._send("X")

    def set_rate(self, rate: int) -> None:
        """立即改變語速（下一句開始生效）。"""
        self.rate = max(-10, min(10, int(rate)))
        self._send(f"R:{self.rate}")

    def close(self, wait: float = 10.0) -> None:
        """關閉語音程序；wait 秒內讓它把已排入的句子處理完（輸出到檔案時需要）。"""
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=wait)
            except Exception:
                pass
        self._kill()

    def _kill(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()


def make_speaker(enabled: bool = True, voice: str = "", rate: int = DEFAULT_RATE) -> Speaker:
    if not enabled:
        return NullSpeaker()
    if sys.platform.startswith("win"):
        try:
            return SapiSpeaker(voice=voice, rate=rate)
        except Exception as e:
            log.warning("語音無法使用（%s），改為只顯示文字", e)
    else:
        log.warning("目前只支援 Windows 內建語音，改為只顯示文字")
    return NullSpeaker()


def list_voices() -> list[str]:
    """列出 Windows 可用的語音名稱。"""
    if not sys.platform.startswith("win"):
        return []
    cmd = ("Add-Type -AssemblyName System.Speech;"
           "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | "
           "% { $_.VoiceInfo.Name + ' | ' + $_.VoiceInfo.Culture }")
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception:
        return []


__all__ = ["Speaker", "NullSpeaker", "SapiSpeaker", "make_speaker", "speech_text", "list_voices"]
