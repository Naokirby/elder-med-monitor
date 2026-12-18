"""提醒長者與通知家人。待確認：實際管道（語音、LINE、App、簡訊）。

第一版提供：終端機（console）、本地 JSONL 紀錄、通用 webhook（可接 LINE Messaging API、
Discord、Slack 或自建 App 後端）。新增管道只要實作 Channel.send()。
"""
from __future__ import annotations

import json
import logging
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from ..config import NotifyConfig
from ..schemas import ElderProfile, RiskAssessment, TriggerEvent

log = logging.getLogger(__name__)

LEVEL_ZH = {"high": "高風險", "medium": "中度風險", "low": "低風險", "uncertain": "無法確定"}


@dataclass
class Notification:
    audience: str          # "elder" | "family" | "log"
    elder_id: str
    risk_level: str
    title: str
    message: str
    evidence: list[str]
    created_at: float = field(default_factory=time.time)
    source: str = ""       # 從哪裡來：camera｜video｜image｜sim｜offline（分析紀錄時只看真實使用用得到）
    item: str = ""         # 觸發的物品


def source_kind(source: str) -> str:
    """--source 的值 → 紀錄用的來源類別。"""
    s = str(source)
    if s == "sim" or s.startswith("sim:"):
        return "sim"
    if s.isdigit():
        return "camera"
    if Path(s).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        return "image"
    return "video"


class Channel(Protocol):
    def send(self, n: Notification) -> None: ...


class ConsoleChannel:
    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def send(self, n: Notification) -> None:
        self.sent.append(n)
        # 寫到 stderr：stdout 保留給 JSON 結果，方便其他程式串接
        print(f"[通知→{ {'elder': '長者', 'family': '家人', 'log': '紀錄'}[n.audience] }] {n.title}｜{n.message}",
              file=sys.stderr)


class JsonlChannel:
    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def send(self, n: Notification) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(n), ensure_ascii=False) + "\n")


class WebhookChannel:
    def __init__(self, url: str) -> None:
        self.url = url

    def send(self, n: Notification) -> None:
        if n.audience != "family":
            return
        data = json.dumps({"text": f"{n.title}\n{n.message}", **asdict(n)}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=10).close()
        except Exception as e:
            log.error("webhook 發送失敗：%s", e)


class Notifier:
    def __init__(self, cfg: NotifyConfig | None = None, channels: list[Channel] | None = None):
        self.cfg = cfg or NotifyConfig()
        if channels is None:
            channels = []
            for c in self.cfg.channels:
                if c == "console":
                    channels.append(ConsoleChannel())
                elif c == "jsonl":
                    channels.append(JsonlChannel(self.cfg.jsonl_path))
                elif c == "webhook" and self.cfg.webhook_url:
                    channels.append(WebhookChannel(self.cfg.webhook_url))
        self.channels = channels

    def build(self, profile: ElderProfile, event: TriggerEvent | None, a: RiskAssessment) -> list[Notification]:
        item = a.refined_item or (event.interacted_label if event else "")
        tag = {"source": self.cfg.source, "item": event.interacted_label if event else item}
        out: list[Notification] = []
        if a.risk_level in self.cfg.remind_elder_levels:
            out.append(Notification(
                "elder", profile.elder_id, a.risk_level,
                f"用藥提醒（{LEVEL_ZH[a.risk_level]}）",
                f"{profile.name}，請先暫停。{a.reason}",
                a.evidence,
                **tag,
            ))
        if a.risk_level in self.cfg.notify_family_levels:
            alone = "（長者目前獨居）" if profile.living_alone else ""
            out.append(Notification(
                "family", profile.elder_id, a.risk_level,
                f"【{LEVEL_ZH[a.risk_level]}】{profile.name} 接觸到 {item}{alone}",
                a.reason,
                a.evidence,
                **tag,
            ))
        if not out:
            out.append(Notification("log", profile.elder_id, a.risk_level, f"{LEVEL_ZH[a.risk_level]}：{item}", a.reason,
                                    a.evidence, **tag))
        return out

    def dispatch(self, profile: ElderProfile, event: TriggerEvent | None, a: RiskAssessment) -> list[Notification]:
        notes = self.build(profile, event, a)
        for n in notes:
            for ch in self.channels:
                ch.send(n)
        return notes
