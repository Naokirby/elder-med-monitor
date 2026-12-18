"""系統設定。規格書中標示「待確認」的數值都集中在這裡，可由 config/*.json 覆寫。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
# 設定檔中屬於「檔案路徑」的欄位（相對路徑會以專案資料夾為準）
PATH_FIELDS = frozenset({"yolo_model", "world_model", "pose_model", "cache_dir", "chroma_path", "knowledge_base",
                         "aliases", "jsonl_path", "keyframe_dir"})


@dataclass
class TriggerConfig:
    # 待確認：N 與距離門檻。距離以「畫面對角線長度」正規化，與解析度無關。
    consecutive_frames: int = 5          # N：連續 N 幀低於門檻才觸發
    distance_threshold: float = 0.12     # 手腕到物品框的正規化距離門檻（640x480 約 96 像素）
    min_wrist_conf: float = 0.3
    min_det_conf: float = 0.35
    cooldown_frames: int = 90            # 同一物品觸發後的冷卻期，避免重複提醒
    target_categories: tuple[str, ...] = ("food", "medicine")


@dataclass
class DetectorConfig:
    # "yolo11n"：COCO 類別；"yolo-world"：開放詞彙（可偵測藥盒、柚子等）
    backend: str = "yolo-world"
    yolo_model: str = str(PROJECT_ROOT / "models" / "yolo11n.pt")
    world_model: str = str(PROJECT_ROOT / "models" / "yolov8s-worldv2.pt")
    pose_model: str = str(PROJECT_ROOT / "models" / "yolo11n-pose.pt")
    imgsz: int = 640
    device: str = "cpu"
    cache_dir: str = str(PROJECT_ROOT / "cache")   # YOLO-World 設定好類別後的模型存這裡，下次免跑 CLIP
    # 交叉確認：要發出提醒前，用 YOLO11n 再看一次關鍵影格；同一位置看到明顯不同的食物就不提醒（見 edge/verify.py）
    cross_check: bool = True
    cross_check_conf: float = 0.25       # YOLO11n 的偵測信心至少這麼高才採信
    cross_check_overlap: float = 0.5     # 兩個框重疊（交集 ÷ 較小框）至少這麼多才算同一個物品


@dataclass
class RAGConfig:
    top_k: int = 5                       # 待確認：k 值
    embedder: str = "auto"               # "auto" | "bge-m3" | "hashing"
    store: str = "chroma"                # "chroma" | "memory"
    # 知識庫向量存在本機，第二次啟動起不必重算（內容或模型改變會自動重建）；空字串＝只放記憶體
    chroma_path: str = str(PROJECT_ROOT / "cache" / "chroma")
    knowledge_base: str = str(DATA_DIR / "knowledge_base" / "interactions.json")
    aliases: str = str(DATA_DIR / "knowledge_base" / "food_aliases.json")


@dataclass
class VLMConfig:
    # "rule"：離線規則推理（無需模型，用於測試與無網路時）
    # "gemini" | "openai"：雲端；"qwen-local"：Qwen3-VL-4B 本地端
    backend: str = "rule"
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    qwen_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    timeout_s: float = 30.0
    temperature: float = 0.0


@dataclass
class NotifyConfig:
    # 待確認：通知管道。預設為終端機＋本地 JSONL 紀錄，可加 webhook。
    channels: tuple[str, ...] = ("console", "jsonl")
    jsonl_path: str = str(PROJECT_ROOT / "outputs" / "notifications.jsonl")
    webhook_url: str = ""
    notify_family_levels: tuple[str, ...] = ("high", "medium")
    remind_elder_levels: tuple[str, ...] = ("high", "medium")
    source: str = ""                     # 由各指令自動設定（camera／video／image／sim／offline），寫進每筆紀錄


@dataclass
class SystemConfig:
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    save_keyframes: bool = True          # 只存觸發時那 1 張影格；設 False 則完全不落地
    keyframe_dir: str = str(PROJECT_ROOT / "outputs" / "keyframes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SystemConfig":
        cfg = cls()
        if path:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for section in fields(cls):
                if section.name not in data:
                    continue
                value = data[section.name]
                current = getattr(cfg, section.name)
                if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
                    for k, v in value.items():
                        if not hasattr(current, k):
                            raise KeyError(f"未知設定 {section.name}.{k}")
                        if isinstance(getattr(current, k), tuple):
                            v = tuple(v)
                        if k in PATH_FIELDS and isinstance(v, str) and v and not Path(v).is_absolute():
                            v = str(PROJECT_ROOT / v)  # 設定檔中的相對路徑以專案資料夾為準，不受目前所在資料夾影響
                        setattr(current, k, v)
                else:
                    setattr(cfg, section.name, value)
        return cfg
