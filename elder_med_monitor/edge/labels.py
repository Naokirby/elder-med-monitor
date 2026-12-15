"""偵測器原始類別 → 系統使用的中文品項名與分類。

待確認：要偵測的藥物與食物類別清單。以下為第一版預設，可直接增修。
"""
from __future__ import annotations

# 開放詞彙偵測（YOLO-World）使用的英文提示詞 → (中文品項, 分類)
OPEN_VOCAB_CLASSES: dict[str, tuple[str, str]] = {
    "pomelo": ("柚子", "food"),
    "grapefruit": ("葡萄柚", "food"),
    "orange": ("柳橙", "food"),
    "banana": ("香蕉", "food"),
    "apple": ("蘋果", "food"),
    "spinach": ("菠菜", "food"),
    "broccoli": ("綠花椰菜", "food"),
    "milk carton": ("牛奶", "food"),
    "cheese": ("起司", "food"),
    "coffee cup": ("咖啡", "food"),
    "beer bottle": ("酒", "food"),
    "wine bottle": ("酒", "food"),
    "pill bottle": ("藥罐", "medicine"),
    "medicine box": ("藥盒", "medicine"),
    "blister pack": ("藥片鋁箔包", "medicine"),
    "pill": ("藥丸", "medicine"),
    "medicine bag": ("藥袋", "medicine"),
}

# YOLO11n（COCO 80 類）中可用的類別
COCO_CLASSES: dict[str, tuple[str, str]] = {
    "orange": ("柳橙", "food"),       # COCO 無法分辨柚子／柳橙，交給 VLM 細分
    "banana": ("香蕉", "food"),
    "apple": ("蘋果", "food"),
    "broccoli": ("綠花椰菜", "food"),
    "cup": ("杯裝飲品", "food"),
    "wine glass": ("酒", "food"),
    "bottle": ("瓶裝飲品", "food"),
    "sandwich": ("三明治", "food"),
    "cake": ("蛋糕", "food"),
}


# 屬於「藥物」的中文品項（判斷理由時用來區分食物與藥物）
MEDICINE_LABELS = frozenset(zh for zh, cat in list(OPEN_VOCAB_CLASSES.values()) + list(COCO_CLASSES.values()) if cat == "medicine")


def map_label(raw: str, backend: str) -> tuple[str, str] | None:
    table = OPEN_VOCAB_CLASSES if backend == "yolo-world" else COCO_CLASSES
    return table.get(raw.lower())
