"""長者用藥檔案的新增與編輯（介面上的表單用這裡的函式讀寫，不直接碰 JSON）。

系統是用用藥的「學名」（generic）和知識庫比對，所以表單讓使用者從知識庫裡有的藥選，
藥物類別自動帶入；清單外的藥也可以加，但系統不會針對它提醒。
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .config import DATA_DIR
from .schemas import ElderProfile

MED_DIR = DATA_DIR / "medications"
KB_PATH = DATA_DIR / "knowledge_base" / "interactions.json"
OTHER_CLASS = "other"

# 藥物類別的中文說明（顯示用）
CLASS_ZH = {
    "statin": "降血脂藥（他汀類）",
    "calcium_channel_blocker": "降血壓藥（鈣離子阻斷劑）",
    "ace_inhibitor": "降血壓藥（ACE 抑制劑）",
    "potassium_sparing_diuretic": "利尿劑（保鉀型）",
    "anticoagulant_vka": "抗凝血藥（維生素 K 拮抗劑）",
    "cardiac_glycoside": "強心藥（毛地黃類）",
    "biguanide": "降血糖藥（雙胍類）",
    "thyroid_hormone": "甲狀腺素",
    "benzodiazepine": "安眠／鎮靜藥（苯二氮平類）",
    "maoi": "MAO 抑制劑",
    "bisphosphonate": "骨質疏鬆藥（雙磷酸鹽類）",
    "fluoroquinolone": "抗生素（氟喹諾酮類）",
    "tetracycline": "抗生素（四環素類）",
    "immunosuppressant": "免疫抑制劑",
    OTHER_CLASS: "其他（知識庫沒有，系統不會提醒）",
}


@dataclass(frozen=True)
class DrugOption:
    generic: str          # 學名（小寫），和知識庫比對用
    drug_class: str
    display_name: str     # 預設的顯示名稱（有中文名就用中文名）

    @property
    def class_zh(self) -> str:
        return CLASS_ZH.get(self.drug_class, self.drug_class)

    @property
    def label(self) -> str:
        """下拉選單上顯示的文字。"""
        return f"{self.generic} ── {self.class_zh}"


def drug_catalog(kb_path: Path = KB_PATH, med_dir: Path = MED_DIR) -> list[DrugOption]:
    """知識庫裡有的藥（依類別、學名排序）。顯示名稱沿用現有用藥檔案中的寫法，沒有就用英文學名。"""
    kb = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    entries = kb["entries"] if isinstance(kb, dict) else kb
    pairs = {(d.lower(), e["drug_class"]) for e in entries for d in e.get("drugs", [])}
    names: dict[str, str] = {}
    for p in sorted(Path(med_dir).glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        for m in data.get("medications", []):
            if m.get("generic") and m.get("name"):
                names.setdefault(str(m["generic"]).lower(), m["name"])
    order = list(CLASS_ZH)
    return sorted(
        (DrugOption(g, c, names.get(g, g.capitalize())) for g, c in pairs),
        key=lambda o: (order.index(o.drug_class) if o.drug_class in order else len(order), o.generic),
    )


def split_list(text: str) -> list[str]:
    """「高血壓、糖尿病, 失眠」→ [高血壓, 糖尿病, 失眠]"""
    return [x.strip() for x in re.split(r"[、,，;；\n]", text or "") if x.strip()]


def parse_caregivers(text: str) -> list[dict[str, Any]]:
    """「王小明（兒子）、李美華(女兒)」→ [{name, relation, channel}]"""
    out = []
    for item in split_list(text):
        m = re.match(r"^(.*?)\s*[（(]\s*(.*?)\s*[）)]\s*$", item)
        name, relation = (m.group(1), m.group(2)) if m else (item, "")
        out.append({"name": name.strip(), "relation": relation, "channel": "console"})
    return out


def format_caregivers(caregivers: list[dict[str, Any]]) -> str:
    return "、".join(f"{c.get('name', '')}（{c.get('relation', '')}）" if c.get("relation") else str(c.get("name", ""))
                    for c in caregivers)


def profile_to_dict(p: ElderProfile) -> dict[str, Any]:
    d = asdict(p)
    d["medications"] = [{k: v for k, v in m.items() if v != "" or k in ("name", "generic", "drug_class")}
                        for m in d["medications"]]
    return {k: d[k] for k in ("elder_id", "name", "age", "living_alone", "conditions", "medications", "caregivers")}


def validate(data: dict[str, Any]) -> ElderProfile:
    """表單內容 → ElderProfile；有問題時丟出 ValueError（訊息直接顯示給使用者）。"""
    if not str(data.get("elder_id", "")).strip():
        raise ValueError("請填寫編號")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(data["elder_id"]).strip()):
        raise ValueError("編號只能用英文字母、數字、- 或 _（例如 E004）")
    if not str(data.get("name", "")).strip():
        raise ValueError("請填寫姓名")
    try:
        age = int(data.get("age", 0))
    except (TypeError, ValueError):
        raise ValueError("年齡要填數字") from None
    if not 0 < age < 130:
        raise ValueError("年齡要在 1–129 之間")
    if not data.get("medications"):
        raise ValueError("至少要有一項用藥，系統才能判斷交互作用")
    return ElderProfile.from_dict({**data, "elder_id": str(data["elder_id"]).strip(), "age": age})


def file_for(elder_id: str, med_dir: Path = MED_DIR) -> Path:
    return Path(med_dir) / f"elder_{elder_id.strip().lower()}.json"


def find_by_id(elder_id: str, med_dir: Path = MED_DIR) -> Optional[Path]:
    for p in Path(med_dir).glob("*.json"):
        try:
            if str(json.loads(p.read_text(encoding="utf-8-sig")).get("elder_id", "")).lower() == elder_id.strip().lower():
                return p
        except (OSError, json.JSONDecodeError):
            continue
    return None


def save_profile(data: dict[str, Any], path: Optional[Path] = None, med_dir: Path = MED_DIR) -> tuple[Path, ElderProfile]:
    """儲存。path=None 表示新增：編號不能和現有的重複。回傳 (檔案路徑, 長者資料)。"""
    profile = validate(data)
    if path is None:
        if find_by_id(profile.elder_id, med_dir) is not None:
            raise ValueError(f"編號 {profile.elder_id} 已經有人使用，請換一個")
        path = file_for(profile.elder_id, med_dir)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile_to_dict(profile), ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)  # 先寫暫存檔再換名，寫到一半當掉也不會弄壞原檔
    return path, profile


def next_elder_id(med_dir: Path = MED_DIR) -> str:
    """建議的新編號：E001、E002…中下一個沒用過的。"""
    used = set()
    for p in Path(med_dir).glob("*.json"):
        try:
            used.add(str(json.loads(p.read_text(encoding="utf-8-sig")).get("elder_id", "")).upper())
        except (OSError, json.JSONDecodeError):
            continue
    n = 1
    while f"E{n:03d}" in used:
        n += 1
    return f"E{n:03d}"
