"""VLM 輸出的解析與防幻覺檢查。所有 VLM 後端的輸出都必須經過這裡。"""
from __future__ import annotations

import json
import re
from typing import Any

from ..schemas import RISK_LEVELS, SEVERITY_RANK, Evidence, RiskAssessment

NO_EVIDENCE_REASON = "知識庫中沒有與長者用藥及此物品相關的有效證據，無法判斷，請留意或詢問藥師。"


def extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def validate(raw: dict[str, Any] | None, evidence: list[Evidence], model: str, raw_text: str | None = None) -> RiskAssessment:
    """
    1. 格式錯誤 → uncertain
    2. 移除不存在的證據編號（幻覺引用）
    3. 非 uncertain 卻沒有引用任何有效證據 → 強制 uncertain
    4. 風險等級不可高於引用證據的最高等級
    """
    if raw is None:
        return RiskAssessment("uncertain", "模型輸出格式錯誤，無法判斷。", [], model=model, raw_output=raw_text)

    level = str(raw.get("risk_level", "")).strip().lower()
    if level not in RISK_LEVELS:
        level = "uncertain"
    reason = str(raw.get("reason", "")).strip()
    cited_ids = raw.get("evidence", []) or []
    if isinstance(cited_ids, str):
        cited_ids = [cited_ids]
    by_id = {e.eid: e for e in evidence}
    cited = [by_id[c] for c in dict.fromkeys(str(x).strip() for x in cited_ids) if c in by_id]
    valid = [e for e in cited if e.is_valid]
    refined = raw.get("refined_item") or None

    if level != "uncertain":
        if not valid:
            return RiskAssessment("uncertain", NO_EVIDENCE_REASON, [], model=model, refined_item=refined, raw_output=raw_text)
        cap = max(valid, key=lambda e: SEVERITY_RANK[e.severity]).severity
        if SEVERITY_RANK[level] > SEVERITY_RANK[cap]:
            level = cap
        cited = valid
    return RiskAssessment(
        level,
        reason or (NO_EVIDENCE_REASON if level == "uncertain" else ""),
        [e.eid for e in cited],
        model=model,
        refined_item=refined,
        raw_output=raw_text,
    )
