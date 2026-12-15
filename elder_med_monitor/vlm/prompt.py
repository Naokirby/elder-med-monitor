"""以「醫療審查者」角色設計的提示詞。"""
from __future__ import annotations

from ..schemas import ElderProfile, Evidence

SYSTEM_PROMPT = """你是一位謹慎的「醫療審查者」（臨床藥師角色），負責審查居家長者的藥物－食物交互作用風險。
規則：
1. 只能根據下方「證據」判斷，不得使用證據以外的知識下結論；引用時只能使用給定的證據編號（E1、E2…）。
2. 先看影像，確認偵測到的物品實際是什麼（例如分辨柚子與柳橙），再決定哪些證據適用。
3. 證據必須同時對應「長者正在服用的藥」與「影像中的物品」才算有效。
4. 沒有任何有效證據時，risk_level 必須是 "uncertain"，evidence 為空陣列。
5. risk_level 不可高於所引用證據中最高的風險等級。
6. 設計原則是誤報越少越好：不確定時寧可回答 uncertain。
7. reason 用繁體中文、一到兩句、讓長者與家屬看得懂。
只輸出一個 JSON 物件，不要有其他文字：
{"risk_level": "high | medium | low | uncertain", "reason": "...", "evidence": ["E1"], "refined_item": "影像中實際的物品名稱"}"""


def build_user_prompt(profile: ElderProfile, detected_items: list[str], interacted: str, evidence: list[Evidence]) -> str:
    meds = "\n".join(f"- {m.name}（{m.generic}，{m.drug_class}）{m.dose} {m.schedule}" for m in profile.medications) or "- （無）"
    ev = "\n".join(e.to_prompt_line() for e in evidence) or "（沒有檢索到任何證據）"
    return (
        f"長者：{profile.name}，{profile.age} 歲\n"
        f"目前用藥：\n{meds}\n\n"
        f"邊緣偵測結果：手正在接觸「{interacted}」；畫面中的物品：{'、'.join(detected_items) or '（無）'}\n"
        f"（偵測器可能把柚子誤認為柳橙等相似物品，請以影像為準）\n\n"
        f"證據：\n{ev}\n\n"
        "請輸出 JSON。"
    )
