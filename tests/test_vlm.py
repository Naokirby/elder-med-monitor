"""模組三：VLM 推理、防幻覺與雲端介接（以假 HTTP 測試，不需 API 金鑰）。"""
import json

import numpy as np
import pytest

from elder_med_monitor.config import VLMConfig
from elder_med_monitor.vlm import (
    SYSTEM_PROMPT, GeminiVLM, OpenAIVLM, RuleBasedReasoner, build_user_prompt, extract_json, validate,
)


@pytest.fixture
def pomelo_ev(chroma_retriever, profiles):
    return chroma_retriever.retrieve(["柚子"], profiles["elder_001"])


def test_output_has_three_required_fields(pomelo_ev, profiles):
    r = RuleBasedReasoner().assess(None, profiles["elder_001"], ["柚子"], "柚子", pomelo_ev)
    d = r.to_dict()
    assert {"risk_level", "reason", "evidence"} <= d.keys()
    assert d["risk_level"] == "high"
    assert d["evidence"] and all(x.startswith("E") for x in d["evidence"])
    assert "柚子" in d["reason"]


def test_uncertain_without_evidence(profiles):
    r = RuleBasedReasoner().assess(None, profiles["elder_001"], ["蘋果"], "蘋果", [])
    assert r.risk_level == "uncertain" and r.evidence == []


def test_similar_only_is_uncertain(chroma_retriever, profiles):
    # E001 只吃 simvastatin+amlodipine；「橘子」只會透過相似項目對到柚子
    ev = chroma_retriever.retrieve(["橘子"], profiles["elder_001"])
    r = RuleBasedReasoner().assess(None, profiles["elder_001"], ["橘子"], "橘子", ev)
    assert r.risk_level == "uncertain"
    assert "確認" in r.reason


def test_orange_is_low_not_high(chroma_retriever, profiles):
    ev = chroma_retriever.retrieve(["柳橙"], profiles["elder_001"])
    r = RuleBasedReasoner().assess(None, profiles["elder_001"], ["柳橙"], "柳橙", ev)
    assert r.risk_level == "low"


# ---- 防幻覺檢查 ----
def test_guard_removes_hallucinated_ids(pomelo_ev):
    r = validate({"risk_level": "high", "reason": "x", "evidence": ["E1", "E99"]}, pomelo_ev, "m")
    assert r.evidence == ["E1"] and r.risk_level == "high"


def test_guard_forces_uncertain_without_valid_evidence(pomelo_ev):
    r = validate({"risk_level": "high", "reason": "我覺得危險", "evidence": []}, pomelo_ev, "m")
    assert r.risk_level == "uncertain" and r.evidence == []
    r2 = validate({"risk_level": "medium", "reason": "x", "evidence": ["E42"]}, pomelo_ev, "m")
    assert r2.risk_level == "uncertain"


def test_guard_caps_level_by_evidence(chroma_retriever, profiles):
    ev = chroma_retriever.retrieve(["柳橙"], profiles["elder_001"])
    low_id = next(e.eid for e in ev if e.kb_id == "KB005")
    r = validate({"risk_level": "high", "reason": "x", "evidence": [low_id]}, ev, "m")
    assert r.risk_level == "low"


def test_guard_bad_format():
    assert validate(None, [], "m").risk_level == "uncertain"
    assert validate({"risk_level": "極高", "reason": "x", "evidence": []}, [], "m").risk_level == "uncertain"


def test_extract_json_variants():
    assert extract_json('```json\n{"risk_level":"low"}\n```') == {"risk_level": "low"}
    assert extract_json('結果如下：{"risk_level":"high","evidence":["E1"]} 謝謝') == {"risk_level": "high", "evidence": ["E1"]}
    assert extract_json("not json") is None


def test_prompt_contains_role_meds_and_evidence(pomelo_ev, profiles):
    assert "醫療審查者" in SYSTEM_PROMPT and "uncertain" in SYSTEM_PROMPT
    p = build_user_prompt(profiles["elder_001"], ["柚子", "藥盒"], "柚子", pomelo_ev)
    assert "simvastatin" in p and "[E1]" in p and "柚子" in p


# ---- 雲端 VLM（假 HTTP）----
class FakeHttp:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_gemini_request_and_parse(pomelo_ev, profiles):
    out = json.dumps({"risk_level": "high", "reason": "影像中為柚子", "evidence": ["E1"], "refined_item": "柚子"}, ensure_ascii=False)
    http = FakeHttp({"candidates": [{"content": {"parts": [{"text": out}]}}]})
    vlm = GeminiVLM(VLMConfig(), api_key="test", http_post=http)
    img = np.zeros((100, 120, 3), np.uint8)
    r = vlm.assess(img, profiles["elder_001"], ["柳橙"], "柳橙", pomelo_ev)
    assert r.risk_level == "high" and r.evidence == ["E1"] and r.refined_item == "柚子"
    url, headers, body = http.calls[0]
    assert "generateContent" in url and headers["x-goog-api-key"] == "test"
    parts = body["contents"][0]["parts"]
    assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"  # 只送 1 張關鍵影格


def test_openai_request_and_guard(pomelo_ev, profiles):
    http = FakeHttp({"choices": [{"message": {"content": '{"risk_level":"high","reason":"x","evidence":["E9"]}'}}]})
    vlm = OpenAIVLM(VLMConfig(), api_key="k", http_post=http)
    r = vlm.assess(np.zeros((50, 50, 3), np.uint8), profiles["elder_001"], ["柚子"], "柚子", pomelo_ev)
    assert r.risk_level == "uncertain"  # 引用不存在的 E9 → 被防幻覺檢查擋下
    body = http.calls[0][2]
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_cloud_failure_falls_back_to_rules(pomelo_ev, profiles):
    vlm = GeminiVLM(VLMConfig(), api_key="k", http_post=FakeHttp(TimeoutError("timeout")))
    r = vlm.assess(None, profiles["elder_001"], ["柚子"], "柚子", pomelo_ev)
    assert r.risk_level == "high" and "fallback" in r.model


def test_cloud_requires_key(pomelo_ev, profiles, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GeminiVLM(VLMConfig(), api_key="").assess(None, profiles["elder_001"], [], "", pomelo_ev)


def test_no_evidence_reason_says_what_was_seen(chroma_retriever, profiles):
    """偵測到食物但與目前用藥無關時，理由要講清楚「有偵測到」，避免誤以為偵測失敗。"""
    from elder_med_monitor.vlm.backends import no_evidence_reason

    p = profiles["elder_demo"]
    ev = chroma_retriever.retrieve(["綠花椰菜"], p)
    a = RuleBasedReasoner().assess(None, p, ["綠花椰菜"], "綠花椰菜", ev)
    assert a.risk_level == "uncertain" and a.evidence == []
    assert "有偵測到綠花椰菜" in a.reason
    assert no_evidence_reason([], "") == "畫面中沒有偵測到可判斷的食物。"
    assert no_evidence_reason(["藥盒"], "藥盒") == "畫面中沒有偵測到可判斷的食物。"  # 藥物不算食物
