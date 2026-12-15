"""模組三：VLM 推理後端。

- RuleBasedReasoner：離線、確定性的推理器（只看證據，不看影像）；用於測試、無網路，
  以及雲端/本地 VLM 失敗時的備援。
- GeminiVLM / OpenAIVLM：雲端（以 REST 呼叫，需 GEMINI_API_KEY / OPENAI_API_KEY）。
- QwenLocalVLM：本地端 Qwen3-VL-4B（需 transformers 與模型權重）。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import urllib.request
from typing import Any, Callable, Optional, Protocol

import numpy as np

from ..config import VLMConfig
from ..schemas import SEVERITY_RANK, ElderProfile, Evidence, RiskAssessment
from ..edge.labels import MEDICINE_LABELS
from .guard import extract_json, validate
from .prompt import SYSTEM_PROMPT, build_user_prompt

log = logging.getLogger(__name__)

HttpPost = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class VLM(Protocol):
    name: str

    def assess(
        self, keyframe: Optional[np.ndarray], profile: ElderProfile, detected_items: list[str],
        interacted: str, evidence: list[Evidence],
    ) -> RiskAssessment: ...


def encode_jpeg_b64(img: np.ndarray, max_side: int = 768) -> str:
    """BGR (OpenCV) 影像 → JPEG base64，順便縮小以降低傳輸量。"""
    from PIL import Image

    rgb = img[:, :, ::-1] if img.ndim == 3 else img
    pil = Image.fromarray(np.ascontiguousarray(rgb))
    pil.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _default_http_post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def no_evidence_reason(detected_items: list[str], interacted: str) -> str:
    """沒有有效證據時，說清楚是「沒看到食物」還是「看到了、但和目前用藥無關」，避免誤以為偵測失敗。"""
    foods = [x for x in dict.fromkeys(detected_items or ([interacted] if interacted else [])) if x and x not in MEDICINE_LABELS]
    if not foods:
        return "畫面中沒有偵測到可判斷的食物。"
    return (f"有偵測到{'、'.join(foods)}，但知識庫中沒有它與目前用藥的交互作用資料，"
            "系統無法判斷，不發出提醒；如有疑慮請詢問藥師。")


class RuleBasedReasoner:
    name = "rule-based"

    def assess(self, keyframe, profile, detected_items, interacted, evidence) -> RiskAssessment:
        direct = [e for e in evidence if e.is_valid and e.food_match == "direct"]
        similar = [e for e in evidence if e.is_valid and e.food_match == "similar"]
        if direct:
            direct.sort(key=lambda e: (-SEVERITY_RANK[e.severity], e.eid))
            top = direct[0]
            effect = top.text.split("影響：")[1].split("；")[0] if "影響：" in top.text else ""
            advice = top.text.split("建議：")[1] if "建議：" in top.text else ""
            if top.severity == "low":
                reason = f"偵測到{top.query_item}，與長者的用藥「{top.matched_medication}」交互作用風險低：{effect}。建議：{advice}"
            else:
                reason = f"偵測到{top.query_item}，與長者的用藥「{top.matched_medication}」有交互作用：{effect}。建議：{advice}"
            raw = {"risk_level": top.severity, "reason": reason, "evidence": [e.eid for e in direct]}
        elif similar:
            s = similar[0]
            raw = {
                "risk_level": "uncertain",
                "reason": f"偵測到{s.query_item}，外觀可能是「{s.food}」，而{s.food}與「{s.matched_medication}」有交互作用；請確認實際物品。",
                "evidence": [e.eid for e in similar],
            }
        else:
            raw = {"risk_level": "uncertain", "reason": no_evidence_reason(detected_items, interacted), "evidence": []}
        return validate(raw, evidence, model=self.name, raw_text=json.dumps(raw, ensure_ascii=False))


class _CloudVLM:
    name = "cloud"
    env_key = ""

    def __init__(self, cfg: VLMConfig | None = None, api_key: str | None = None, http_post: HttpPost | None = None,
                 fallback: VLM | None = None):
        self.cfg = cfg or VLMConfig()
        self.api_key = api_key or os.environ.get(self.env_key, "")
        self.http_post = http_post or _default_http_post
        self.fallback = fallback or RuleBasedReasoner()

    def _call(self, keyframe, user_prompt) -> str:  # pragma: no cover - 由子類別實作
        raise NotImplementedError

    def assess(self, keyframe, profile, detected_items, interacted, evidence) -> RiskAssessment:
        if not self.api_key:
            raise RuntimeError(f"{self.name} 需要環境變數 {self.env_key}")
        prompt = build_user_prompt(profile, detected_items, interacted, evidence)
        try:
            text = self._call(keyframe, prompt)
        except Exception as e:
            log.error("%s 呼叫失敗：%s，改用規則推理備援", self.name, e)
            r = self.fallback.assess(keyframe, profile, detected_items, interacted, evidence)
            r.model = f"{r.model}(fallback:{self.name})"
            return r
        return validate(extract_json(text), evidence, model=self.name, raw_text=text)


class GeminiVLM(_CloudVLM):
    env_key = "GEMINI_API_KEY"

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"gemini:{self.cfg.gemini_model}"

    def _call(self, keyframe, user_prompt) -> str:
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        if keyframe is not None:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": encode_jpeg_b64(keyframe)}})
        body = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": self.cfg.temperature, "responseMimeType": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.cfg.gemini_model}:generateContent"
        r = self.http_post(url, {"Content-Type": "application/json", "x-goog-api-key": self.api_key}, body, self.cfg.timeout_s)
        return r["candidates"][0]["content"]["parts"][0]["text"]


class OpenAIVLM(_CloudVLM):
    env_key = "OPENAI_API_KEY"

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"openai:{self.cfg.openai_model}"

    def _call(self, keyframe, user_prompt) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if keyframe is not None:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_jpeg_b64(keyframe)}"}})
        body = {
            "model": self.cfg.openai_model,
            "temperature": self.cfg.temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        }
        r = self.http_post(
            "https://api.openai.com/v1/chat/completions",
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            body, self.cfg.timeout_s,
        )
        return r["choices"][0]["message"]["content"]


class QwenLocalVLM:
    """Qwen3-VL-4B 本地推理（資料不出家門）。需安裝 transformers>=4.57 並下載權重；建議使用 GPU。"""

    def __init__(self, cfg: VLMConfig | None = None, fallback: VLM | None = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.cfg = cfg or VLMConfig()
        self.name = f"local:{self.cfg.qwen_model}"
        self.processor = AutoProcessor.from_pretrained(self.cfg.qwen_model)
        self.model = AutoModelForImageTextToText.from_pretrained(self.cfg.qwen_model, torch_dtype="auto", device_map="auto")
        self.fallback = fallback or RuleBasedReasoner()

    def assess(self, keyframe, profile, detected_items, interacted, evidence) -> RiskAssessment:
        from PIL import Image

        user: list[dict[str, Any]] = []
        if keyframe is not None:
            user.append({"type": "image", "image": Image.fromarray(np.ascontiguousarray(keyframe[:, :, ::-1]))})
        user.append({"type": "text", "text": build_user_prompt(profile, detected_items, interacted, evidence)})
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": user}]
        try:
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
            out = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
            text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        except Exception as e:
            log.error("Qwen 推理失敗：%s，改用規則推理備援", e)
            r = self.fallback.assess(keyframe, profile, detected_items, interacted, evidence)
            r.model = f"{r.model}(fallback:{self.name})"
            return r
        return validate(extract_json(text), evidence, model=self.name, raw_text=text)


def make_vlm(cfg: VLMConfig | None = None) -> VLM:
    cfg = cfg or VLMConfig()
    if cfg.backend == "rule":
        return RuleBasedReasoner()
    if cfg.backend == "gemini":
        return GeminiVLM(cfg)
    if cfg.backend == "openai":
        return OpenAIVLM(cfg)
    if cfg.backend == "qwen-local":
        return QwenLocalVLM(cfg)
    raise ValueError(f"未知的 VLM backend: {cfg.backend}")
