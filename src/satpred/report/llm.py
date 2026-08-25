"""LLM 辅助层：L3 标注 + 报告叙述 + 防幻觉数字校验（A7 资产零改动移植）。

数字纪律：一切数字由代码计算，LLM 只做叙述；生成后正则抽取数字与源 JSON 比对。
"""
from __future__ import annotations

import json
import re

_PROVIDER_URLS = {
    "deepseek": "https://api.deepseek.com/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "glm": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
}


def llm_chat(cfg_llm: dict, messages: list[dict]) -> str | None:
    """LLM 调用（httpx）。无 provider/无 key/网络失败 → None（调用方降级）。"""
    import os

    import httpx

    provider = cfg_llm.get("provider", "")
    if not provider:
        return None
    key_env = {"deepseek": "DEEPSEEK_API_KEY", "glm": "GLM_API_KEY",
               "openai": "OPENAI_API_KEY"}.get(provider, "")
    key = os.environ.get(key_env) or None
    if not key:
        return None
    url = cfg_llm.get("base_url") or _PROVIDER_URLS.get(provider, "")
    if not url:
        return None
    payload = {"model": cfg_llm.get("model", "") or "default",
               "messages": messages, "temperature": 0}
    try:
        resp = httpx.post(url, json=payload,
                          headers={"Authorization": f"Bearer {key}"}, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def l3_classify(text: str, section: str, cfg_llm: dict) -> dict | None:
    """L3 标注：temperature 0 + JSON schema 校验 + 重试 2 次 → None。"""
    schema_keys = ("domain", "qtype") if section == "rw" \
        else ("domain", "skill", "template_id")
    prompt = (f"Classify this SAT {'Reading-Writing' if section == 'rw' else 'Math'} "
              f"question. Output JSON only with keys {list(schema_keys)}."
              f"\nQuestion: {text}")
    for _ in range(2):
        raw = llm_chat(cfg_llm, [{"role": "user", "content": prompt}])
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if all(k in obj and isinstance(obj[k], str) for k in schema_keys):
            return {k: obj[k] for k in schema_keys}
    return None
