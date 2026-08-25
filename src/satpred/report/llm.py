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


def _flatten_numbers(data) -> set[str]:
    """递归提取输入数据中的全部数字（字符串化）。"""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        else:
            out.add(str(x))

    walk(data)
    return out


def verify_numbers(text: str, data: dict) -> list[str]:
    """报告文本中每个数字必须在输入 data 中出现（浮点 ±0.02 容差）。

    返回违规数字列表；空列表 = 通过。
    """
    allowed = _flatten_numbers(data)
    allowed_floats = []
    for s in allowed:
        try:
            allowed_floats.append(float(s))
        except (TypeError, ValueError):
            pass
    hits: list[str] = []
    for m in re.finditer(r"\d+(?:\.\d+)?", text):
        num_str = m.group(0)
        try:
            val = float(num_str)
        except ValueError:
            continue
        if num_str in allowed:
            continue
        # 百分比/小数三种尺度：val、val×100、val÷100 任一匹配即通过
        ok = any(abs(val - a) <= 0.02 or abs(val - a * 100) <= 2.0
                 or abs(val - a / 100) <= 0.02 for a in allowed_floats)
        if not ok:
            hits.append(num_str)
    return hits


def narrate_with_guard(cfg_llm: dict, data: dict, max_retries: int = 3) -> str | None:
    """LLM 叙述 + 数字校验；失败重生成 ≤max_retries 次 → None（回退纯模板）。"""
    if not cfg_llm.get("provider"):
        return None
    payload = json.dumps(data, ensure_ascii=False, default=str)
    prompt = ("以下是结构化数据 JSON。请写一段 3-5 句的中文叙述解读，"
              "只使用 JSON 中出现的数字，禁止编造数字。\nJSON:\n" + payload)
    for _ in range(max_retries):
        txt = llm_chat(cfg_llm, [{"role": "user", "content": prompt}])
        if not txt:
            return None
        if not verify_numbers(txt, data):
            return txt
    return None
