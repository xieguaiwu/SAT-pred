"""清洗与归一化（DESIGN_DECISIONS D-7）：

数学符号化（section='math'）：数字遮蔽 NUM、单字母变量统一 x、空白移除。
代价（已记录）：独立单词 a/i 会被统一为 x —— 数学题可接受，text_orig 保留原文。
qid 用符号化文本计算：数字不同结构相同 → 不同 qid（正确行为），近似去重交给 variants。
"""
from __future__ import annotations

import hashlib
import json
import re

from ..collector.base import RawQuestion

_TAG_RE = re.compile(r"<[^>]+>")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_VAR_RE = re.compile(r"(?<![A-Za-z])[a-z](?![A-Za-z])")
_FULLWIDTH = {c: chr(ord(c) - 0xFEE0) for c in "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～"}


def normalize_text(text: str, section: str | None = None) -> str:
    t = _TAG_RE.sub(" ", text)
    t = t.translate(str.maketrans(_FULLWIDTH))
    t = re.sub(r"\s+", " ", t).strip()
    if section == "math":
        t = _NUM_RE.sub("NUM", t)
        t = _VAR_RE.sub("x", t)
        t = re.sub(r"\s+", "", t)
    return t


def qid_of(text: str, section: str | None = None) -> str:
    return hashlib.sha1(normalize_text(text, section).encode("utf-8")).hexdigest()[:16]


def clean_raw(rq: RawQuestion) -> dict:
    """RawQuestion → questions 行。键集合 = db.SCHEMA questions 全列。"""
    meta = rq.meta
    difficulty = meta.get("difficulty")
    has_official_labels = bool(meta.get("domain") and meta.get("skill"))
    section = rq.section_hint or "rw"
    return {
        "qid": qid_of(rq.raw_text, section),
        "section": section,
        "exam_date": rq.exam_date_hint or "",
        "date_precision": meta.get("date_precision", "day"),
        "region": meta.get("region", "UNKNOWN"),
        "source_type": meta.get("source_type", "recall"),
        "domain": meta.get("domain"),
        "skill": meta.get("skill"),
        "qtype": meta.get("qtype"),
        "template_id": meta.get("template_id"),
        "difficulty": difficulty,
        "difficulty_source": meta.get("difficulty_source",
                                      "official" if difficulty else "inferred"),
        "adaptive_context": meta.get("adaptive_context", "unknown"),
        "text_en": normalize_text(rq.raw_text, section),
        "options_json": json.dumps(meta["options"]) if meta.get("options") else None,
        "text_orig": rq.raw_text,
        "source": rq.source,
        "source_url": rq.source_url,
        "recall_quality": meta.get("recall_quality"),
        "annotated_by": "official" if has_official_labels else None,
        "collected_at": rq.fetched_at,
    }
