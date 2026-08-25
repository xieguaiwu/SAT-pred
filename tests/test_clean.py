"""clean.py 测试：数学符号化、qid 稳定、行构造。"""
from __future__ import annotations

from pathlib import Path

from satpred.collector.base import RawQuestion
from satpred.pipeline.clean import clean_raw, normalize_text, qid_of


def test_math_number_masking():
    t1 = normalize_text("If 3x + 5 = 20, what is the value of x?", "math")
    t2 = normalize_text("If 7x + 9 = 31, what is the value of x?", "math")
    assert "3" not in t1 and "5" not in t1 and "20" not in t1
    assert t1 == t2  # 数字不同、结构相同 → 符号化后一致


def test_qid_stable_and_section_sensitive():
    text = "Solve the system: 2x + y = 10 and x - y = 2. What is x?"
    assert qid_of(text, "math") == qid_of(text, "math")
    assert len(qid_of(text, "math")) == 16
    assert qid_of(text, "math") != qid_of(text, "rw")  # 归一化规则不同


def test_clean_raw_meta_mapping():
    rq = RawQuestion(
        source="qb", source_url="https://example.com/1",
        fetched_at="2026-08-25T10:00:00",
        raw_text="If 2x + 1 = 7, what is x?", raw_html_path=None,
        exam_date_hint="2026-03-14", section_hint="math",
        meta={"source_type": "official", "domain": "ALG",
              "skill": "alg:linear-eq-1var", "difficulty": "easy",
              "difficulty_source": "official", "region": "US",
              "adaptive_context": "module1"},
    )
    row = clean_raw(rq)
    assert row["qid"] == qid_of(rq.raw_text, "math")
    assert row["source_type"] == "official"
    assert row["annotated_by"] == "official"  # 官方标签完整 → 跳过标注
    assert row["domain"] == "ALG" and row["difficulty"] == "easy"
    assert row["text_en"] != row["text_orig"] or "2" not in row["text_en"]
