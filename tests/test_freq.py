"""freq.py 测试：技能/域频率表。"""
from __future__ import annotations

import sqlite3

from satpred.audit.freq import domain_freq_table, skill_freq_table


def _conn_with_data():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    rows = [
        ("m1", "math", "ALG", "alg:linear-eq-1var"),
        ("m2", "math", "ALG", "alg:linear-eq-1var"),
        ("m3", "math", "ALG", "alg:linear-functions"),
        ("m4", "math", "GEO", "geo:circles"),
        ("m5", "math", "GEO", "geo:circles"),
        ("m6", "math", "GEO", "geo:circles"),
    ]
    for qid, sec, dom, skill in rows:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, sec, "2026-03-14", "practice", dom, skill,
             f"text of {qid}", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_skill_freq_within_domain():
    df = skill_freq_table(_conn_with_data(), "math")
    assert list(df.columns) == ["domain", "skill", "n", "freq"]
    alg = df[df["domain"] == "ALG"]
    assert abs(alg["freq"].sum() - 1.0) < 1e-9
    row = alg[alg["skill"] == "alg:linear-eq-1var"].iloc[0]
    assert row["n"] == 2 and abs(row["freq"] - 2 / 3) < 1e-9


def test_domain_freq_overall():
    df = domain_freq_table(_conn_with_data(), "math")
    assert abs(df["freq"].sum() - 1.0) < 1e-9
    geo = df[df["domain"] == "GEO"].iloc[0]
    assert geo["n"] == 3 and abs(geo["freq"] - 0.5) < 1e-9
