"""difficulty/coverage 测试。"""
from __future__ import annotations

import sqlite3

from satpred.audit.coverage import coverage_gaps
from satpred.audit.difficulty import difficulty_stats
from satpred.taxonomy import seed_taxonomy


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE taxonomy (
        term TEXT PRIMARY KEY, parent TEXT, kind TEXT, status TEXT,
        added_at TEXT, added_by TEXT)""")
    seed_taxonomy(conn)
    data = [
        ("m1", "math", "ALG", "alg:linear-eq-1var", "easy", "official", "practice"),
        ("m2", "math", "ALG", "alg:linear-eq-1var", "medium", "official", "practice"),
        ("m3", "math", "ALG", "alg:linear-functions", "hard", "inferred", "recall"),
        ("m4", "math", "GEO", "geo:circles", "medium", "official", "practice"),
        ("m5", "math", "GEO", "geo:circles", None, "inferred", "recall"),
    ]
    for qid, sec, dom, skill, diff, dsrc, stype in data:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, difficulty, difficulty_source, text_en, source, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (qid, sec, "2026-03-14", stype, dom, skill, diff, dsrc,
             f"text {qid}", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_difficulty_stats_counts():
    s = difficulty_stats(_conn(), "math")
    assert s["by_difficulty"] == {"easy": 1, "medium": 2, "hard": 1, "unknown": 1}
    assert s["official_n"] == 3 and s["inferred_n"] == 2
    assert s["by_domain_difficulty"]["ALG"]["hard"] == 1


def test_coverage_gaps_finds_uncovered_and_low():
    out = coverage_gaps(_conn(), "math",
                        {"audit": {"low_freq_threshold": 0.3}})
    assert "alg:systems-linear" in out["uncovered_skills"]  # 词表有、题库无
    assert "alg:linear-eq-1var" not in out["uncovered_skills"]
    # m3 是 recall 源 → practice 源缺 alg:linear-functions
    assert "alg:linear-functions" in out["practice_missing"]
    assert "geo:circles" not in out["practice_missing"]
