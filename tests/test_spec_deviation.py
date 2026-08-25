"""spec_deviation 测试：域级 z 检验与技能级均匀期望。"""
from __future__ import annotations

import sqlite3

from satpred.audit.spec_deviation import spec_deviation
from satpred.taxonomy import seed_taxonomy


def _conn_all_geo(n_geo: int = 90, n_alg: int = 10):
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
    i = 0
    for _ in range(n_geo):
        i += 1
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"g{i}", "math", "2026-03-14", "practice", "GEO", "geo:circles",
             "circle radius", "pt", "2026-08-25"))
    for _ in range(n_alg):
        i += 1
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"a{i}", "math", "2026-03-14", "practice", "ALG",
             "alg:linear-eq-1var", "linear", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_domain_flag_detected():
    out = spec_deviation(_conn_all_geo(), "math",
                         {"audit": {"z_threshold": 2.0, "alpha": 0.05,
                                    "min_n_per_domain": 10}})
    geo = next(r for r in out["domain_rows"] if r["domain"] == "GEO")
    assert geo["flag"] is True
    assert abs(geo["freq"] - 0.9) < 1e-9 and abs(geo["spec"] - 0.15) < 1e-9
    assert geo["z"] > out["z_threshold"]


def test_skill_expected_equal_split():
    out = spec_deviation(_conn_all_geo(), "math",
                         {"audit": {"z_threshold": 2.0, "alpha": 0.05,
                                    "min_n_per_domain": 10}})
    geo_rows = [r for r in out["skill_rows"] if r["domain"] == "GEO"]
    # GEO 4 个技能 → expected = 0.15 / 4
    for r in geo_rows:
        assert abs(r["expected"] - 0.15 / 4) < 1e-9
    assert out["assumption"]  # 假设必须随结果声明
