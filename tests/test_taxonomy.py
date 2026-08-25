"""taxonomy.py 测试：种子词表幂等与活动词表查询。"""
from __future__ import annotations

import sqlite3

from satpred.taxonomy import (MATH_SKILLS, MATH_TEMPLATES, RW_QTYPES,
                              RW_SKILLS, active_skills, seed_taxonomy)


def _tmp_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE taxonomy (term TEXT PRIMARY KEY, parent TEXT, "
        "kind TEXT NOT NULL, status TEXT NOT NULL, added_at TEXT, added_by TEXT)")
    return conn


def test_seed_idempotent():
    conn = _tmp_conn()
    n1 = seed_taxonomy(conn)
    n2 = seed_taxonomy(conn)  # 二次播种新增 0
    assert n1 > 0
    assert n2 == 0
    total = conn.execute("SELECT COUNT(*) n FROM taxonomy").fetchone()[0]
    assert total == n1


def test_seed_counts_match_source():
    expected = (sum(len(v) for v in RW_SKILLS.values())
                + sum(len(v) for v in MATH_SKILLS.values())
                + sum(len(v) for v in MATH_TEMPLATES.values())
                + len(RW_QTYPES)
                + 8)  # 另插入 8 个域代码行（rw 4 + math 4）
    conn = _tmp_conn()
    assert seed_taxonomy(conn) == expected
    assert len(RW_QTYPES) == 10


def test_active_skills_grouped_by_domain():
    conn = _tmp_conn()
    seed_taxonomy(conn)
    skills = active_skills(conn, "math")
    assert set(skills) == set(MATH_SKILLS)
    assert skills["ALG"] == MATH_SKILLS["ALG"]
