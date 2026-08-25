"""baselines 测试：场次枚举与 B1/B5/B3。"""
from __future__ import annotations

import sqlite3

from satpred.eval.baselines import (actual_skill_dist, b5_skill_dist,
                                    eval_sessions, persistence_skill_dist,
                                    uniform_skill_dist)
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
    conn.execute("""CREATE TABLE sessions (
        exam_date TEXT PRIMARY KEY, region TEXT, exam_type TEXT,
        n_questions INTEGER DEFAULT 0, n_recalls INTEGER DEFAULT 0,
        perceived_difficulty REAL, perceived_difficulty_votes INTEGER DEFAULT 0,
        updated_at TEXT)""")
    seed_taxonomy(conn)
    data = [
        ("r1", "math", "2026-03-14", "recall", "ALG", "alg:linear-eq-1var"),
        ("r2", "math", "2026-03-14", "recall", "ALG", "alg:linear-eq-1var"),
        ("r3", "math", "2026-03-14", "recall", "GEO", "geo:circles"),
        ("r4", "math", "2026-04-11", "recall", "ALG", "alg:linear-eq-1var"),
        ("r5", "math", "2026-04-11", "recall", "GEO", "geo:circles"),
        ("r6", "math", "2026-04-11", "recall", "GEO", "geo:circles"),
    ]
    for qid, sec, d, st, dom, sk in data:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, sec, d, st, dom, sk, "text", "reddit", "2026-08-25"))
    conn.commit()
    return conn


def test_eval_sessions_sorted_unique():
    conn = _conn()
    assert eval_sessions(conn, "2026-01-01", "2026-12-31") == \
        ["2026-03-14", "2026-04-11"]


def test_b5_skill_split_matches_spec():
    conn = _conn()
    d = b5_skill_dist(conn, "math")
    assert abs(sum(d.values()) - 1.0) < 1e-9
    # ALG 5 技能 → 每技能 0.35/5 = 0.07
    assert abs(d["alg:linear-eq-1var"] - 0.35 / 5) < 1e-9


def test_persistence_uses_prev_actual():
    conn = _conn()
    d = persistence_skill_dist(conn, "math", "2026-03-14")
    assert abs(d["alg:linear-eq-1var"] - 2 / 3) < 1e-9
    assert abs(d["geo:circles"] - 1 / 3) < 1e-9
    empty = actual_skill_dist(conn, "2026-09-12", "math")
    assert empty == {}
    u = uniform_skill_dist(conn, "math")
    assert abs(sum(u.values()) - 1.0) < 1e-9
