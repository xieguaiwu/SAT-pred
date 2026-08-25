"""session_counts 测试：场次×技能聚合。"""
from __future__ import annotations

import sqlite3

from satpred.features.session_counts import (session_difficulty_series,
                                             session_skill_counts, to_matrix)


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE sessions (
        exam_date TEXT PRIMARY KEY, region TEXT, exam_type TEXT,
        n_questions INTEGER DEFAULT 0, n_recalls INTEGER DEFAULT 0,
        perceived_difficulty REAL, perceived_difficulty_votes INTEGER DEFAULT 0,
        updated_at TEXT)""")
    for qid, d, sk in [("r1", "2026-03-14", "alg:linear-eq-1var"),
                       ("r2", "2026-03-14", "alg:linear-eq-1var"),
                       ("r3", "2026-04-11", "geo:circles")]:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, "math", d, "recall", "ALG", sk, "t", "reddit", "2026-08-25"))
    conn.execute(
        "INSERT INTO sessions(exam_date, region, perceived_difficulty, "
        "perceived_difficulty_votes) VALUES('2026-03-14','US',0.7,42)")
    conn.commit()
    return conn


def test_session_skill_counts():
    df = session_skill_counts(_conn(), "math")
    assert list(df.columns) == ["exam_date", "skill", "n"]
    row = df[(df["exam_date"] == "2026-03-14") &
             (df["skill"] == "alg:linear-eq-1var")].iloc[0]
    assert row["n"] == 2


def test_to_matrix_fills_zeros():
    df = session_skill_counts(_conn(), "math")
    m = to_matrix(df, ["alg:linear-eq-1var", "geo:circles"])
    assert m.loc["2026-03-14", "geo:circles"] == 0
    assert m.loc["2026-04-11", "alg:linear-eq-1var"] == 0
    assert m.loc["2026-04-11", "geo:circles"] == 1


def test_session_difficulty_series():
    d = session_difficulty_series(_conn())
    assert list(d.columns) == ["exam_date", "perceived_difficulty", "votes"]
    assert d.iloc[0]["votes"] == 42
