"""annotate_batch 编排测试：官方行跳过、L1 兜底、L2 补位。"""
from __future__ import annotations

import sqlite3

from satpred.db import init_db
from satpred.pipeline.annotate import annotate_batch
from satpred.taxonomy import seed_taxonomy


def _seed(conn, rows):
    seed_taxonomy(conn)
    for r in rows:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, qtype, template_id, difficulty, difficulty_source, "
            "adaptive_context, text_en, text_orig, source, annotated_by, "
            "collected_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["qid"], r["section"], r["exam_date"], r["source_type"],
             r.get("domain"), r.get("skill"), r.get("qtype"), r.get("template_id"),
             r.get("difficulty"), r.get("difficulty_source"),
             r.get("adaptive_context", "unknown"), r["text_en"], r["text_en"],
             r["source"], r.get("annotated_by"), r["collected_at"]))
    conn.commit()


def test_official_rows_skipped(tmp_path):
    db = tmp_path / "a.db"
    conn = init_db(db)
    _seed(conn, [{
        "qid": "q1", "section": "math", "exam_date": "2026-03-14",
        "source_type": "official", "domain": "ALG",
        "skill": "alg:linear-eq-1var", "difficulty": "easy",
        "difficulty_source": "official", "text_en": "If 2x + 1 = 7, what is x?",
        "source": "qb", "annotated_by": "official", "collected_at": "2026-08-25",
    }])
    stats = annotate_batch(conn)
    assert stats["skipped_official"] == 1
    row = conn.execute("SELECT annotated_by FROM questions WHERE qid='q1'").fetchone()
    assert row["annotated_by"] == "official"


def test_l1_fills_unannotated_rows(tmp_path):
    db = tmp_path / "b.db"
    conn = init_db(db)
    _seed(conn, [{
        "qid": "q2", "section": "math", "exam_date": "2026-03-14",
        "source_type": "practice", "text_en": "Solve the system of equations: 2x + y = 10 and x - y = 2.",
        "source": "pt", "annotated_by": None, "collected_at": "2026-08-25",
    }])
    stats = annotate_batch(conn, section="math")
    assert stats["l1"] >= 1
    row = conn.execute("SELECT domain, skill FROM questions WHERE qid='q2'").fetchone()
    assert row["domain"] == "ALG" and row["skill"] == "alg:systems-linear"
