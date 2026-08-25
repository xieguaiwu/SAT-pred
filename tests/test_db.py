"""db.py 测试：建表与完整性检查。"""
from __future__ import annotations

from satpred.db import init_db, integrity_check

EXPECTED_TABLES = {"questions", "sessions", "taxonomy", "templates",
                   "signals", "audits", "predictions", "metrics",
                   "variants", "raw_fetches"}


def test_init_creates_all_tables(tmp_path):
    db = tmp_path / "test.db"
    conn = init_db(db)
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {r["name"] for r in rows}
    assert EXPECTED_TABLES <= names
    conn.close()


def test_integrity_ok(tmp_path):
    db = tmp_path / "test.db"
    init_db(db)
    assert integrity_check(db) == []


def test_questions_columns_match_schema(tmp_path):
    db = tmp_path / "test.db"
    conn = init_db(db)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(questions)")}
    assert cols == {"qid", "section", "exam_date", "date_precision", "region",
                    "source_type", "domain", "skill", "qtype", "template_id",
                    "difficulty", "difficulty_source", "adaptive_context",
                    "text_en", "options_json", "text_orig", "source",
                    "source_url", "recall_quality", "annotated_by", "collected_at"}
    conn.close()
