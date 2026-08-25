"""SQLite 存储层：schema 建表 + 读写辅助。DDL 对齐 ARCHITECTURE.md §5。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
  qid TEXT PRIMARY KEY,
  section TEXT NOT NULL,
  exam_date TEXT NOT NULL,
  date_precision TEXT,
  region TEXT,
  source_type TEXT NOT NULL,
  domain TEXT,
  skill TEXT,
  qtype TEXT,
  template_id TEXT,
  difficulty TEXT,
  difficulty_source TEXT,
  adaptive_context TEXT,
  text_en TEXT NOT NULL,
  options_json TEXT,
  text_orig TEXT,
  source TEXT,
  source_url TEXT,
  recall_quality TEXT,
  annotated_by TEXT,
  collected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  exam_date TEXT PRIMARY KEY,
  region TEXT NOT NULL,
  exam_type TEXT,
  n_questions INTEGER DEFAULT 0,
  n_recalls INTEGER DEFAULT 0,
  perceived_difficulty REAL,
  perceived_difficulty_votes INTEGER DEFAULT 0,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS taxonomy (
  term TEXT PRIMARY KEY,
  parent TEXT,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  added_at TEXT,
  added_by TEXT
);

CREATE TABLE IF NOT EXISTS templates (
  template_id TEXT PRIMARY KEY,
  section TEXT NOT NULL,
  domain TEXT NOT NULL,
  name TEXT NOT NULL,
  canonical_pattern TEXT,
  seed_exemplars TEXT,
  status TEXT NOT NULL,
  added_at TEXT,
  added_by TEXT
);

CREATE TABLE IF NOT EXISTS signals (
  signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
  exam_date TEXT NOT NULL,
  signal_type TEXT NOT NULL,
  key TEXT NOT NULL,
  value REAL NOT NULL,
  pulled_at TEXT NOT NULL,
  snapshot_id TEXT NOT NULL,
  UNIQUE (exam_date, signal_type, key, snapshot_id)
);

CREATE TABLE IF NOT EXISTS audits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  audit_type TEXT NOT NULL,
  section TEXT NOT NULL,
  computed_at TEXT NOT NULL,
  params_json TEXT,
  payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model TEXT,
  version TEXT,
  target_session TEXT,
  mode TEXT,
  payload JSON,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model TEXT,
  eval_window TEXT,
  metric TEXT,
  value REAL,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS variants (
  qid TEXT,
  variant_qid TEXT,
  similarity REAL,
  PRIMARY KEY (qid, variant_qid)
);

CREATE TABLE IF NOT EXISTS raw_fetches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT,
  fetched_at TEXT,
  raw_path TEXT,
  n_items INTEGER,
  status TEXT
);

CREATE INDEX IF NOT EXISTS idx_q_exam_date ON questions(exam_date);
CREATE INDEX IF NOT EXISTS idx_q_section_domain ON questions(section, domain);
CREATE INDEX IF NOT EXISTS idx_q_skill ON questions(skill);
CREATE INDEX IF NOT EXISTS idx_q_template ON questions(template_id);
CREATE INDEX IF NOT EXISTS idx_q_source_type ON questions(source_type);
CREATE INDEX IF NOT EXISTS idx_sig_session ON signals(exam_date, signal_type);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def integrity_check(db_path: str | Path) -> list[str]:
    conn = connect(db_path)
    rows = conn.execute("PRAGMA integrity_check").fetchall()
    conn.close()
    return [r[0] for r in rows if r[0] != "ok"]
