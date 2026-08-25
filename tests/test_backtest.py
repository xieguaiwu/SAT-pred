"""backtest 测试：指标与 walk-forward 主循环。"""
from __future__ import annotations

import sqlite3

from satpred.eval.backtest import metrics_for, rising_metrics, run_backtest
from satpred.eval.baselines import eval_sessions
from satpred.taxonomy import seed_taxonomy


class FakeModel:
    name = "fake"

    def __init__(self):
        self.fit_calls = 0
        self.last_fit_n = 0

    def fit(self, questions, signals=None):
        self.fit_calls += 1
        self.last_fit_n = len(questions)

    def predict(self, session):
        return type("P", (), {
            "dist": {"alg:linear-eq-1var": 1.0},
            "rising": [],
            "meta": {"model": "fake"},
        })()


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
    for i in range(3):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"r{i}", "math", "2026-03-14", "recall", "ALG",
             "alg:linear-eq-1var", "t", "reddit", "2026-08-25"))
    conn.commit()
    return conn


def test_metrics_for_basics():
    m = metrics_for({"a": 1.0, "b": 0.0}, {"a": 0.6, "b": 0.4})
    assert m["top1"] == 1.0
    assert 0.0 < m["kl"] < 1.0
    assert 0.0 <= m["brier"] <= 1.0
    empty = metrics_for({"a": 1.0, "b": 0.0}, {})
    assert empty["top1"] == 0.0


def test_run_backtest_walk_forward_no_leak():
    conn = _conn()
    sessions = eval_sessions(conn, "2026-01-01", "2026-12-31")
    model = FakeModel()
    out = run_backtest(conn, model, sessions, "math")
    assert out["aggregate"]["top1"] == 1.0  # fake 预测恒中
    # 防泄漏：fit 数据必须不含评估场次自身（exam_date < session）
    assert model.last_fit_n == 0
    assert model.fit_calls == 1


def test_rising_metrics_set_overlap():
    class R:
        def __init__(self, key):
            self.key = key
    m = rising_metrics([R("a"), R("b"), R("c"), R("d"), R("e")],
                       [R("c"), R("d"), R("e"), R("f"), R("g")])
    assert m["p_at5"] == 3 / 5 and m["r_at5"] == 3 / 5
