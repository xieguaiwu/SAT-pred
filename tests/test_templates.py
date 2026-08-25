"""templates 测试：簇命名与余弦回退路径。"""
from __future__ import annotations

import numpy as np

from satpred.audit import templates as tp
from satpred.audit.templates import build_template_clusters, template_freq_table
from satpred.db import init_db
from satpred.taxonomy import seed_taxonomy


def test_name_cluster_top_ngrams():
    name = tp._name_cluster(["quadratic vertex form", "quadratic vertex",
                             "vertex of parabola"], max_terms=2)
    assert name and len(name.split("-")) == 2


def test_build_fallback_assigns_two_groups(tmp_path, monkeypatch):
    db = tmp_path / "c.db"
    conn = init_db(db)
    seed_taxonomy(conn)
    for i in range(6):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, annotated_by, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (f"q{i}", "math", "2026-03-14", "practice", "ADV",
             "alg:linear-eq-1var", f"x^2 + {i}x + 4 = 0 find roots",
             "pt", "rule", "2026-08-25"))
    for i in range(6):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, annotated_by, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", "math", "2026-03-14", "practice", "GEO",
             "alg:linear-eq-1var", f"circle radius {i} center equation",
             "pt", "rule", "2026-08-25"))
    conn.commit()

    # 让 hdbscan 不可用 → 走余弦贪心回退；embed_texts 被 monkeypatch 掉
    monkeypatch.setattr("builtins.__import__", _no_hdbscan_import)

    def fake_embed(texts, model_name, cache_path=None):
        # 符号化后（数字→NUM、变量统一 x）q 组无 circle、s 组含 circle，给正交向量
        return np.array([[1.0, 0.0] if "circle" in t else [0.0, 1.0]
                         for t in texts])

    monkeypatch.setattr(tp, "embed_texts", fake_embed)
    out = build_template_clusters(conn, {"templates": {
        "min_cluster_size": 5, "new_template_cos_threshold": 0.75,
        "embedding_model": "fake", "min_samples_for_cluster": 1}})
    assert out["n_clusters"] == 2 and out["fallback"] is False
    fdf = template_freq_table(conn)
    assert set(fdf["template_id"]) == set(out["named"].values())
    n_tpl = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE template_id IS NOT NULL").fetchone()["n"]
    assert n_tpl == 12


import builtins

_REAL_IMPORT = builtins.__import__  # 在 monkeypatch 前捕获真实 __import__


def _no_hdbscan_import(name, *args, **kwargs):
    if name == "hdbscan":
        raise ImportError("hdbscan disabled in test")
    return _REAL_IMPORT(name, *args, **kwargs)
