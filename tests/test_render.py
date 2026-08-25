"""render 测试：面板标题与免责声明。"""
from __future__ import annotations

from satpred.collector.synth import SynthAdapter
from satpred.db import init_db
from satpred.pipeline.annotate import annotate_batch
from satpred.pipeline.clean import clean_raw
from satpred.report.render import render_audit_panel, render_report
from satpred.taxonomy import seed_taxonomy


def _populated(tmp_path):
    db = tmp_path / "r.db"
    conn = init_db(db)
    seed_taxonomy(conn)
    for rq in SynthAdapter(n_per_section=12, seed=3).fetch("2025-01-01", tmp_path):
        row = clean_raw(rq)
        cols = ["qid", "section", "exam_date", "date_precision", "region",
                "source_type", "domain", "skill", "qtype", "template_id",
                "difficulty", "difficulty_source", "adaptive_context",
                "text_en", "options_json", "text_orig", "source",
                "source_url", "recall_quality", "annotated_by", "collected_at"]
        conn.execute(
            f"INSERT OR IGNORE INTO questions({','.join(cols)}) "
            f"VALUES({','.join('?' * len(cols))})", [row[c] for c in cols])
    conn.commit()
    annotate_batch(conn)
    return conn, db


def test_audit_panel_headers(tmp_path):
    conn, _ = _populated(tmp_path)
    md = render_audit_panel(conn, {"audit": {"low_freq_threshold": 0.03,
                                           "z_threshold": 2.0, "alpha": 0.05,
                                           "min_n_per_domain": 10}})
    for h in ("spec 偏差", "难度分布", "覆盖缺口", "假设"):
        assert h in md


def test_report_contains_disclaimer(tmp_path):
    conn, db = _populated(tmp_path)
    cfg_data = {
        "paths": {"raw_dir": str(tmp_path), "db_path": str(db),
                  "features_dir": str(tmp_path), "reports_dir": str(tmp_path)},
        "report": {"disclaimer": "仅供备考范围规划参考，不构成任何形式的考试内容承诺或押题。"},
        "audit": {"low_freq_threshold": 0.03, "z_threshold": 2.0,
                  "alpha": 0.05, "min_n_per_domain": 10},
        "templates": {"min_cluster_size": 5, "embedding_model": "fake",
                      "new_template_cos_threshold": 0.75,
                      "min_samples_for_cluster": 200},
    }
    cfg = type("Cfg", (), {"data": cfg_data, "reports_dir": tmp_path})()
    path = render_report(conn, cfg, "2026-08")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "押题" in text and "不构成任何形式的考试内容承诺" in text
