"""cli.py 测试：命令注册与 --help。"""
from __future__ import annotations

from click.testing import CliRunner

from satpred.cli import main
from satpred.db import init_db


def _fake_cfg(db_path):
    from pathlib import Path
    from satpred.config import Config
    root = Path(__file__).resolve().parents[1]
    return Config(root=root,
                  data={"paths": {"raw_dir": "data/raw", "db_path": str(db_path),
                                   "features_dir": "data/features",
                                   "reports_dir": "reports"}},
                  sources=[], models=[])


def test_help_lists_all_commands():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for cmd in ("collect", "annotate", "audit", "templates", "radar",
                "backtest", "report", "quality", "sessions"):
        assert cmd in result.output


def test_collect_synth_end_to_end(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "test.db"
    monkeypatch.chdir(root)
    cfg = _fake_cfg(db)
    monkeypatch.setattr("satpred.cli._cfg", lambda: cfg)
    result = CliRunner().invoke(main, ["collect", "--synth"])
    assert result.exit_code == 0
    conn = init_db(db)
    n = conn.execute("SELECT COUNT(*) n FROM questions").fetchone()[0]
    assert n >= 40


def test_quality_smoke(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "q.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    result = CliRunner().invoke(main, ["quality"])
    assert result.exit_code == 0
    assert "n_questions" in result.output


def test_audit_smoke(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "audit.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    CliRunner().invoke(main, ["collect", "--synth"])
    result = CliRunner().invoke(main, ["audit", "--section", "math", "--format", "json"])
    assert result.exit_code == 0
    import json
    payload = json.loads(result.output)
    # 输出为按 section 分组的嵌套结构：{"math": {"spec_deviation": ..., ...}}
    assert "spec_deviation" in payload["math"] and "coverage" in payload["math"]


def test_radar_empty_db_descriptive(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "radar.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    result = CliRunner().invoke(main, ["radar", "--no-llm"])
    assert result.exit_code == 0
    assert "descriptive" in result.output or "无" in result.output


def test_report_writes_file(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "rep.db"
    monkeypatch.chdir(root)
    cfg = _fake_cfg(db)
    monkeypatch.setattr("satpred.cli._cfg", lambda: cfg)
    CliRunner().invoke(main, ["collect", "--synth"])
    result = CliRunner().invoke(main, ["report", "--period", "quarterly",
                                       "--month", "2026-08"])
    assert result.exit_code == 0
    out = cfg.reports_dir / "report-2026-08.md"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "审计面板" in text and "免责声明" in text
