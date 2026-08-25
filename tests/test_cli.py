"""cli.py 测试：命令注册与 --help。"""
from __future__ import annotations

from click.testing import CliRunner

from satpred.cli import main


def test_help_lists_all_commands():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for cmd in ("collect", "annotate", "audit", "templates", "radar",
                "backtest", "report", "quality", "sessions"):
        assert cmd in result.output
