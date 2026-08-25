"""config.py 测试：根目录发现、路径解析、API key 环境变量读取。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from satpred.config import Config, load_config, llm_api_key


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_discover_root(tmp_path, monkeypatch):
    # 在子目录运行也能向上找到含 config.yaml 的根目录
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    cfg = load_config(str(_root()))
    assert cfg.root == _root().resolve()


def test_paths_absolute():
    cfg = load_config(str(_root()))
    assert cfg.db_path == _root() / "data" / "satpred.db"
    assert cfg.raw_dir == _root() / "data" / "raw"
    assert cfg.features_dir == _root() / "data" / "features"
    assert cfg.reports_dir == _root() / "reports"


def test_llm_key_from_env(monkeypatch):
    cfg = Config(root=Path("."), data={"llm": {"provider": "deepseek"}},
                 sources=[], models=[])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-123")
    assert llm_api_key(cfg) == "sk-test-123"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert llm_api_key(cfg) is None
