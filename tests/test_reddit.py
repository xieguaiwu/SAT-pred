"""reddit.py 测试：OAuth 失败降级与信号落库（无真实网络）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from satpred.collector.base import RawQuestion, SourceError
from satpred.db import init_db
from satpred.signals import reddit as rd


def test_fetch_raises_source_error_without_credentials(monkeypatch, tmp_path):
    a = rd.RedditAdapter(client_id=None, client_secret=None)
    with pytest.raises(SourceError):
        a.fetch("2026-01-01", tmp_path)


def test_fetch_mocked_ok(monkeypatch, tmp_path):
    def fake_get_json(url, headers, params=None):
        if "access_token" in url:
            return {"access_token": "tok123"}
        return {"data": {"children": [
            {"data": {"selftext": "that circle radius question was brutal",
                      "created_utc": 1760000000, "id": "c1"}},
            {"data": {"selftext": "the quadratic vertex one got me",
                      "created_utc": 1760000100, "id": "c2"}},
        ]}}

    monkeypatch.setattr(rd, "_get_json", fake_get_json)
    a = rd.RedditAdapter(client_id="id", client_secret="secret")
    items = a.fetch("2026-01-01", tmp_path)
    assert len(items) == 2
    assert all(r.source == "reddit" and r.meta["source_type"] == "recall"
               for r in items)
    assert all("brutal" not in r.raw_text or r.meta["recall_quality"] == "LOW"
               for r in items)


def test_commit_signals_writes_rows(tmp_path):
    db = tmp_path / "s.db"
    conn = init_db(db)
    items = [
        RawQuestion(source="reddit", source_url="u1",
                    fetched_at="2026-08-25T10:00:00",
                    raw_text="circle radius question", raw_html_path=None,
                    exam_date_hint="2026-03-14", section_hint="math",
                    meta={"source_type": "recall", "recall_quality": "LOW",
                          "perceived_difficulty": 0.8, "votes": 3}),
        RawQuestion(source="reddit", source_url="u2",
                    fetched_at="2026-08-25T10:00:00",
                    raw_text="circle radius again", raw_html_path=None,
                    exam_date_hint="2026-03-14", section_hint="math",
                    meta={"source_type": "recall", "recall_quality": "LOW"}),
    ]
    n = rd.commit_signals(conn, items, "2026-08-25T10:05:00", snapshot_id="snap1")
    assert n >= 1
    row = conn.execute(
        "SELECT key, value FROM signals WHERE snapshot_id='snap1' "
        "AND signal_type='perceived_difficulty'").fetchone()
    assert row and row["value"] == 0.8
    sess = conn.execute(
        "SELECT perceived_difficulty, perceived_difficulty_votes FROM sessions "
        "WHERE exam_date='2026-03-14'").fetchone()
    assert sess["perceived_difficulty_votes"] == 3
