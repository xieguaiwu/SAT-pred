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
    def fake_post_form(url, headers, data, auth=None):
        assert "access_token" in url
        assert auth == ("id", "secret")  # OAuth 必须带 Basic auth
        return {"access_token": "tok123"}

    def fake_get_json(url, headers, params=None):
        assert "oauth.reddit.com" in url
        assert headers["Authorization"] == "bearer tok123"
        return {"data": {"children": [
            {"data": {"selftext": "that circle radius question was brutal",
                      "created_utc": 1760000000, "id": "c1"}},
            {"data": {"selftext": "the quadratic vertex one got me",
                      "created_utc": 1760000100, "id": "c2"}},
        ], "after": None}}

    monkeypatch.setattr(rd, "_post_form", fake_post_form)
    monkeypatch.setattr(rd, "_get_json", fake_get_json)
    a = rd.RedditAdapter(client_id="id", client_secret="secret")
    items = a.fetch("2026-01-01", tmp_path)
    assert len(items) == 2
    assert all(r.source == "reddit" and r.meta["source_type"] == "recall"
               for r in items)
    assert all(r.meta["recall_quality"] == "LOW" for r in items)


def test_fetch_paginates_until_since(monkeypatch, tmp_path):
    """分页：第一页有 after，第二页最旧帖早于 since → 停止，共 2 页。"""
    from datetime import datetime

    calls = {"n": 0}

    def fake_post_form(url, headers, data, auth=None):
        return {"access_token": "tok123"}

    def fake_get_json(url, headers, params=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"data": {"children": [
                {"data": {"selftext": "that circle radius question was brutal",
                          "created_utc": 1780000000, "id": "a1"}},
                {"data": {"selftext": "circle radius again brutal",
                          "created_utc": 1780000100, "id": "a2"}},
            ], "after": "t2_after"}}
        return {"data": {"children": [
            {"data": {"selftext": "circle radius old post",
                      "created_utc": 1700000000, "id": "b1"}},
        ], "after": None}}

    monkeypatch.setattr(rd, "_post_form", fake_post_form)
    monkeypatch.setattr(rd, "_get_json", fake_get_json)
    a = rd.RedditAdapter(client_id="id", client_secret="secret", max_pages=5)
    items = a.fetch("2026-01-01", tmp_path)
    assert calls["n"] == 2  # 恰好两页（第二页最旧帖早于 since 停止）
    assert len(items) == 3  # 旧帖仍返回但 exam_date_hint=None（commit_signals 会过滤）
    b1 = [r for r in items if r.source_url == "reddit://b1"][0]
    assert b1.exam_date_hint is None
    dated = [r for r in items if r.exam_date_hint is not None]
    assert len(dated) == 2 and all(r.exam_date_hint >= "2026-01-01" for r in dated)


def test_fetch_caps_pages(monkeypatch, tmp_path):
    """max_pages=2 → 最多翻 2 页。"""
    from satpred.collector.base import SourceError

    calls = {"n": 0}

    def fake_post_form(url, headers, data, auth=None):
        return {"access_token": "tok123"}

    def fake_get_json(url, headers, params=None):
        calls["n"] += 1
        return {"data": {"children": [
            {"data": {"selftext": "circle radius page content",
                      "created_utc": 1780000000, "id": "x"}},
        ], "after": "more"}}

    monkeypatch.setattr(rd, "_post_form", fake_post_form)
    monkeypatch.setattr(rd, "_get_json", fake_get_json)
    a = rd.RedditAdapter(client_id="id", client_secret="secret", max_pages=2)
    items = a.fetch("2026-01-01", tmp_path)
    assert calls["n"] == 2
    assert len(items) == 2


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
