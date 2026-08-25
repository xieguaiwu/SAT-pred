"""r/SAT 场后讨论流适配器（P3 源，DESIGN_DECISIONS D-4）。

compliance_risk: 仅 OAuth 官方 API；遵守速率限制；raw 快照只存结构化摘要
（技能提及行），不存档用户评论原文。匿名 JSON 接口 403 已实测。
"""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from ..collector.base import RawQuestion, SourceError
from ..pipeline.annotate import l1_classify_math, l1_classify_rw


def _get_json(url: str, headers: dict, params: dict | None = None) -> dict:
    import httpx
    resp = httpx.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _post_form(url: str, headers: dict, data: dict,
               auth: tuple[str, str] | None = None) -> dict:
    """OAuth form POST（Reddit access_token 端点要求 POST + HTTP Basic auth）。"""
    import httpx
    resp = httpx.post(url, headers=headers, data=data, auth=auth, timeout=30)
    resp.raise_for_status()
    return resp.json()


class RedditAdapter:
    name = "reddit"

    def __init__(self, subreddit: str = "SAT", max_comments: int = 2000,
                 max_pages: int = 15, client_id: str | None = None,
                 client_secret: str | None = None,
                 user_agent: str = "satpred/0.1"):
        self.subreddit = subreddit
        self.max_comments = max_comments
        self.max_pages = max_pages
        self.client_id = client_id or os.environ.get("REDDIT_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("REDDIT_CLIENT_SECRET")
        self.user_agent = user_agent

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not (self.client_id and self.client_secret):
            raise SourceError("Reddit OAuth 凭证缺失（REDDIT_CLIENT_ID/SECRET）")
        try:
            token = self._auth_token()
            headers = {"Authorization": f"bearer {token}",
                       "User-Agent": self.user_agent}
            posts: list[dict] = []
            after = None
            for _ in range(self.max_pages):
                params: dict = {"limit": 100}
                if after:
                    params["after"] = after
                data = _get_json(
                    f"https://oauth.reddit.com/r/{self.subreddit}/new",
                    headers=headers, params=params).get("data", {})
                children = data.get("children", [])
                if not children:
                    break
                posts.extend(children)
                after = data.get("after")
                # 已全部早于 since → 停止翻页
                oldest = children[-1].get("data", {}).get("created_utc", 0)
                if not after or not oldest or                         datetime.fromtimestamp(oldest).strftime("%Y-%m-%d") < since:
                    break
        except Exception as e:  # noqa: BLE001 —— 单源失败隔离
            raise SourceError(f"Reddit 拉取失败: {e}") from e

        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        n = 0
        for p in posts:
            data = p.get("data", {})
            selftext = data.get("selftext", "") or ""
            if not selftext:
                continue
            exam_hint = _guess_session(data.get("created_utc"), since)
            skill = _first_skill(selftext)
            if skill is None:
                continue
            out.append(RawQuestion(
                source=self.name, source_url=f"reddit://{data.get('id', '')}",
                fetched_at=fetched_at, raw_text=selftext[:500], raw_html_path=None,
                exam_date_hint=exam_hint, section_hint="math",
                meta={"source_type": "recall", "recall_quality": "LOW",
                      "region": "GLOBAL", "difficulty_source": "inferred"}))
            n += 1
            if n >= self.max_comments:
                break
        return out

    def _auth_token(self) -> str:
        resp = _post_form(
            "https://www.reddit.com/api/v1/access_token",
            headers={"User-Agent": self.user_agent},
            data={"grant_type": "client_credentials"},
            auth=(self.client_id, self.client_secret))
        token = resp.get("access_token")
        if not token:
            raise SourceError("Reddit OAuth token 缺失")
        return token


def _guess_session(created_utc: float | None, since: str) -> str | None:
    if not created_utc:
        return None
    dt = datetime.fromtimestamp(created_utc)
    return dt.strftime("%Y-%m-%d") if dt.strftime("%Y-%m-%d") >= since else None


def _first_skill(text: str) -> str | None:
    r = l1_classify_math(text)
    return r.get("skill")


def commit_signals(conn: sqlite3.Connection, raw_items: list[RawQuestion],
                   pulled_at: str, snapshot_id: str | None = None) -> int:
    """聚合提及计数 → signals 表 + sessions 表（存档快照纪律：防回溯修订）。

    感知难度 votes 优先取 meta['votes']（抓取端真实票数），缺失时回退提及条数。
    """
    snap = snapshot_id or f"{pulled_at[:10]}-{int(time.time())}"
    n = 0
    mentions: dict[tuple[str, str], int] = {}
    diff_vals: dict[str, list[float]] = {}
    diff_votes: dict[str, int] = {}
    for r in raw_items:
        if not r.exam_date_hint:
            continue
        skill = _first_skill(r.raw_text)
        if skill:
            key = (r.exam_date_hint, skill)
            mentions[key] = mentions.get(key, 0) + 1
        pd_ = r.meta.get("perceived_difficulty")
        if pd_ is not None:
            diff_vals.setdefault(r.exam_date_hint, []).append(float(pd_))
            diff_votes[r.exam_date_hint] = (diff_votes.get(r.exam_date_hint, 0)
                                            + int(r.meta.get("votes") or 1))
    for (exam, skill), cnt in mentions.items():
        conn.execute(
            "INSERT OR IGNORE INTO signals(exam_date, signal_type, key, value, "
            "pulled_at, snapshot_id) VALUES(?,?,?,?,?,?)",
            (exam, "skill_mention", skill, float(cnt), pulled_at, snap))
        n += 1
    for exam, vals in diff_vals.items():
        mean_diff = round(sum(vals) / len(vals), 3)
        votes = diff_votes.get(exam, len(vals))
        conn.execute(
            "INSERT INTO sessions(exam_date, region, perceived_difficulty, "
            "perceived_difficulty_votes, updated_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(exam_date) DO UPDATE SET "
            "perceived_difficulty=excluded.perceived_difficulty, "
            "perceived_difficulty_votes=excluded.perceived_difficulty_votes, "
            "updated_at=excluded.updated_at",
            (exam, "GLOBAL", mean_diff, votes, pulled_at))
        conn.execute(
            "INSERT OR IGNORE INTO signals(exam_date, signal_type, key, value, "
            "pulled_at, snapshot_id) VALUES(?,?,?,?,?,?)",
            (exam, "perceived_difficulty", "__difficulty__", mean_diff,
             pulled_at, snap))
        n += 1
    conn.commit()
    return n
