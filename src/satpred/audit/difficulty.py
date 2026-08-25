"""难度分布统计（MVP-A）。difficulty_source 官方/推断分列（回忆题难度有系统偏差）。"""
from __future__ import annotations

import sqlite3


def difficulty_stats(conn: sqlite3.Connection, section: str) -> dict:
    rows = conn.execute(
        "SELECT domain, difficulty, difficulty_source FROM questions "
        "WHERE section=?", (section,)).fetchall()
    by_diff: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0, "unknown": 0}
    by_dom: dict[str, dict[str, int]] = {}
    official_n = inferred_n = 0
    for r in rows:
        d = r["difficulty"] or "unknown"
        by_diff[d] = by_diff.get(d, 0) + 1
        by_dom.setdefault(r["domain"] or "NULL", {}).setdefault(d, 0)
        by_dom[r["domain"] or "NULL"][d] += 1
        if r["difficulty_source"] == "official":
            official_n += 1
        elif r["difficulty_source"] == "inferred":
            inferred_n += 1
    return {"by_difficulty": by_diff, "by_domain_difficulty": by_dom,
            "official_n": official_n, "inferred_n": inferred_n}
