"""场次枚举 + 基线 B1-B5（B5 = 官方 spec 下推到技能级，DESIGN_DECISIONS D-3）。

所有 dist 键 = 活动技能 slug。域级分布永不作为预测输出（D-12），
B5 只作技能级基线（域内均匀分配下推）。
"""
from __future__ import annotations

import sqlite3

from ..spec import spec_for
from ..taxonomy import active_skills


def eval_sessions(conn: sqlite3.Connection, start: str, end: str) -> list[str]:
    sessions: set[str] = set()
    for r in conn.execute(
            "SELECT exam_date FROM sessions WHERE exam_date BETWEEN ? AND ?",
            (start, end)).fetchall():
        if r["exam_date"]:
            sessions.add(r["exam_date"])
    for r in conn.execute(
            "SELECT exam_date FROM questions WHERE source_type='recall' "
            "AND exam_date BETWEEN ? AND ?", (start, end)).fetchall():
        if r["exam_date"]:
            sessions.add(r["exam_date"])
    return sorted(sessions)


def _all_skills(conn: sqlite3.Connection, section: str) -> list[str]:
    return [s for v in active_skills(conn, section).values() for s in v]


def uniform_skill_dist(conn: sqlite3.Connection, section: str) -> dict[str, float]:
    skills = _all_skills(conn, section)
    return {s: 1.0 / len(skills) for s in skills}


def b5_skill_dist(conn: sqlite3.Connection, section: str) -> dict[str, float]:
    spec = spec_for(section)
    out: dict[str, float] = {}
    for domain, skills in active_skills(conn, section).items():
        share = spec.get(domain, 0.0) / max(len(skills), 1)
        for s in skills:
            out[s] = share
    total = sum(out.values()) or 1.0
    return {s: v / total for s, v in out.items()}


def actual_skill_dist(conn: sqlite3.Connection, session: str,
                      section: str) -> dict[str, float]:
    rows = conn.execute(
        "SELECT skill, COUNT(*) n FROM questions WHERE section=? "
        "AND source_type='recall' AND exam_date=? AND skill IS NOT NULL "
        "GROUP BY skill", (section, session)).fetchall()
    total = sum(r["n"] for r in rows)
    if total == 0:
        return {}
    return {r["skill"]: r["n"] / total for r in rows}


def longrun_skill_marginal(conn: sqlite3.Connection, section: str,
                           as_of: str) -> dict[str, float]:
    rows = conn.execute(
        "SELECT skill, COUNT(*) n FROM questions WHERE section=? "
        "AND source_type='recall' AND exam_date < ? AND skill IS NOT NULL "
        "GROUP BY skill", (section, as_of)).fetchall()
    total = sum(r["n"] for r in rows)
    if total == 0:
        return uniform_skill_dist(conn, section)
    return {r["skill"]: r["n"] / total for r in rows}


def persistence_skill_dist(conn: sqlite3.Connection, section: str,
                           prev_session: str) -> dict[str, float]:
    d = actual_skill_dist(conn, prev_session, section)
    return d if d else uniform_skill_dist(conn, section)
