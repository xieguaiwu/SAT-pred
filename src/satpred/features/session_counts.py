"""场次粒度计数特征（MVP-B；时间轴从雅思「月」换成「场次」）。"""
from __future__ import annotations

import sqlite3

import pandas as pd


def session_skill_counts(conn: sqlite3.Connection,
                         section: str = "rw") -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT exam_date, skill, COUNT(*) n FROM questions "
        "WHERE source_type='recall' AND section=? AND skill IS NOT NULL "
        "AND exam_date != '' GROUP BY exam_date, skill",
        conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["exam_date", "skill", "n"])
    return df[["exam_date", "skill", "n"]].sort_values("exam_date").reset_index(drop=True)


def session_difficulty_series(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT exam_date, perceived_difficulty, perceived_difficulty_votes AS votes "
        "FROM sessions WHERE perceived_difficulty IS NOT NULL "
        "AND perceived_difficulty_votes > 0 ORDER BY exam_date", conn)
    if df.empty:
        return pd.DataFrame(columns=["exam_date", "perceived_difficulty", "votes"])
    return df


def to_matrix(df: pd.DataFrame, skills: list[str]) -> pd.DataFrame:
    """场次×技能计数矩阵（缺失填 0）。"""
    if df.empty:
        return pd.DataFrame(columns=skills)
    m = df.pivot_table(index="exam_date", columns="skill", values="n",
                       aggfunc="sum", fill_value=0)
    for s in skills:
        if s not in m.columns:
            m[s] = 0
    return m[skills]
