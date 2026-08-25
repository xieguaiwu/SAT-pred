"""技能/域频率统计（MVP-A 基础，ARCHITECTURE §6.3）。"""
from __future__ import annotations

import sqlite3

import pandas as pd


def skill_freq_table(conn: sqlite3.Connection, section: str) -> pd.DataFrame:
    """域内技能频率。只含 domain 与 skill 均非 NULL 的行。"""
    df = pd.read_sql_query(
        "SELECT domain, skill, COUNT(*) n FROM questions "
        "WHERE section=? AND domain IS NOT NULL AND skill IS NOT NULL "
        "GROUP BY domain, skill", conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["domain", "skill", "n", "freq"])
    df["freq"] = df.groupby("domain")["n"].transform(lambda s: s / s.sum())
    return df[["domain", "skill", "n", "freq"]].sort_values(
        ["domain", "n"], ascending=[True, False]).reset_index(drop=True)


def domain_freq_table(conn: sqlite3.Connection, section: str) -> pd.DataFrame:
    """板块级域频率（与官方 spec 对照的基础）。"""
    df = pd.read_sql_query(
        "SELECT domain, COUNT(*) n FROM questions "
        "WHERE section=? AND domain IS NOT NULL GROUP BY domain",
        conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["domain", "n", "freq"])
    df["freq"] = df["n"] / df["n"].sum()
    return df[["domain", "n", "freq"]].sort_values("n", ascending=False).reset_index(drop=True)
