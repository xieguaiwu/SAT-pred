"""备考覆盖缺口审计（MVP-A）：词表有而题库无、低频技能、practice 缺位。"""
from __future__ import annotations

import sqlite3

from ..taxonomy import active_skills
from .freq import skill_freq_table


def coverage_gaps(conn: sqlite3.Connection, section: str, cfg: dict) -> dict:
    thr = float(cfg.get("audit", {}).get("low_freq_threshold", 0.03))
    skills_by_domain = active_skills(conn, section)
    all_skills = [s for v in skills_by_domain.values() for s in v]
    sdf = skill_freq_table(conn, section)
    observed = set(sdf["skill"]) if not sdf.empty else set()
    uncovered = [s for s in all_skills if s not in observed]
    low_freq = [{"skill": r.skill, "n": int(r.n), "freq": round(float(r.freq), 4)}
                for r in sdf.itertuples() if float(r.freq) < thr]
    practice_rows = conn.execute(
        "SELECT DISTINCT skill FROM questions WHERE section=? "
        "AND source_type='practice' AND skill IS NOT NULL", (section,)).fetchall()
    practice_seen = {r["skill"] for r in practice_rows}
    practice_missing = [s for s in all_skills if s in observed and s not in practice_seen]
    return {"uncovered_skills": sorted(uncovered),
            "low_freq_skills": sorted(low_freq, key=lambda d: d["freq"]),
            "practice_missing": sorted(practice_missing)}
