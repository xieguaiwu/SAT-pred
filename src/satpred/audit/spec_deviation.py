"""spec 偏差审计（MVP-A 核心）：域级 vs 官方 spec 常数；技能级 vs 域内均匀期望。

假设声明（DESIGN_DECISIONS D-3）：官方不公布 per-skill 比例，
技能级期望 = spec[domain] / n_skills(domain)，报告必须随结果声明此假设。
"""
from __future__ import annotations

import math
import sqlite3

from ..spec import SPEC_AS_OF, spec_for
from ..taxonomy import active_skills
from .freq import domain_freq_table, skill_freq_table


def spec_deviation(conn: sqlite3.Connection, section: str, cfg: dict) -> dict:
    audit_cfg = cfg.get("audit", {})
    z_thr = float(audit_cfg.get("z_threshold", 2.0))
    alpha = float(audit_cfg.get("alpha", 0.05))
    min_n = int(audit_cfg.get("min_n_per_domain", 30))
    spec = spec_for(section)

    ddf = domain_freq_table(conn, section)
    n_total = int(ddf["n"].sum())
    domain_rows: list[dict] = []
    for row in ddf.itertuples():
        s = spec.get(row.domain, 0.0)
        n_k = int(row.n)
        freq = float(row.freq)
        if n_k < min_n:
            z = float("nan")
            flag = False
        else:
            denom = math.sqrt(s * (1 - s) / n_total) if n_total else 0.0
            z = (freq - s) / denom if denom > 0 else float("nan")
            flag = abs(z) >= z_thr
        domain_rows.append({"domain": row.domain, "n": n_k, "freq": round(freq, 4),
                            "spec": s, "z": None if math.isnan(z) else round(z, 3),
                            "flag": flag})

    skills_by_domain = active_skills(conn, section)
    sdf = skill_freq_table(conn, section)
    skill_rows: list[dict] = []
    for row in sdf.itertuples():
        n_skills = len(skills_by_domain.get(row.domain, [])) or 1
        expected = spec.get(row.domain, 0.0) / n_skills
        denom = math.sqrt(expected * (1 - expected) / n_total) if n_total else 0.0
        z = (float(row.freq) - expected) / denom if denom > 0 else float("nan")
        skill_rows.append({
            "domain": row.domain, "skill": row.skill, "n": int(row.n),
            "freq": round(float(row.freq), 4), "expected": round(expected, 4),
            "z": None if math.isnan(z) else round(z, 3),
            "flag": abs(z) >= z_thr})

    return {"n": n_total, "as_of": SPEC_AS_OF, "alpha": alpha,
            "z_threshold": z_thr, "domain_rows": domain_rows,
            "skill_rows": skill_rows,
            "assumption": "技能级期望=域内均匀分配（官方不公布 per-skill 比例）"}
