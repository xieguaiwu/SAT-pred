"""Walk-forward 回测（场次粒度）+ 指标（IELTS MODEL_MECHANISM §5/§6 移植）。

防泄漏硬约束：fit 只用场次之前的数据；信号只用已存档快照；
实际分布 = 题库最终版 recall 数据。
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .baselines import actual_skill_dist

_KL_CLIP = 0.05  # KL 平滑下限（概率 0 → 0.05，否则 KL 发散至 >1）


def metrics_for(pred_dist: dict[str, float],
                actual_dist: dict[str, float]) -> dict[str, float]:
    if not actual_dist:
        return {"top1": 0.0, "top3": 0.0, "kl": 0.0, "brier": 0.0, "ece": 0.0}
    keys = sorted(actual_dist)
    p = np.array([pred_dist.get(k, 0.0) for k in keys], dtype=float)
    a = np.array([actual_dist[k] for k in keys], dtype=float)
    p = np.clip(p, _KL_CLIP, 1)
    p = p / p.sum()
    a = a / a.sum()
    top1 = float(np.argmax(p) == np.argmax(a))
    top3 = float(np.argmax(a) in np.argsort(p)[-3:])
    kl = float((a * np.log(a / p)).sum())
    brier = float(np.mean((p - a) ** 2))
    ece = 0.0
    for lo in np.linspace(0, 1, 11)[:-1]:
        hi = lo + 0.1
        idx = (p >= lo) & (p < hi)
        if idx.any():
            ece += idx.sum() * abs(a[idx].mean() - p[idx].mean())
    ece = ece / len(a) if len(a) else 0.0
    return {"top1": top1, "top3": top3, "kl": round(kl, 4),
            "brier": round(brier, 4), "ece": round(ece, 4)}


def rising_metrics(pred_rising: list, actual_rising: list) -> dict[str, float]:
    p5 = {r.key for r in pred_rising[:5]}
    a5 = {r.key for r in actual_rising[:5]}
    if not a5:
        return {"p_at5": 0.0, "r_at5": 0.0}
    inter = p5 & a5
    return {"p_at5": len(inter) / 5, "r_at5": len(inter) / len(a5)}


def run_backtest(conn: sqlite3.Connection, model, sessions: list[str],
                 section: str) -> dict:
    by_session: list[dict] = []
    for s in sessions:
        df = pd.read_sql_query(
            "SELECT * FROM questions WHERE source_type='recall' "
            "AND section=? AND exam_date < ?", conn, params=(section, s))
        model.fit(df)
        pred = model.predict(s)
        actual = actual_skill_dist(conn, s, section)
        m = metrics_for(pred.dist, actual)
        by_session.append({"session": s, **m})
    agg: dict[str, float] = {}
    if by_session:
        for k in ("top1", "top3", "kl", "brier", "ece"):
            agg[k] = round(float(np.mean([r[k] for r in by_session])), 4)
    else:
        agg = {"top1": 0.0, "top3": 0.0, "kl": 0.0, "brier": 0.0, "ece": 0.0}
    return {"by_session": by_session, "aggregate": agg}
