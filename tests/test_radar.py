"""RadarModel 测试：Poisson z、门槛、排序。"""
from __future__ import annotations

import pandas as pd

from satpred.models.radar import RadarModel


def _df():
    rows = []
    sessions = [f"2026-{m:02d}-01" for m in range(1, 13)]
    for i, s in enumerate(sessions):
        # alg:linear-eq-1var 每场 2 条（平稳）；geo:circles 后三场爆发
        rows.append({"exam_date": s, "skill": "alg:linear-eq-1var", "n": 2})
        if i >= 9:
            rows.append({"exam_date": s, "skill": "geo:circles", "n": 5})
    return pd.DataFrame(rows)


def test_poisson_z_values():
    m = RadarModel(ewma_halflife=6)
    counts = {"2026-01-01": 2, "2026-02-01": 2, "2026-03-01": 10}
    z = m._poisson_z(counts, sorted(counts))
    assert z > 2.0  # 突发显著
    flat = m._poisson_z({"2026-01-01": 2, "2026-02-01": 2, "2026-03-01": 2},
                        ["2026-01-01", "2026-02-01", "2026-03-01"])
    assert abs(flat) < 1.0


def test_min_recent_count_gate():
    df = _df()
    m = RadarModel(min_recent_count=7)
    m.fit(df)
    pred = m.predict("2026-12-15")
    keys = [r.key for r in pred.rising]
    assert "geo:circles" in keys      # 近三场 15 条 ≥ 7
    assert "alg:linear-eq-1var" not in keys  # 近三场 6 条 < 7，被门槛过滤


def test_rising_order_and_dist_sums():
    df = _df()
    m = RadarModel()
    m.fit(df)
    pred = m.predict("2026-12-15")
    scores = [r.score for r in pred.rising]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(pred.dist.values()) - 1.0) < 1e-9
    assert pred.mode == "descriptive"  # 模型默认不宣称预测，kill 裁决决定
