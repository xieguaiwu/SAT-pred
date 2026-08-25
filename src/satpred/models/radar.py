"""R1 场次版趋势雷达（IELTS r1.py 直接移植，时间轴月→场次）。

升温分 r_i = 0.4·z_i(Poisson 突发) + 0.4·τ_i(趋势 t) + 0.2·MK_i(Mann-Kendall)。
dist = Dirichlet 平滑技能提及分布（α=2，先验均匀）。
mode 默认 'descriptive'：模型不宣称预测，由 eval/kill.py 裁决。

输入契约：fit 接受两类 DataFrame——
  1) 原始题行（eval/backtest.run_backtest 传入，每行 = 1 条提及）；
  2) 场次聚合行（features/session_counts.session_skill_counts 传入，
     含 n 列 = 该场次×技能提及数）。predict 按行是否有 n 列取值，
     兼容两条调用路径（PLAN Task 24/26 内部矛盾以测试为准修正）。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

from .base import Prediction, RisingItem


class RadarModel:
    name = "radar"

    def __init__(self, ewma_halflife: int = 6, trend_window: int = 14,
                 topk: int = 5, min_recent_count: int = 3,
                 w_z: float = 0.4, w_tau: float = 0.4, w_mk: float = 0.2,
                 dirichlet_alpha: float = 2.0, n_bootstrap: int = 200,
                 seed: int = 42):
        self.ewma_halflife = ewma_halflife
        self.trend_window = trend_window
        self.topk = topk
        self.min_recent_count = min_recent_count
        self.w_z, self.w_tau, self.w_mk = w_z, w_tau, w_mk
        self.dirichlet_alpha = dirichlet_alpha
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self._questions: pd.DataFrame | None = None

    def fit(self, questions: pd.DataFrame, signals=None) -> None:
        self._questions = questions.copy()

    def predict(self, session: str) -> Prediction:
        q = self._questions
        assert q is not None, "fit() first"
        q = q[q["skill"].notna()]  # 未标注行不参与（backtest 原始行含 skill NULL）
        sessions = sorted(q["exam_date"].unique())
        skills = sorted(q["skill"].unique())

        # 1) 技能序列（原始行每行 1 条；聚合行按 n 列计数）
        series: dict[str, dict[str, int]] = {}
        for r in q.itertuples():
            series.setdefault(r.skill, {})
            series[r.skill][r.exam_date] = (series[r.skill].get(r.exam_date, 0)
                                            + int(getattr(r, "n", 1) or 1))

        # 2) 升温榜
        rising: list[RisingItem] = []
        for skill, counts in series.items():
            recent3 = sum(counts.get(s, 0) for s in sessions[-3:])
            if recent3 < self.min_recent_count:
                continue
            z = self._poisson_z(counts, sessions)
            tau = self._trend_t(counts, sessions)
            mk = self._mann_kendall(counts, sessions)
            z = 0.0 if np.isnan(z) else z
            tau = 0.0 if np.isnan(tau) else tau
            mk = 0.0 if np.isnan(mk) else mk
            r_i = self.w_z * z + self.w_tau * tau + self.w_mk * mk
            rising.append(RisingItem(
                key=skill, score=float(r_i), recent_count=int(recent3),
                trend_t=float(tau),
                evidence={"z": float(z), "mk": float(mk),
                          "counts": {s: counts.get(s, 0) for s in sessions[-6:]}}))
        rising.sort(key=lambda x: x.score, reverse=True)
        rising = rising[: self.topk]

        # 3) 技能提及分布（Dirichlet 平滑，先验均匀）
        totals = {sk: sum(series.get(sk, {}).values()) for sk in skills}
        n_total = sum(totals.values()) or 1
        alpha = self.dirichlet_alpha
        dist = {sk: (totals[sk] + alpha / len(skills)) / (n_total + alpha)
                for sk in skills}

        # 4) bootstrap CI（禁裸点估计）
        ci: dict[str, tuple[float, float]] = {}
        rng = np.random.default_rng(self.seed)
        all_obs = np.concatenate([[sk] * totals[sk] for sk in skills]) if totals else \
            np.array([])
        if len(all_obs) >= 5 and self.n_bootstrap > 0:
            draws = rng.choice(all_obs, size=(self.n_bootstrap, len(all_obs)),
                               replace=True)
            for i, sk in enumerate(skills):
                fracs = (draws == sk).mean(axis=1)
                lo, hi = np.percentile(fracs, [5, 95])
                ci[sk] = (round(float(lo), 4), round(float(hi), 4))

        meta = {"model": self.name, "train_n": int(len(q)),
                "n_skills": len(skills), "data_end": sessions[-1] if sessions else None}
        return Prediction(dist=dist, rising=rising, ci=ci, mode="descriptive", meta=meta)

    def _poisson_z(self, counts: dict[str, int], sessions: list[str]) -> float:
        decay = 0.5 ** (1 / self.ewma_halflife)
        mu: float | None = None
        for s in sessions:
            n = counts.get(s, 0)
            mu = n if mu is None else decay * mu + (1 - decay) * n
        if mu is None or mu <= 0:
            return 0.0
        last = counts.get(sessions[-1], 0) if sessions else 0
        return (last - mu) / np.sqrt(mu + 1)

    def _trend_t(self, counts: dict[str, int], sessions: list[str]) -> float:
        win = sessions[-self.trend_window:]
        if len(win) < 6:
            return 0.0
        y = np.array([counts.get(s, 0) for s in win], dtype=float)
        x = np.arange(len(y))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            slope = sps.theilslopes(y, x)[0]
        tau, p = sps.kendalltau(x, y)
        if p is None or p <= 0 or slope == 0:
            return 0.0
        return float(sps.norm.ppf(1 - p / 2) * np.sign(tau))

    def _mann_kendall(self, counts: dict[str, int], sessions: list[str]) -> float:
        win = sessions[-self.trend_window:]
        if len(win) < 6:
            return 0.0
        y = np.array([counts.get(s, 0) for s in win], dtype=float)
        n = len(y)
        s = sum(np.sign(y[j] - y[i]) for i in range(n) for j in range(i + 1, n))
        var = n * (n - 1) * (2 * n + 5) / 18
        if var == 0:
            return 0.0
        return float((s - 1) / np.sqrt(var) if s > 0 else
                     (s + 1) / np.sqrt(var) if s < 0 else 0.0)
