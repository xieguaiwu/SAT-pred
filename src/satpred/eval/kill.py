"""kill-criteria 裁决器（DESIGN_DECISIONS D-3；ARCHITECTURE §7）。

唯一裁决入口：radar 命令与报告都必须消费 decide_mode 的结果。
K1: 模型 top-1 超最强基线 < +3pp 且 P@5 增益 < +5pp → descriptive（两条件同时成立才降级）。
K3: 评估场次 < min_eval_sessions → 不跑回测/强制 descriptive。
（K2 数据管道检查在 signals/reddit 与 cli radar 实现。）
"""
from __future__ import annotations


def decide_mode(model_agg: dict, baseline_agg: dict[str, dict],
                n_eval_sessions: int, cfg: dict) -> tuple[str, dict]:
    kcfg = cfg.get("kill", {})
    min_sessions = int(kcfg.get("min_eval_sessions", 10))
    top1_pp = float(kcfg.get("top1_gain_pp", 3.0))
    p_pp = float(kcfg.get("p_at5_gain_pp", 5.0))

    if n_eval_sessions < min_sessions:
        return "descriptive", {
            "reasons": [f"K3 评估场次不足: {n_eval_sessions} < {min_sessions}"],
            "top1_gain_pp": 0.0, "p_at5_gain_pp": 0.0, "best_baseline_top1": 0.0}

    best_top1 = max((b.get("top1", 0.0) for b in baseline_agg.values()), default=0.0)
    best_p = max((b.get("p_at5", 0.0) for b in baseline_agg.values()), default=0.0)
    # 增益以百分点（pp）计：概率差 × 100（D-3 阈值 +3pp/+5pp）
    top1_gain = (float(model_agg.get("top1", 0.0)) - best_top1) * 100.0
    p_gain = (float(model_agg.get("p_at5", 0.0)) - best_p) * 100.0
    if top1_gain < top1_pp and p_gain < p_pp:
        return "descriptive", {
            "reasons": [f"K1 top-1 增益不足: {top1_gain:.2f}pp < {top1_pp}pp",
                        f"K1 P@5 增益不足: {p_gain:.2f}pp < {p_pp}pp"],
            "top1_gain_pp": round(top1_gain, 2),
            "p_at5_gain_pp": round(p_gain, 2),
            "best_baseline_top1": round(best_top1, 4)}
    return "predictive", {"reasons": ["K1 通过"],
                          "top1_gain_pp": round(top1_gain, 2),
                          "p_at5_gain_pp": round(p_gain, 2),
                          "best_baseline_top1": round(best_top1, 4)}
