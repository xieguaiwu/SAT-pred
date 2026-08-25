"""kill.py 测试：K1/K3 全分支。"""
from __future__ import annotations

from satpred.eval.kill import decide_mode

CFG = {"kill": {"min_eval_sessions": 10, "top1_gain_pp": 3.0,
                "p_at5_gain_pp": 5.0}}


def test_k3_insufficient_sessions():
    mode, rep = decide_mode({"top1": 0.9}, {"b5": {"top1": 0.1}}, 9, CFG)
    assert mode == "descriptive"
    assert "K3" in " ".join(rep["reasons"])


def test_k1_fail_downgrades_to_descriptive():
    mode, rep = decide_mode({"top1": 0.50, "p_at5": 0.20},
                            {"b5": {"top1": 0.49, "p_at5": 0.18}}, 12, CFG)
    assert mode == "descriptive"
    assert rep["top1_gain_pp"] < 3.0 and rep["p_at5_gain_pp"] < 5.0


def test_k1_pass_by_top1_margin():
    mode, rep = decide_mode({"top1": 0.60, "p_at5": 0.0},
                            {"b5": {"top1": 0.55, "p_at5": 0.0}}, 12, CFG)
    assert mode == "predictive"
    assert rep["top1_gain_pp"] >= 3.0
