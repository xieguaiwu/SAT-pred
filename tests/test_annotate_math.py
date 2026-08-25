"""L1 Math 规则测试（TAXONOMY §2/§3 关键词，预期一致率 80%+）。"""
from __future__ import annotations

from satpred.pipeline.annotate import l1_classify_math


def test_l1_math_linear_system():
    r = l1_classify_math("Solve the system of equations: 2x + y = 10 and x - y = 2.")
    assert r["domain"] == "ALG"
    assert r["skill"] == "alg:systems-linear"
    assert r["template_id"] == "tpl:linear-system-solution"


def test_l1_math_vertex_and_circle():
    r = l1_classify_math("What is the vertex of the parabola f(x) = 2(x - 3)^2 + 5?")
    assert r["domain"] == "ADV"
    assert r["template_id"] == "tpl:quadratic-vertex-form"
    r2 = l1_classify_math(
        "In the xy-plane, the graph of (x - 2)^2 + (y + 1)^2 = 16 is a circle. "
        "What is its radius?")
    assert r2["domain"] == "GEO"
    assert r2["template_id"] == "tpl:circle-equation-center"


def test_l1_math_percent_and_unmatched():
    r = l1_classify_math("After a 25 percent discount, the price is 30 dollars. What was the original price?")
    assert r["domain"] == "PSDA"
    assert r["skill"] == "psda:percentages"
    assert r["template_id"] == "tpl:percent-change"
    r2 = l1_classify_math("2 + 2")
    assert r2["domain"] is None and r2["skill"] is None
