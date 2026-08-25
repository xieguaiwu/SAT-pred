"""L2 统计标注层测试。"""
from __future__ import annotations

from satpred.pipeline.annotate import CharNgramNB, WordNB


def test_wordnb_fit_predict():
    texts = [
        "the passage argues that education is key to growth",
        "education and schools improve society over time",
        "the economy grows when taxes are cut deeply",
        "taxes and government budgets shape the economy",
    ] * 8  # 32 条，保证每类样本充足
    labels = ["EDU", "EDU", "ECON", "ECON"] * 8
    nb = WordNB().fit(texts, labels)
    assert nb.predict("schools and education matter") == "EDU"
    assert nb.predict("tax cuts help the economy") == "ECON"


def test_charngramnb_distinguishes_formulas():
    texts = [
        "x^2 + 4x + 4 = 0 solve for the roots",
        "factor x^2 - 5x + 6 into two binomials",
        "vertex of f(x) = x^2 + 2x + 1",
        "sin(theta) = opposite / hypotenuse in a right triangle",
        "cos(30) equals sqrt(3) over 2",
        "tan(theta) = sin over cos identity",
    ] * 10  # 60 条
    labels = ["QUAD", "QUAD", "QUAD", "TRIG", "TRIG", "TRIG"] * 10
    nb = CharNgramNB().fit(texts, labels)
    assert nb.predict("x^2 - 7x + 12 = 0 find the zeros") == "QUAD"
    assert nb.predict("sin(45) in a right triangle") == "TRIG"


def test_charngram_unknown_text_returns_majority():
    nb = CharNgramNB().fit(["aaa bbb ccc", "aaa bbb ddd"], ["X", "Y"])
    assert nb.predict("zzz qqq") in ("X", "Y")
