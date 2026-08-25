"""llm.py 防幻觉测试（A7 资产，数字必须来自输入 JSON）。"""
from __future__ import annotations

from satpred.report.llm import narrate_with_guard, verify_numbers


def test_verify_numbers_catches_fabricated():
    data = {"dist": {"alg:linear-eq-1var": 0.62, "geo:circles": 0.38}, "n": 100}
    bad = "ALG 占 62.0%，GEO 占 38%，另有 45% 属于其他类别，样本 100 题。"
    hits = verify_numbers(bad, data)
    assert any("45" in h or "0.45" in h for h in hits)


def test_verify_numbers_passes_valid():
    data = {"p": 0.62, "n": 100}
    ok_text = "概率为 62%，样本 100 题。"
    assert verify_numbers(ok_text, data) == []


def test_narrate_falls_back_without_provider():
    cfg = {"provider": ""}
    assert narrate_with_guard(cfg, {"n": 10}) is None


def test_narrate_retries_then_falls_back(monkeypatch):
    calls = {"n": 0}

    def fake_chat(cfg_llm, messages):
        calls["n"] += 1
        return "幻觉数字 99%"

    monkeypatch.setattr("satpred.report.llm.llm_chat", fake_chat)
    out = narrate_with_guard({"provider": "deepseek"}, {"n": 10}, max_retries=3)
    assert out is None and calls["n"] == 3
