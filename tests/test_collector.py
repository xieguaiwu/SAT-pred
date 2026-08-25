"""collector 测试：协议字段与合成源确定性。"""
from __future__ import annotations

from pathlib import Path

from satpred.collector.base import RawQuestion
from satpred.collector.synth import SynthAdapter


def test_synth_fetch_deterministic(tmp_path):
    a = SynthAdapter(n_per_section=20, seed=42)
    b = SynthAdapter(n_per_section=20, seed=42)
    ra = a.fetch("2025-01-01", tmp_path)
    rb = b.fetch("2025-01-01", tmp_path)
    assert len(ra) == len(rb) == 40
    assert [r.raw_text for r in ra] == [r.raw_text for r in rb]


def test_synth_fields_valid(tmp_path):
    items = SynthAdapter(n_per_section=10, seed=7).fetch("2025-01-01", tmp_path)
    for r in items:
        assert isinstance(r, RawQuestion)
        assert r.section_hint in ("rw", "math")
        assert r.source == "synth"
        assert r.meta["source_type"] in ("recall", "practice")
        assert r.exam_date_hint and r.exam_date_hint >= "2025-03-01"
        assert len(r.raw_text) > 10
    n_recall = sum(1 for r in items if r.meta["source_type"] == "recall")
    assert 0 < n_recall < len(items)
