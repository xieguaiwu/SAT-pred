"""L1 RW 规则测试（TAXONOMY §1 关键词）。"""
from __future__ import annotations

from satpred.pipeline.annotate import l1_classify_rw


def test_l1_rw_grammar_boundaries():
    r = l1_classify_rw(
        "Which choice completes the text so that it conforms to the "
        "conventions of Standard English? The team practiced hard however "
        "they lost the final game.")
    assert r["domain"] == "SEC"
    assert r["qtype"] == "grammar-boundaries"


def test_l1_rw_vocab_in_context():
    r = l1_classify_rw(
        "As used in the text, the word 'novel' most nearly means which "
        "of the following?")
    assert r["domain"] == "CS"
    assert r["qtype"] == "vocab-in-context"


def test_l1_rw_inference_and_unmatched():
    r = l1_classify_rw(
        "It can most reasonably be inferred from the text that the author "
        "believes which of the following?")
    assert r["domain"] == "II"
    assert r["qtype"] == "inference"
    r2 = l1_classify_rw("hello world 123")
    assert r2["domain"] is None and r2["qtype"] is None
