"""导入器测试：官方导出文件 → RawQuestion。"""
from __future__ import annotations

import json

from satpred.collector.question_bank import QuestionBankAdapter
from satpred.collector.practice_tests import PracticeTestsAdapter


def _write_qb(tmp_path):
    d = tmp_path / "qb"
    d.mkdir()
    payload = {"items": [
        {"text": "If 2x + 1 = 7, what is x?", "choices": ["1", "2", "3", "4"],
         "section": "math", "domain": "ALG", "skill": "alg:linear-eq-1var",
         "difficulty": "easy", "adaptive_context": "module1"},
    ]}
    (d / "question-bank-1.json").write_text(json.dumps(payload))
    return d


def test_question_bank_import(tmp_path):
    d = _write_qb(tmp_path)
    items = QuestionBankAdapter(export_dir=str(d)).fetch("2025-01-01", tmp_path)
    assert len(items) == 1
    r = items[0]
    assert r.source == "question-bank"
    assert r.meta["source_type"] == "official"
    assert r.meta["domain"] == "ALG" and r.meta["skill"] == "alg:linear-eq-1var"
    assert "3" not in json.dumps(r.meta["options"] + [""]) or "answer" not in r.meta


def test_practice_tests_import_no_labels(tmp_path):
    d = tmp_path / "pt"
    d.mkdir()
    payload = {"test_id": "pt1", "section": "rw",
               "adaptive_context": "module2-hard",
               "items": [{"text": "The committee ____ scheduled to meet.",
                          "choices": ["is", "are", "was", "were"]}]}
    (d / "practice-1.json").write_text(json.dumps(payload))
    items = PracticeTestsAdapter(export_dir=str(d)).fetch("2025-01-01", tmp_path)
    assert len(items) == 1
    assert items[0].meta["source_type"] == "practice"
    assert items[0].meta.get("domain") is None  # 无官方标签


def test_empty_export_dir_returns_nothing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert QuestionBankAdapter(export_dir=str(empty)).fetch("2025-01-01", tmp_path) == []
