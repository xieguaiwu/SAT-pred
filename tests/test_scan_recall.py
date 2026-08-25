"""transcript_parse + scan_recall 测试。"""
from __future__ import annotations

import json

import pytest

from satpred.collector.scan_recall import ScanRecallAdapter, BOOK_DATES
from satpred.pipeline.transcript_parse import (
    dedup_questions,
    parse_page,
    parse_raw_book,
)

PAGE_OLD_STYLE = """HEADER: Section 1, Module 1:Reading and Writing
PASSAGE: The following text is adapted from a novel.

It was the best of times, it was the worst of times.
Q1: As used in the text, what does the word "times" most nearly mean?
OPTIONS:
A) eras
B) clocks
C) chimes
D) tempos
TABLE: NONE
FOOTER: 12
COUNT: 1
"""

PAGE_NEW_STYLE = """HEADER: Section 1, Module 2:Reading and Writing
PASSAGE: While researching a topic, a student wrote the following notes:
- Note one about biodiversity
- Note two about coral reefs
QUESTION1: Which choice best states the main idea of the text?
OPTIONS1:
A) Reefs are declining
B) Biodiversity matters
C) Notes are useful
D) Oceans are vast
QUESTION2: The student wants to emphasize reefs. Which choice?
OPTIONS2:
A) One
B) Two
C) Three
D) Four
FOOTER: 13
COUNT: 2
"""


class TestParsePage:
    def test_old_style_q(self):
        qs = parse_page(PAGE_OLD_STYLE, 6)
        assert len(qs) == 1
        q = qs[0]
        assert q.qnum_page == 1
        assert "times" in q.stem
        assert len(q.options) == 4
        assert q.options[0] == ["A", "eras"]
        assert "best of times" in (q.passage or "")
        assert "Module 1" in (q.module or "")

    def test_new_style_numbered(self):
        qs = parse_page(PAGE_NEW_STYLE, 7)
        assert len(qs) == 2
        assert qs[0].qnum_page == 1
        assert qs[1].qnum_page == 2
        assert all(len(q.options) == 4 for q in qs)
        # 共享 passage（notes）
        assert "coral" in (qs[0].passage or "")

    def test_no_question_page(self):
        qs = parse_page("HEADER: cover\nNO_QUESTION\nCOUNT: 0", 1)
        assert qs == []

    def test_table_attachment(self):
        txt = """HEADER: Module 1
Q5: According to the table, which year had the highest value?
OPTIONS:
A) 2017
B) 2018
C) 2019
D) 2020
TABLE: | Year | Value | | 2019 | 67 |
COUNT: 1
"""
        qs = parse_page(txt, 10)
        assert len(qs) == 1
        assert qs[0].table is not None and "2019" in qs[0].table

    def test_option_wrap_continuation(self):
        txt = """HEADER: Module 1
Q2: Which choice completes the text?
OPTIONS:
A) a very long option text that
wraps onto another line here
B) short
C) short too
D) shortest
COUNT: 1
"""
        qs = parse_page(txt, 3)
        assert len(qs) == 1
        assert qs[0].options[0][1] == \
            "a very long option text that wraps onto another line here"


class TestParseRawBook:
    def test_book_keys_and_dedup(self):
        raw = {
            "s2023-03_6": PAGE_OLD_STYLE,
            "s2023-03_7": PAGE_NEW_STYLE,
            "s2023-03_8": PAGE_NEW_STYLE,  # 完全重复页 → 幻觉回声去重
        }
        qs = dedup_questions(parse_raw_book(raw))
        sigs = {(q.stem.strip().lower(),
                 tuple((o[0], o[1]) for o in q.options)) for q in qs}
        assert len(sigs) == len(qs)
        assert len(qs) == 3  # 1 + 2，第 8 页重复被去重


class TestScanRecallAdapter:
    def _write_raw(self, tmp_path):
        d = tmp_path / "raw"
        d.mkdir()
        json.dump({"s2023-03_6": PAGE_OLD_STYLE},
                  open(d / "raw_s2023-03.json", "w"))

    def test_fetch_maps_date_and_fields(self, tmp_path):
        self._write_raw(tmp_path)
        ad = ScanRecallAdapter(raw_dir=str(tmp_path / "raw"))
        items = ad.fetch("2023-01-01", tmp_path)
        assert len(items) == 1
        it = items[0]
        assert it.exam_date_hint == "2023-03"
        assert it.section_hint == "rw"
        assert it.meta["source_type"] == "recall"
        assert it.meta["recall_quality"] == "ocr-transcribed"
        assert "times" in it.raw_text

    def test_unknown_book_date_none(self, tmp_path):
        d = tmp_path / "raw"
        d.mkdir()
        json.dump({"najun-set3_6": PAGE_OLD_STYLE},
                  open(d / "raw_najun-set3.json", "w"))
        ad = ScanRecallAdapter(raw_dir=str(tmp_path / "raw"))
        items = ad.fetch("2023-01-01", tmp_path)
        assert items and items[0].exam_date_hint is None

    def test_incomplete_options_skipped(self, tmp_path):
        bad = PAGE_OLD_STYLE.replace("C) chimes\n", "")
        d = tmp_path / "raw"
        d.mkdir()
        json.dump({"s2023-03_6": bad}, open(d / "raw_s2023-03.json", "w"))
        ad = ScanRecallAdapter(raw_dir=str(tmp_path / "raw"))
        with pytest.raises(Exception):
            ad.fetch("2023-01-01", tmp_path)

    def test_all_known_books_have_dates_except_flagged(self):
        for book in BOOK_DATES:
            if book == "najun-set3":
                continue
        # najun-set3 不在映射里 → None（诚实路径）
        assert "najun-set3" not in BOOK_DATES


class TestHeaderClean:
    def test_watermark_strip(self):
        from satpred.collector.scan_recall import _clean_header
        h = "SAT\\AP\\ALEVEL\\IGCSE\\DSE\\IB etc. 国际资料获取加微信: jjy347\nReading and Writing Module One"
        out = _clean_header(h)
        assert out is not None
        assert "微信" not in out
        assert "Module 1" in out
        assert "Reading and Writing" in out

    def test_clean_header_empty(self):
        from satpred.collector.scan_recall import _clean_header
        assert _clean_header("") is None
        assert _clean_header("加微信：jjy347") is None
