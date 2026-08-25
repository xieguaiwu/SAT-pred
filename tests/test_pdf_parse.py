"""pdf_parse.py 测试。

fixture 策略：
- 合成 PDF（fitz 生成）：灰色题号条 + 数字 span + 题干/选项，覆盖
  锚点检测、装饰题号（'. 1 ,' / '- 23 - - - -'）、项目符号选项、
  答案键拒绝、图依赖跳过、grid-in 等分支 —— 无版权内容，自包含。
- 真实 PDF 集成回归（skipif data/raw 不存在）：8 卷官方线性卷全量
  解析统计下限断言。
"""
from __future__ import annotations

import json

import fitz
import pytest

from satpred.collector.pdf_parse import (
    SourceError,
    _number_of,
    _split_choices,
    Question,
    Anchor,
    clean_text,
    parse_test_pdf,
    write_import_json,
)

# ---------------------------------------------------------------------------
# 合成 PDF 构造
# ---------------------------------------------------------------------------

BAR_X0, BAR_X1, BAR_W = 35.9, 278.3, 242.4          # 常规左栏题号条


def _add_question(page: fitz.Page, n: int, bar_y: float, lines: list[str],
                  num_deco: str | None = None,
                  wide: bool = False,
                  image: fitz.Rect | None = None) -> None:
    """插入一题：灰色题号条 + 题号 span + 内容行（可带装饰题号/全宽条/图片）。"""
    x1 = 556.7 if wide else BAR_X1
    page.draw_rect(fitz.Rect(BAR_X0, bar_y, x1, bar_y + 12),
                   fill=(0.75, 0.75, 0.75))
    num_text = num_deco if num_deco is not None else str(n)
    page.insert_text((BAR_X0 + 6, bar_y + 10), num_text, fontsize=9)
    y = bar_y + 27
    for ln in lines:
        page.insert_text((54, y), ln, fontsize=9)
        y += 13
    if image is not None:
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 4, 4), 0)
        page.insert_image(image, pixmap=pix)


def _make_test_pdf(path, module_titles=("Reading and Writing", "Reading and Writing",
                                         "Math", "Math"),
                   questions=None) -> None:
    """4 页合成卷（每页一模块），questions 按页给题目列表。"""
    doc = fitz.open()
    for pi, title in enumerate(module_titles):
        page = doc.new_page()                       # letter 612x792
        page.insert_text((100, 105), title, fontsize=10)
        for q in (questions or {}).get(pi, []):
            _add_question(page, **q)
    doc.save(path)
    doc.close()


# ---------------------------------------------------------------------------
# 单元测试
# ---------------------------------------------------------------------------

class TestNumberOf:
    def test_pure_digit(self):
        assert _number_of("5") == 5
        assert _number_of("23") == 23

    def test_decorated_answer_grid(self):
        # test 7/9 实测文本层：答题格装饰包围题号
        assert _number_of(". 1 ,") == 1
        assert _number_of("- 23 - - - -") == 23
        assert _number_of(". 2 , ________") == 2

    def test_non_number_lines(self):
        assert _number_of("________") is None
        assert _number_of("- - - -") is None
        assert _number_of("2019") is None            # >2 位（表格年份）
        assert _number_of("A) alpha") is None
        assert _number_of("") is None

    def test_out_of_range(self):
        assert _number_of("0") is None
        assert _number_of("99") is None


class TestCleanText:
    def test_normalizations(self):
        assert clean_text("percent sign") == "%"
        assert clean_text("dollar sign 12") == "$12"

    def test_referenced_content_stripped(self):
        assert clean_text("start referenced content: foo end referenced content") == "foo"

    def test_whitespace_collapse(self):
        assert clean_text("  a \n  b  ") == "a b"


class TestSplitChoices:
    def _q(self, lines):
        return Question(n=1, section="rw", module=1,
                        anchor=Anchor(n=1, y=115, x=36, column="L",
                                      bar=fitz.Rect(36, 115, 278, 127),
                                      page=0, num_y=117),
                        lines=[type("L", (), {"text": t, "y0": 100 + i,
                                              "x0": 54, "x1": 200})()
                               for i, t in enumerate(lines)])

    def test_standard_abcd(self):
        stem, choices = _split_choices(self._q(
            ["The committee ____ scheduled to meet.",
             "A) is", "B) are", "C) was", "D) were"]))
        assert choices == ["is", "are", "was", "were"]
        assert "committee" in stem

    def test_continuation_lines_join_choice(self):
        stem, choices = _split_choices(self._q(
            ["Which choice best states the main idea?",
             "A) a very long option that", "wraps to a second line",
             "B) short"]))
        assert choices[0] == "a very long option that wraps to a second line"

    def test_bullet_choices_after_prompt(self):
        # test 8 vocab 题：选项以 • 渲染，仅出现在题干提示语之后
        stem, choices = _split_choices(self._q(
            ["Which choice completes the text with the most",
             "logical and precise word or phrase?",
             "• confusing for", "• attractive to",
             "• corrected by", "• similar to"]))
        assert choices == ["confusing for", "attractive to",
                           "corrected by", "similar to"]

    def test_notes_bullets_stay_in_stem(self):
        # 笔记题：提示语之前的 • 是笔记行，不得误读为选项
        stem, choices = _split_choices(self._q(
            ["A student has taken the following notes:",
             "• Fact one about birds.",
             "• Fact two about lizards.",
             "The student wants to state the main finding."]))
        assert choices == []
        assert "Fact one" in stem and "Fact two" in stem

    def test_grid_in_has_no_choices(self):
        stem, choices = _split_choices(self._q(
            ["What is the value of x if 2x = 10?"]))
        assert choices == [] and "2x = 10" in stem


# ---------------------------------------------------------------------------
# 合成 PDF 端到端
# ---------------------------------------------------------------------------

def test_parse_synthetic_pdf_end_to_end(tmp_path):
    rw_lines = ["Which choice completes the text?",
                "A) alpha", "B) beta", "C) gamma", "D) delta"]
    math_lines = ["If 2x + 1 = 7, what is x?",
                  "A) 1", "B) 2", "C) 3", "D) 4"]
    pdf = tmp_path / "synth.pdf"
    _make_test_pdf(pdf, questions={
        0: [dict(n=1, bar_y=115, lines=rw_lines)],
        1: [dict(n=1, bar_y=115, lines=rw_lines)],
        2: [dict(n=1, bar_y=115, lines=math_lines)],
        3: [dict(n=1, bar_y=115, lines=math_lines)],
    })
    res = parse_test_pdf(pdf)
    assert len(res.modules) == 4
    for m in res.modules:
        assert m.n_anchors == 1 and m.n_kept == 1 and m.n_skipped == 0
        assert m.seq_ok
    assert [q.section for q in res.questions] == ["rw", "rw", "math", "math"]
    rw_q = res.questions[0]
    assert rw_q.choices == ["alpha", "beta", "gamma", "delta"]
    assert rw_q.skipped is None
    assert res.sha256 and res.bytes > 0


def test_decorated_number_anchor_recovered(tmp_path):
    # 复现 test 9 页 18：题号 span 带 '.'/',' 装饰，锚点必须恢复
    pdf = tmp_path / "deco.pdf"
    _make_test_pdf(pdf, questions={
        0: [dict(n=1, bar_y=115, num_deco=". 1 ,",
                  lines=["Which choice completes the text?",
                         "A) a", "B) b", "C) c", "D) d"]),
             dict(n=2, bar_y=330, num_deco="- 2 - - - -",
                  lines=["Which choice completes the text?",
                         "A) a", "B) b", "C) c", "D) d"])],
        1: [], 2: [], 3: [],
    })
    res = parse_test_pdf(pdf)
    m = res.modules[0]
    assert m.n_anchors == 2 and m.n_kept == 2
    assert m.seq_ok


def test_answer_key_rejected(tmp_path):
    # 合规红线：含答案键标记的 PDF 整卷拒绝
    pdf = tmp_path / "key.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 300), "ANSWER KEY", fontsize=12)
    doc.save(pdf)
    doc.close()
    with pytest.raises(SourceError):
        parse_test_pdf(pdf)


def test_figure_dependent_skipped(tmp_path):
    pdf = tmp_path / "fig.pdf"
    _make_test_pdf(pdf, questions={
        0: [dict(n=1, bar_y=115,
                  lines=["Based on the figure, which choice is best?",
                         "A) a", "B) b", "C) c", "D) d"],
                  image=fitz.Rect(60, 150, 150, 260))],
        1: [], 2: [], 3: [],
    })
    res = parse_test_pdf(pdf)
    m = res.modules[0]
    assert m.n_anchors == 1 and m.n_kept == 0 and m.n_skipped == 1
    assert m.skip_reasons == {"figure": 1}


def test_math_grid_in_no_choices(tmp_path):
    # 无选项印刷的 math 题（student-produced response）以 qtype 入库
    pdf = tmp_path / "grid.pdf"
    _make_test_pdf(pdf, questions={
        0: [], 1: [],
        2: [dict(n=1, bar_y=115, lines=["What is the value of x?"])],
        3: [],
    })
    res = parse_test_pdf(pdf)
    m = res.modules[2]
    assert m.n_kept == 1 and m.n_skipped == 0
    q = [q for q in res.questions if q.section == "math"][0]
    assert q.qtype == "grid_in" and q.choices == []


def test_rw_no_choices_skipped(tmp_path):
    # rw 题无选项 → 宁缺毋滥，跳过
    pdf = tmp_path / "norw.pdf"
    _make_test_pdf(pdf, questions={
        0: [dict(n=1, bar_y=115, lines=["Some stem without choices."])],
        1: [], 2: [], 3: [],
    })
    res = parse_test_pdf(pdf)
    m = res.modules[0]
    assert m.n_kept == 0 and m.skip_reasons == {"no_choices": 1}


def test_write_import_json_schema(tmp_path):
    pdf = tmp_path / "synth2.pdf"
    _make_test_pdf(pdf, questions={
        0: [dict(n=1, bar_y=115,
                  lines=["Which choice completes the text?",
                         "A) alpha", "B) beta", "C) gamma", "D) delta"])],
        1: [], 2: [], 3: [],
    })
    res = parse_test_pdf(pdf)
    written = write_import_json(res, out_dir=tmp_path / "out")
    assert len(written) == 4
    payload = json.loads((written[0]).read_text(encoding="utf-8"))
    assert set(payload) == {"test_id", "section", "adaptive_context",
                            "exam_date", "items"}
    item = payload["items"][0]
    assert set(item) == {"text", "choices"} and len(item["choices"]) == 4
    # 不含任何答案键字段（合规）
    assert "answer" not in json.dumps(payload)


# ---------------------------------------------------------------------------
# 真实 PDF 集成回归（data/ 为 gitignored，缺失时跳过）
# ---------------------------------------------------------------------------

REAL_DIR = "data/raw/practice_tests"

needs_real_pdfs = pytest.mark.skipif(
    not (__import__("pathlib").Path(REAL_DIR) / "sat-practice-test-4-digital.pdf").exists(),
    reason="data/raw/practice_tests 不存在（真实 PDF 未下载）")


@needs_real_pdfs
def test_real_pdfs_all_parse_clean():
    from satpred.collector.pdf_parse import parse_pdf_dir
    results = parse_pdf_dir(REAL_DIR)
    assert len(results) == 8
    for res in results:
        t = res.total()
        # 每卷 4 模块 × (33/27) 题号 = 120 锚点
        assert t["anchors"] == 120, res.test_id
        assert t["kept"] >= 85, res.test_id          # 下限防回归
        for m in res.modules:
            assert m.seq_ok, f"{res.test_id} {m.section}-m{m.module}"


@needs_real_pdfs
def test_real_pdf_never_contains_answer_key():
    # 合规红线：所有真实卷解析前必须通过答案键扫描
    import fitz
    from satpred.collector.pdf_parse import _ANSWER_KEY_MARKERS
    from pathlib import Path
    for f in Path(REAL_DIR).glob("sat-practice-test-*-digital.pdf"):
        doc = fitz.open(f)
        try:
            for i in range(len(doc)):
                t = doc[i].get_text()
                assert not any(m in t for m in _ANSWER_KEY_MARKERS), f"{f.name} p{i}"
        finally:
            doc.close()
