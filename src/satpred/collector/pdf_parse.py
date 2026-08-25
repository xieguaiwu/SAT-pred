"""官方线性练习卷 PDF 解析器（PyMuPDF 文本层提取）。

输入：College Board 官方公开的 digital SAT 线性练习卷 PDF
（sat-practice-test-{4..11}-digital.pdf）。
输出：practice-tests 导入器 schema（practice-{N}-{section}-m{k}.json）。

合规红线（Global Constraints）：
- 不解析答案键。官方线性卷 PDF 不含答案键（评分在 sat.org/digital-practice 线上完成），
  解析前防御性扫描 "ANSWER KEY"/"Correct Answer" 等标记，命中即拒绝整卷。
- 只解析模块页面区间（DIRECTIONS 页到 STOP/No Test Material 页之间），
  不触碰卷首/卷尾说明页。
- 图片/矢量图依赖题（figure_dependent）一律跳过入库，宁缺毋滥。

版式事实（2026-08 实测 tests 4-11，letter 612x792，双栏 x≈315 分界）：
- 题号锚点 = 灰色题号条（填充矩形，h≈12，w>200）+ 左端纯数字 span；
  全宽题（w>280）横跨两栏（仅 test 4/5/6/8/10/11 各 1-3 题）。
- 页眉区 y<90（Module 标题/册页码）、页脚区 y>735（Unauthorized copying/CONTINUE/页码）。
- 栏分隔线：tests 4-10 为点线文本，test 11 为竖线矢量（w<3, h>400）。
- 线性卷全为四选一选择题（无 grid-in）；选项格式 A)..D)（test 11 为 "A)\\t"）。
- 已知文本层缺陷（保留原样，见 docs/DATA_ASSETS.md）：填空词位渲染为 "blank"、
  数学公式乱序（2x2 即 2x²）、"percent sign"/"dollar sign" 替身（已归一化）、
  "Start/End referenced Content" 无障碍标签（已剥离）。

失败宁可丢弃：题号序列断裂、无选项的题、图依赖题均不计入 items。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF

__all__ = [
    "ParseStats", "TestParseResult", "parse_test_pdf", "parse_pdf_dir",
    "write_import_json", "update_manifest", "clean_text", "SourceError",
]

COL_X = 315.0          # 栏分界 x
HEADER_Y = 90.0        # 页眉区上界（含 test 11 册页码）
FOOTER_Y = 735.0       # 页脚区下界
_BAR_H_MIN, _BAR_H_MAX = 11.0, 14.0
_BAR_W_MIN, _BAR_W_FULL = 200.0, 280.0

_SEP_RE = re.compile(r"^[\s.\-–—~·∙*_,]+$")   # 点/虚线分隔行（含 '_' 答题格装饰）
_CHOICE_RE = re.compile(r"^\s*([A-D])\)\s*(.*)$")
_BULLET_CHOICE_RE = re.compile(r"^\s*[•◦●]\s+(.*)$")
# 题干提示语：其后出现的项目符号行才可能是选项（官卷 vocab 题选项渲染为 • 列表；
# 笔记题（notes）的 • 笔记行出现在提示语之前，不受影响）
_PROMPT_MARKERS = (
    "Which choice completes the text",
    "Which choice most effectively",
    "Which choice most logically",
    "Which choice best",
    "The student wants to",
    "Which quotation from",
    "Which finding, if true",
    "According to the text",
    "Based on the text",
    "What does the text most strongly suggest",
    "Which statement",
    "The student notes that",
)
_STARTREF_RE = re.compile(r"start\s+referenced\s+content\s*:?\s*", re.I)
_ENDREF_RE = re.compile(r"\s*end\s+referenced\s+content", re.I)
_PERCENT_RE = re.compile(r"percent\s+sign\b", re.I)
_DOLLAR_RE = re.compile(r"dollar\s+sign\s+", re.I)
_ANSWER_KEY_MARKERS = ("ANSWER KEY", "Correct Answer", "CORRECT ANSWER",
                       "Answer Key", "SELF-SCORING", "Scoring Your")

_BOILERPLATE = {
    "Reading and Writing", "Math", "33 QUESTIONS", "27 QUESTIONS",
    "DIRECTIONS", "NOTES", "REFERENCE", "STOP", "CONTINUE",
    "No Test Material On This Page",
    "If you finish before time is called, you may check your work on that module only.",
    "You may NOT turn to any other module.",
    "Unauthorized copying or reuse of any part of this page is illegal.",
}


class SourceError(Exception):
    """单卷解析失败信号（答案键命中 / 模块结构异常等）。"""


def clean_text(s: str) -> str:
    """文本层伪影归一化（不含答案信息）。"""
    s = _STARTREF_RE.sub("", s)
    s = _ENDREF_RE.sub("", s)
    s = _PERCENT_RE.sub("%", s)
    s = _DOLLAR_RE.sub("$", s)
    return re.sub(r"\s+", " ", s).strip()


def _number_of(text: str) -> int | None:
    """从题号行/span 文本提取题号（1-60）。

    官方 PDF 文本层中，带学生作答格（student-produced response / 填空）的
    题号行会渲染装饰符，如 ``'. 1 ,'``、``'- 23 - - - -'``、``'. 2 , ________'``。
    本函数剥离全部非数字字符后取 1-2 位数字；纯装饰行（无数字）返回 None。
    """
    digits = re.sub(r"[^\d]", "", text)
    if not digits or len(digits) > 2:
        return None
    n = int(digits)
    return n if 1 <= n <= 60 else None


@dataclass
class Line:
    text: str
    y0: float
    x0: float
    x1: float
    y1: float
    page: int


@dataclass
class Anchor:
    n: int
    y: float
    x: float
    column: str          # 'L' | 'R' | 'W'
    bar: fitz.Rect
    page: int
    num_y: float


@dataclass
class Question:
    n: int
    section: str
    module: int
    anchor: Anchor
    lines: list[Line] = field(default_factory=list)
    skipped: str | None = None      # None=入库; 'figure'|'no_choices'|'seq_broken'
    text: str = ""
    choices: list[str] = field(default_factory=list)
    qtype: str | None = None        # 'grid_in' = 学生作答（无选项印刷）


@dataclass
class ParseStats:
    test_id: str
    section: str
    module: int
    pages: list[int]
    n_anchors: int
    n_kept: int
    n_skipped: int
    skip_reasons: dict[str, int]
    seq_ok: bool
    multi_page_questions: int
    choice_anomalies: int


@dataclass
class TestParseResult:
    test_id: str
    pages: int
    sha256: str
    bytes: int
    modules: list[ParseStats]
    questions: list[Question]

    def total(self) -> dict:
        anchors = kept = skipped = 0
        reasons: dict[str, int] = {}
        for m in self.modules:
            anchors += m.n_anchors
            kept += m.n_kept
            skipped += m.n_skipped
            for k, v in m.skip_reasons.items():
                reasons[k] = reasons.get(k, 0) + v
        return {"anchors": anchors, "kept": kept, "skipped": skipped,
                "reasons": reasons}


# ---------------------------------------------------------------------------
# 页面级提取
# ---------------------------------------------------------------------------

def _page_lines(page: fitz.Page, pi: int) -> list[Line]:
    """提取一行行文本（span 按 x 排序拼接），过滤页眉/页脚/分隔线/样板行。"""
    out: list[Line] = []
    d = page.get_text("dict")
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            spans = sorted(l["spans"], key=lambda s: s["bbox"][0])
            text = clean_text(" ".join(s["text"] for s in spans))
            if not text:
                continue
            bb = l["bbox"]
            if bb[1] < HEADER_Y or bb[3] > FOOTER_Y:
                continue                       # 页眉/页脚
            if _SEP_RE.fullmatch(text):
                continue                       # 点/虚线分隔行
            if text in _BOILERPLATE:
                continue
            out.append(Line(text=text, y0=bb[1], x0=bb[0], x1=bb[2],
                            y1=bb[3], page=pi))
    out.sort(key=lambda ln: (ln.y0, ln.x0))
    return out


def _is_grayish(fill: tuple) -> bool:
    return max(fill) - min(fill) < 0.06


def _page_anchors(page: fitz.Page, pi: int) -> list[Anchor]:
    """灰色题号条 + 左端纯数字 span → 题号锚点。"""
    bars: list[fitz.Rect] = []
    for dr in page.get_drawings():
        r = dr["rect"]
        f = dr.get("fill")
        if (f is not None and _is_grayish(f)
                and _BAR_H_MIN < r.height < _BAR_H_MAX and r.width > _BAR_W_MIN):
            bars.append(r)
    bars.sort(key=lambda r: (r.y0, r.x0))

    # 题号行：数字 span 可能被装饰符包围（'. 1 ,' / '- 23 - - - -'），
    # 逐 span 提取数字；bar 匹配用 span bbox（行 bbox 含答题格装饰会超宽/超高）。
    # 值结构：(数字, span bbox, 行 bbox)——行 bbox 用于 num_y（与 _parse_module
    # 的行级跳过检查对齐）。
    num_lines: dict[tuple[int, int], tuple[str, tuple, tuple]] = {}
    d = page.get_text("dict")
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            spans = sorted(l["spans"], key=lambda s: s["bbox"][0])
            hit_span = None
            hit_n: int | None = None
            for s in spans:
                n = _number_of(s["text"].strip()) if s["text"].strip() else None
                if n is not None:
                    hit_span, hit_n = s, n
                    break
            if hit_span is None or hit_n is None:
                continue
            lbb = l["bbox"]
            key = (round(lbb[0] / 0.5), round(lbb[1] / 0.5))
            num_lines[key] = (str(hit_n), hit_span["bbox"], lbb)

    anchors: list[Anchor] = []
    for r in bars:
        hit = None
        for (t, sbb, lbb) in num_lines.values():
            if (r.y0 - 3 <= sbb[1] <= r.y1 + 3
                    and r.x0 - 2 <= sbb[0] <= r.x0 + 13
                    and r.y0 - 3 <= sbb[3] <= r.y1 + 3):
                hit = (t, sbb, lbb)
                break
        if hit is None:
            continue
        t, _sbb, lbb = hit
        col = "W" if r.width > _BAR_W_FULL else ("L" if r.x0 + r.width / 2 < COL_X else "R")
        anchors.append(Anchor(n=int(t), y=r.y0, x=r.x0, column=col, bar=r,
                              page=pi, num_y=lbb[1]))
    anchors.sort(key=lambda a: (a.y, a.x))
    return anchors


def _fig_evidence(page: fitz.Page, region: fitz.Rect) -> bool:
    """region 内是否有图证据（位图或非装饰矢量）。"""
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.intersects(region):
            return True
    for dr in page.get_drawings():
        r = dr["rect"]
        if r.y0 < HEADER_Y or r.y1 > FOOTER_Y:
            continue
        if not r.intersects(region):
            continue
        f = dr.get("fill")
        items = dr["items"]
        # 装饰排除：题号条/表格行高亮（灰填充 h<15）
        if f is not None and _is_grayish(f) and r.height < 15:
            continue
        # 装饰排除：下划线/分式横线（无填充、直线、h<1.5、w<100）
        if f is None and len(items) <= 2 and r.height < 1.5 and r.width < 100:
            continue
        # 装饰排除：栏分隔竖线
        if r.width < 3 and r.height > 400:
            continue
        return True
    return False


# ---------------------------------------------------------------------------
# 模块检测与整卷解析
# ---------------------------------------------------------------------------

def _detect_modules(doc: fitz.Document) -> list[tuple[int, str | None]]:
    """返回 [(page_index, section or None)]，按阅读顺序；None 条目仅作边界。"""
    events: list[tuple[int, str | None]] = []
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text()
        has_dir = "DIRECTIONS" in text
        sec = None
        d = page.get_text("dict")
        for b in d["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                t = "".join(s["text"] for s in l["spans"]).strip()
                if t in ("Reading and Writing", "Math"):
                    bb = l["bbox"]
                    if bb[1] < 160 and 60 < bb[0] < 340:
                        sec = t
        if has_dir or sec:
            events.append((i, sec))
    return events


def _check_no_answer_key(doc: fitz.Document) -> None:
    for i in range(len(doc)):
        t = doc[i].get_text()
        if any(m in t for m in _ANSWER_KEY_MARKERS):
            raise SourceError(f"page {i} 疑似答案键标记，拒绝解析（合规红线）")


def _parse_module(doc: fitz.Document, start: int, end: int, section: str,
                  module_no: int) -> tuple[list[Question], ParseStats]:
    open_q: dict[str, Question | None] = {"L": None, "R": None}
    questions: list[Question] = []
    anchor_nums: list[int] = []
    for pi in range(start, min(end, len(doc))):
        page = doc[pi]
        anchors = _page_anchors(page, pi)
        lines = _page_lines(page, pi)
        left = [ln for ln in lines if ln.x1 < COL_X]
        right = [ln for ln in lines if ln.x0 >= COL_X]

        # 分栏锚点（全宽题注册进两栏，两栏共享同一 Question 对象）
        seq: dict[str, list[Anchor]] = {"L": [], "R": []}
        for a in anchors:
            if a.column == "W":
                seq["L"].append(a)
                seq["R"].append(a)
            else:
                seq[a.column].append(a)
        registry: dict[tuple[int, float, str], Question] = {}

        for col, col_lines in (("L", left), ("R", right)):
            i = 0
            for ln in col_lines:
                while i < len(seq[col]) and seq[col][i].num_y <= ln.y0 + 0.5:
                    a = seq[col][i]
                    key = (a.page, round(a.num_y, 1), a.column)
                    if key in registry:
                        if open_q[col] is not None and open_q[col] is not registry[key]:
                            questions.append(open_q[col])
                        open_q[col] = registry[key]
                    else:
                        if open_q[col] is not None:
                            questions.append(open_q[col])
                        open_q[col] = Question(n=a.n, section=section,
                                               module=module_no, anchor=a)
                        registry[key] = open_q[col]
                        anchor_nums.append(a.n)
                    i += 1
                # 跳过题号数字行本身（含 '. 1 ,' / '- 23 - - - -' 装饰形式）
                if (open_q[col] is not None
                        and _number_of(ln.text) == open_q[col].anchor.n
                        and abs(ln.y0 - open_q[col].anchor.num_y) < 2
                        and abs(ln.x0 - (open_q[col].anchor.x + 5.5)) < 9
                        and open_q[col].anchor.page == pi):
                    continue
                if open_q[col] is not None:
                    open_q[col].lines.append(ln)
            # 页末收尾：本栏剩余未开的锚点（如全宽题内容全在另一栏）
            while i < len(seq[col]):
                a = seq[col][i]
                key = (a.page, round(a.num_y, 1), a.column)
                if key in registry:
                    if open_q[col] is not None and open_q[col] is not registry[key]:
                        questions.append(open_q[col])
                    open_q[col] = registry[key]
                else:
                    if open_q[col] is not None:
                        questions.append(open_q[col])
                    open_q[col] = Question(n=a.n, section=section,
                                           module=module_no, anchor=a)
                    registry[key] = open_q[col]
                    anchor_nums.append(a.n)
                i += 1
    for col in ("L", "R"):
        if open_q[col] is not None:
            questions.append(open_q[col])

    questions.sort(key=lambda q: (q.anchor.page, q.anchor.y, q.anchor.x))
    # 去重（全宽题两栏同一对象被 append 两次）
    uniq: list[Question] = []
    seen: set[int] = set()
    for q in questions:
        if id(q) in seen:
            continue
        seen.add(id(q))
        uniq.append(q)
    questions = uniq

    # 序列校验：按开启顺序应为 1..N
    seq_ok = anchor_nums == list(range(1, len(anchor_nums) + 1))

    n_kept = n_skipped = multi = choice_anom = 0
    reasons: dict[str, int] = {}
    for q in questions:
        pages = {ln.page for ln in q.lines}
        if len(pages) > 1:
            multi += 1
        # 图依赖检测（题号条以下的图区 + 文本区整体）
        col_lines = [ln for ln in q.lines]
        if col_lines:
            x0 = min(ln.x0 for ln in col_lines) - 6
            x1 = max(ln.x1 for ln in col_lines) + 6
            y0 = min(q.anchor.y, min(ln.y0 for ln in col_lines))
            y1 = max(ln.y1 for ln in col_lines) + 4
            if q.anchor.column == "L":
                x1 = min(x1, COL_X)
            elif q.anchor.column == "R":
                x0 = max(x0, COL_X)
            region = fitz.Rect(x0, y0, x1, y1)
            pages = {ln.page for ln in col_lines}
            if any(_fig_evidence(doc[p], region) for p in pages):
                q.skipped = "figure"
        if q.skipped is None:
            q.text, q.choices = _split_choices(q)
            if not q.choices:
                # 线性卷数学题含无选项印刷的 student-produced response 题
                #（文本层/OCR 双确认无 A-D），以 choices=[] 入库并标 qtype。
                if q.section == "math" and q.text:
                    q.qtype = "grid_in"
                else:
                    q.skipped = "no_choices"
            elif len(q.choices) != 4 or not all(q.choices):
                choice_anom += 1
        if q.skipped:
            n_skipped += 1
            reasons[q.skipped] = reasons.get(q.skipped, 0) + 1
        else:
            n_kept += 1

    pages = list(range(start, min(end, len(doc))))
    stats = ParseStats(test_id="", section=section, module=module_no,
                       pages=pages, n_anchors=len(questions),
                       n_kept=n_kept, n_skipped=n_skipped, skip_reasons=reasons,
                       seq_ok=seq_ok, multi_page_questions=multi,
                       choice_anomalies=choice_anom)
    return questions, stats


def _split_choices(q: Question) -> tuple[str, list[str]]:
    """stem 与选项切分。

    支持两种选项印刷形式：
    - ``A) text``（常规四选一，续行并入当前选项）；
    - ``• text`` 项目符号列表（test 8 vocab 题的文本层渲染），仅当 stem
      已含题干提示语（_PROMPT_MARKERS）时才认作选项，避免把笔记题的
      • 笔记行误读为选项。
    """
    lines = sorted(q.lines, key=lambda ln: (ln.y0, ln.x0))
    stem: list[str] = []
    choices: list[str] = []
    cur = -1
    first_choice_x: float | None = None
    for ln in lines:
        m = _CHOICE_RE.fullmatch(ln.text)
        if m:
            letter = m.group(1)
            if cur == -1:
                first_choice_x = ln.x0
            # 新选项判定：字母序列推进（A→B→C→D）且 x 与首选项行一致
            if (cur == -1 or (ord(letter) == ord("A") + cur + 1
                              and first_choice_x is not None
                              and abs(ln.x0 - first_choice_x) < 6)):
                choices.append(m.group(2))
                cur += 1
                continue
        bm = _BULLET_CHOICE_RE.fullmatch(ln.text)
        if bm and (cur >= 0 or _has_prompt(stem)):
            # 项目符号选项：一旦选项区开启即视为新选项
            choices.append(bm.group(1))
            cur += 1
            continue
        if cur >= 0 and choices:
            choices[cur] = (choices[cur] + " " + ln.text).strip()
        else:
            stem.append(ln.text)
    return " ".join(stem), choices


def _has_prompt(stem_lines: list[str]) -> bool:
    """stem 是否已含题干提示语（用于项目符号选项的保守判定）。"""
    text = " ".join(stem_lines)
    return any(mk in text for mk in _PROMPT_MARKERS)


def parse_test_pdf(path: str | Path) -> TestParseResult:
    """解析单卷 PDF → 模块/题目/统计。"""
    path = Path(path)
    doc = fitz.open(path)
    try:
        _check_no_answer_key(doc)
        events = _detect_modules(doc)
        mods = [(pi, sec) for pi, sec in events if sec is not None]
        if len(mods) != 4:
            raise SourceError(f"模块数异常: {len(mods)}（期望 4）: {mods}")
        sections = [m[1] for m in mods]
        if sections != ["Reading and Writing", "Reading and Writing", "Math", "Math"]:
            raise SourceError(f"模块顺序异常: {sections}")
        all_stats: list[ParseStats] = []
        all_q: list[Question] = []
        for k, (pi, sec) in enumerate(mods):
            # 模块起始页即含题（DIRECTIONS 页下方直接开题），页区间含起始页
            end = mods[k + 1][0] if k + 1 < len(mods) else len(doc)
            section = "rw" if sec == "Reading and Writing" else "math"
            qs, stats = _parse_module(doc, pi, end, section, k % 2 + 1)
            stats.test_id = path.stem
            all_stats.append(stats)
            all_q.extend(qs)
        raw = path.read_bytes()
        return TestParseResult(
            test_id=path.stem, pages=len(doc),
            sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
            modules=all_stats, questions=all_q)
    finally:
        doc.close()


def parse_pdf_dir(raw_dir: str | Path = "data/raw/practice_tests") -> list[TestParseResult]:
    """批量解析目录下所有 sat-practice-test-*-digital.pdf。"""
    raw_dir = Path(raw_dir)
    out = []
    for f in sorted(raw_dir.glob("sat-practice-test-*-digital.pdf")):
        out.append(parse_test_pdf(f))
    return out


# ---------------------------------------------------------------------------
# 导入 JSON 与 manifest
# ---------------------------------------------------------------------------

def items_for_module(res: TestParseResult, stats: ParseStats) -> list[dict]:
    qs = [q for q in res.questions
          if q.section == stats.section and q.module == stats.module and q.skipped is None]
    out = []
    for q in qs:
        item = {"text": q.text, "choices": q.choices}
        if q.qtype:
            item["qtype"] = q.qtype
        out.append(item)
    return out


def write_import_json(res: TestParseResult, out_dir: str | Path = "data/imports/practice_tests") -> list[Path]:
    """每模块写一个 practice-{N}-{sec}-m{k}.json（导入器 schema）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = re.match(r"sat-practice-test-(\d+)-digital$", res.test_id)
    n = m.group(1) if m else res.test_id
    written: list[Path] = []
    for stats in res.modules:
        payload = {
            "test_id": res.test_id,
            "section": stats.section,
            "adaptive_context": f"module{stats.module}",
            "exam_date": None,
            "items": items_for_module(res, stats),
        }
        f = out_dir / f"practice-{n}-{stats.section}-m{stats.module}.json"
        import json as _json
        f.write_text(_json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        written.append(f)
    return written


def update_manifest(results: list[TestParseResult],
                    manifest_path: str | Path = "docs/practice_tests_manifest.json",
                    raw_dir: str | Path = "data/raw/practice_tests") -> Path:
    """更新资产清单（sha256/字节数/解析统计），提交进 docs/。"""
    import json as _json
    manifest_path = Path(manifest_path)
    base = f"https://satsuite.collegeboard.org/media/pdf/{{file}}"
    tests = []
    for res in results:
        entry = {
            "test": res.test_id,
            "url": base.format(file=res.test_id + ".pdf"),
            "file": f"data/raw/practice_tests/{res.test_id}.pdf",
            "sha256": res.sha256,
            "bytes": res.bytes,
            "pages": res.pages,
            "parsed_at": datetime.now().isoformat(timespec="seconds"),
            "modules": [
                {
                    "section": s.section, "module": s.module,
                    "pages": [p + 1 for p in s.pages],
                    "n_questions": s.n_anchors, "n_kept": s.n_kept,
                    "n_skipped": s.n_skipped, "skip_reasons": s.skip_reasons,
                    "seq_ok": s.seq_ok,
                    "multi_page_questions": s.multi_page_questions,
                    "choice_anomalies": s.choice_anomalies,
                }
                for s in res.modules
            ],
        }
        tests.append(entry)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_note": ("College Board 官方公开线性练习卷（satsuite.collegeboard.org），"
                        "PDF 不可变快照存 data/raw/practice_tests/；"
                        "不含答案键（评分在线上，本系统不抓取）。"),
        "tests": tests,
    }
    manifest_path.write_text(_json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return manifest_path
