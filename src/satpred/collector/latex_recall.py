"""LaTeX 真题回忆语料导入器（recall 源）。

数据来源：用户目录 ~/高一/英语/SAT/ 下已转录的 SAT Reading & Writing 题目
（.tex 文件），包括三种格式家族：

- A 练习批注版：自定义宏 \\qtitle{N} / \\opt{X}{...} / \\answering（0728hw 等）
- B 标准 enumerate：\\section{Module N} + 顶层 \\item 题干 + 嵌套选项列表
  （0811hw / 0817hw / 0819hw / 0820hw / 0821hw / 0815hw / AI-practice）
- C question 环境：\\begin{question}{N}{ID} + \\begin{choices}（0801hw / 0804hw）

解析策略：预处理自定义宏 → pandoc(latex→gfm) → 行状态机提取题干/选项。
合规红线：不导入答案与解析文件（*_answers.tex / *_Answers.tex /
*答案与解析*.tex）；不存储答案键。
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .base import RawQuestion, SourceError

# ---------------------------------------------------------------------------
# 文件名分类
# ---------------------------------------------------------------------------

ANSWER_PATTERNS = (
    "answer", "answers", "_Answers", "答案与解析", "答案", "解析",
    "ans_", "_ans", "answer_key",
)
NON_QUESTION_PATTERNS = (
    "Error_Checklist", "Vocab_Mnemonics", "Checklist", "Mnemonics",
)

# 文件名 → 技能标签（标注先验）
SKILL_HINTS = {
    "WordInContext": "words-in-context",
    "TextStructure": "text-structure",
    "Boundaries": "boundaries",
    "Transitions": "transitions",
    "CommandOfEvidence": "command-of-evidence",
    "FormStructureSense": "form-structure-sense",
    "CentralIdeas": "central-ideas",
    "Inferences": "inferences",
    "FourParts": "central-ideas",
    "ThreeParts": "central-ideas",
    "TwoTests": "",
    "CoE": "command-of-evidence",
}

# 文件名/目录名 → (exam_date, date_precision)
DATE_PATTERNS = [
    # 2023-06 / 2023-12 / 2026-06 等 ISO 风格
    (re.compile(r"(20\d{2})-(\d{2})"), "%Y-%m"),
    # 2023March / 2023June / 26JUN
    (re.compile(r"(20\d{2})(March|June|April|May|July|August|September|October|November|December|Jan|Feb)", re.I), "%Y-%b"),
    (re.compile(r"(?:20)?(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"), "%y-%b"),
    # 2025.6-1 / 2025.6-2 / 2025.6-1_亚太A
    (re.compile(r"(20\d{2})\.(\d{1,2})"), "%Y-%m"),
    # 2025年6月 / 2023年12月 / 25年5月
    (re.compile(r"(?:20)?(\d{2})年(\d{1,2})月"), "%y-%m"),
    # 2023-06 Set1 / June 2023
    (re.compile(r"(June|March|April|May|July|August|September|October|November|December|January|February) (20\d{2})", re.I), "%b %Y"),
]


def _match_date(text: str) -> tuple[str | None, str | None]:
    """从路径/文件名提取考试日期，返回 (date_str, precision)。"""
    for pat, fmt in DATE_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        if fmt == "%Y-%m":
            y, mo = m.group(1), m.group(2)
            if not (1 <= int(mo) <= 12):
                continue
            try:
                return datetime(int(y), int(mo), 1).strftime("%Y-%m"), "month"
            except ValueError:
                continue
        if fmt == "%Y-%b":
            try:
                return datetime(int(m.group(1)),
                                _MONTHS[m.group(2).lower()], 1).strftime("%Y-%m"), "month"
            except KeyError:
                continue
        if fmt == "%y-%m":
            y, mo = m.group(1), m.group(2)
            year = 2000 + int(y) if int(y) <= 40 else 1900 + int(y)
            try:
                return datetime(year, int(mo), 1).strftime("%Y-%m"), "month"
            except ValueError:
                continue
        if fmt == "%y-%b":
            try:
                return datetime(2000 + int(m.group(1)),
                                _MONTHS[m.group(2).lower()], 1).strftime("%Y-%m"), "month"
            except KeyError:
                continue
        if fmt == "%b %Y":
            try:
                return datetime(int(m.group(2)),
                                _MONTHS[m.group(1).lower()], 1).strftime("%Y-%m"), "month"
            except KeyError:
                continue
    return None, None


_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _skill_from_name(name: str) -> str | None:
    for key, val in SKILL_HINTS.items():
        if key in name:
            return val
    return None


def _is_question_file(path: Path) -> bool:
    """练习版/questions 文件（排除答案、清单类）。"""
    name = path.name
    if any(p in name for p in NON_QUESTION_PATTERNS):
        return False
    if any(p in name for p in ANSWER_PATTERNS):
        return False
    if not name.endswith(".tex"):
        return False
    if any(k in name for k in ("questions", "练习批注版", "_question", "Practice")):
        return True
    # AI-practice 等目录下 *_Practice_*.tex
    if "AI-practice" in str(path) and "Practice" in name:
        return True
    return False


# ---------------------------------------------------------------------------
# 预处理：把三种格式统一成 pandoc 可解析的 enumerate 形式
# ---------------------------------------------------------------------------

def _preprocess_format_a(body: str) -> str:
    """格式 A（\\qtitle / \\opt / \\answering）→ enumerate 形式。"""
    out: list[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("%"):
            continue
        m = re.match(r"\\qtitle\{(.*?)\}", s)
        if m:
            out.append(f"\\section*{{Question {m.group(1)}}}")
            continue
        if s == r"\answering" or s.startswith(r"\noteline"):
            out.append("")
            continue
        m = re.match(r"\\opt\{([A-Za-z])\}\{(.*)\}\s*$", s)
        if m:
            out.append(f"  \\item {m.group(1)}. {m.group(2)}")
            continue
        out.append(s)
    # 把连续 \\item 包进 choices enumerate：按 \\section* 分段
    res: list[str] = []
    in_choices = False
    for ln in out:
        if ln.strip().startswith("\\item"):
            if not in_choices:
                res.append("\\begin{enumerate}[label=\\Alph*.]")
                in_choices = True
            res.append(ln)
        else:
            if in_choices and ln.strip():
                res.append("\\end{enumerate}")
                in_choices = False
            res.append(ln)
    if in_choices:
        res.append("\\end{enumerate}")
    return "\n".join(res)


def _preprocess_format_c(body: str) -> str:
    """格式 C（\\begin{question}{N}{ID} + \\begin{choices}）→ enumerate。"""
    out: list[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        # 定义行原样保留（避免替换 \newcommand{\prompt} 等定义参数）
        if s.startswith((r"\newcommand", r"\renewcommand",
                         r"\newenvironment", r"\renewenvironment", r"\def")):
            out.append(s)
            continue
        m = re.match(r"\\begin\{question\}\{(\d+)\}\{([0-9a-fA-F]+)\}", s)
        if m:
            out.append(f"\\section*{{Question {m.group(1)} (ID: {m.group(2)})}}")
            continue
        if s == r"\end{question}":
            out.append("")
            continue
        if s.startswith(r"\begin{choices}"):
            out.append("\\begin{enumerate}[label=\\Alph*.]")
            continue
        if s == r"\end{choices}":
            out.append("\\end{enumerate}")
            continue
        s = s.replace(r"\blank", "_____").replace(r"\prompt",
                       "Which choice completes the text so that it conforms "
                       "to the conventions of Standard English?")
        m = re.match(r"\\difficulty\{([^}]*)\}", s)
        if m:
            out.append(f"(Difficulty: {m.group(1)})")
            continue
        out.append(s)
    return "\n".join(out)


def _generic_repair(tex: str) -> str:
    """通用 LaTeX 修复（所有格式先过一遍）：空下划线/rule 类 → 纯文本。

    逐行处理并跳过宏定义行，避免把 \newcommand{\blank} 等定义参数替换掉。
    """
    out: list[str] = []
    for ln in tex.splitlines():
        s = ln
        if not s.strip().startswith((r"\newcommand", r"\renewcommand",
                                     r"\newenvironment", r"\renewenvironment",
                                     r"\def")):
            # \uline{\rule{2.2cm}{0.4pt}} / \rule{...}{...} 填空下划线
            s = re.sub(r"\\uline\{\\rule\{[^}]*\}\{[^}]*\}\}", "_____", s)
            s = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", "_____", s)
            # \uline{...} → 内容
            s = re.sub(r"\\uline\{([^{}]*)\}", r"\1", s)
            # \blank 使用处
            s = re.sub(r"\\blank", "_____", s)
            # \_ 转义下划线
            s = re.sub(r"\\_", "_", s)
        out.append(s)
    return "\n".join(out)


def preprocess(tex: str, fmt: str) -> str:
    tex = _generic_repair(tex)
    if fmt == "A":
        return _preprocess_format_a(tex)
    if fmt == "C":
        return _preprocess_format_c(tex)
    return tex


def detect_format(tex: str) -> str:
    if "\\qtitle" in tex:
        return "A"
    if "\\begin{question}" in tex or "\\begin{choices}" in tex:
        return "C"
    return "B"


# ---------------------------------------------------------------------------
# pandoc 转换 + gfm 解析
# ---------------------------------------------------------------------------

@dataclass
class ParsedQuestion:
    number: str
    text: str
    options: list[str] = field(default_factory=list)
    module: str | None = None
    question_id: str | None = None


def _pandoc_gfm(tex: str) -> str:
    """pandoc latex→gfm；失败抛 SourceError。"""
    try:
        p = subprocess.run(
            ["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none"],
            input=tex, capture_output=True, text=True, timeout=60,
        )
    except FileNotFoundError as e:
        raise SourceError("pandoc 未安装（需要 pandoc 解析 .tex）") from e
    except subprocess.TimeoutExpired as e:
        raise SourceError("pandoc 超时") from e
    if p.returncode != 0:
        raise SourceError(f"pandoc 失败: {p.stderr[:300]}")
    return p.stdout


def _clean_line(s: str) -> str:
    s = s.strip()
    # pandoc 输出的悬挂缩进残留（=2.4em**A.**...）→ 选项前缀
    s = re.sub(r"^=?\d+(?:\.\d+)?em\*\*([A-Za-z])\.\*\*", r"\1. ", s)
    # 项目符号残留
    s = re.sub(r"^[-*]\s+", "", s)
    # 下划线强调 → 原文填空
    s = s.replace("<u>", "").replace("</u>", "").replace("_____", " _____ ")
    # markdown 加粗/斜体 → 纯文本
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    return s.strip()


def parse_gfm(gfm: str) -> list[ParsedQuestion]:
    """解析 pandoc gfm 输出。

    两种结构：
    - 格式 B：顶层数字列表项 = 题干，嵌套缩进列表 = 选项
    - 格式 A/C：`# Question N` 标题后，顶层数字列表项或 `X. ` 行 = 选项
      （直到下一个 Question 标题 / 模块标题）
    """
    questions: list[ParsedQuestion] = []
    cur: ParsedQuestion | None = None
    cur_buf: list[str] = []
    in_options = False
    opt_buf: list[str] = []
    module: str | None = None
    after_qheading = False  # 刚经过 Question 标题 → 顶层数字项视为选项

    def flush_q() -> None:
        nonlocal cur, cur_buf, in_options, opt_buf, after_qheading
        if cur is not None:
            txt = "\n".join(l for l in cur_buf if l.strip())
            if txt:
                cur.text = txt
            cur.options = [_clean_line(o) for o in opt_buf if _clean_line(o)]
            if cur.options or cur.text:
                questions.append(cur)
        cur = None
        cur_buf = []
        in_options = False
        opt_buf = []
        after_qheading = False

    for raw in gfm.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        # 格式 A/C 的 Question 标题（必须先于通用标题检查）
        m = re.match(r"^#+\s+Question\s+(\d+)(?:\s*\(ID:\s*([0-9a-fA-F]+)\))?$", stripped)
        if m:
            flush_q()
            cur = ParsedQuestion(number=m.group(1), text="", module=module,
                                 question_id=m.group(2))
            after_qheading = True
            continue
        # 模块/节标题
        m = re.match(r"^#+\s+(.*)$", stripped)
        if m:
            if re.search(r"[Mm]odule", stripped):
                module = _clean_line(m.group(1))
            flush_q()
            continue
        # Question 标题之后：顶层数字项 = 选项（格式 C）
        if after_qheading:
            m = re.match(r"^(\d+)\.\s+(.*)$", line)
            if m:
                in_options = True
                opt_buf.append(m.group(2))
                continue
            m = re.match(r"^[A-Za-z]\.\s+(.*)$", stripped)
            if m and (in_options or cur is not None and not cur.text):
                in_options = True
                opt_buf.append(m.group(1))
                continue
            # 普通段落 → 题干
            cur_buf.append(_clean_line(line))
            continue
        # 顶层数字列表项 = 题干（格式 B）
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m and not line.startswith((" ", "\t")):
            flush_q()
            cur = ParsedQuestion(number=m.group(1), text=_clean_line(m.group(2)),
                                 module=module)
            continue
        # 缩进数字列表项 = 选项（格式 B 嵌套列表）
        m = re.match(r"^\s{2,}(\d+)\.\s+(.*)$", line)
        if m and cur is not None:
            in_options = True
            opt_buf.append(m.group(2))
            continue
        # 缩进段落（passage 引用）→ 追加到题干
        if line.startswith((" ", "\t")) and cur is not None and not in_options:
            cur_buf.append(_clean_line(line))
            continue
        # 普通段落
        if cur is not None:
            cur_buf.append(_clean_line(line))
    flush_q()
    return questions


# ---------------------------------------------------------------------------
# SourceAdapter
# ---------------------------------------------------------------------------

class LatexRecallAdapter:
    """扫描根目录下 .tex 题目文件 → RawQuestion 流。"""

    name = "latex-recall"

    def __init__(self, root_dir: str = "~/高一/英语/SAT",
                 snapshot_dir: str = "data/raw/latex_recall"):
        self.root_dir = Path(root_dir).expanduser()
        self.snapshot_dir = Path(snapshot_dir)

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not self.root_dir.is_dir():
            raise SourceError(f"LaTeX 语料目录不存在: {self.root_dir}")
        snap = raw_dir / self.snapshot_dir.name
        snap.mkdir(parents=True, exist_ok=True)
        files = [p for p in self.root_dir.rglob("*.tex")
                 if ".pi-subagents" not in str(p) and _is_question_file(p)]
        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        n_err = 0
        for path in sorted(files):
            try:
                tex = path.read_text(encoding="utf-8", errors="replace")
                fmt = detect_format(tex)
                pre = preprocess(tex, fmt)
                gfm = _pandoc_gfm(pre)
                qs = parse_gfm(gfm)
            except SourceError as e:
                n_err += 1
                continue  # 单文件失败不阻断
            except Exception as e:  # noqa: BLE001
                n_err += 1
                continue
            if not qs:
                continue
            # 快照
            snap_path = snap / (path.parent.name + "__" + path.stem + ".tex")
            try:
                shutil.copy2(path, snap_path)
            except OSError:
                pass
            rel = str(path.relative_to(self.root_dir))
            date_hint, precision = _match_date(rel)
            skill = _skill_from_name(path.name) or _skill_from_name(str(path))
            for q in qs:
                if not q.text and not q.options:
                    continue
                meta = {
                    "source_type": "recall",
                    "recall_quality": "human-transcribed",
                    "date_precision": precision or "unknown",
                    "skill": skill,
                    "qtype": None,
                    "latex_format": fmt,
                    "question_id": q.question_id,
                }
                if q.module:
                    meta["adaptive_context"] = q.module
                out.append(RawQuestion(
                    source=self.name,
                    source_url=f"file://{path}",
                    fetched_at=fetched_at,
                    raw_text=q.text,
                    raw_html_path=None,
                    exam_date_hint=date_hint,
                    section_hint="rw",
                    meta=meta,
                ))
        if not out and n_err:
            raise SourceError(f"LaTeX 解析全部失败（{n_err} 个文件）")
        return out
