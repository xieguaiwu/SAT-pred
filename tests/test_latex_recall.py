"""latex_recall.py 测试：三种格式解析、日期/技能提取、答案文件排除。"""
from __future__ import annotations

import pytest

from satpred.collector.latex_recall import (
    LatexRecallAdapter,
    _is_question_file,
    _match_date,
    _preprocess_format_a,
    _skill_from_name,
    detect_format,
    parse_gfm,
    preprocess,
)

FORMAT_A = r"""\documentclass[12pt,a4paper]{article}
\usepackage{xeCJK}
\newcommand{\blank}{\underline{\hspace*{4.5em}}}
\newcommand{\opt}[2]{\par\hangindent=2.4em\hangafter=1\noindent\textbf{#1.}\hspace{0.7em}#2\par\vspace{2pt}}
\newcommand{\qtitle}[1]{\needspace{4\baselineskip}\par\vspace{14pt}\noindent\textbf{\Large #1}\par\vspace{4pt}}
\newcommand{\answering}{\par\nopagebreak[4]\vspace{6pt}\noindent\rule{\linewidth}{0.5pt}}
\begin{document}
\begin{center}
  {\Large\bfseries 2025年6月 SAT Reading \& Writing --- 亚太A卷}\\
  {\large \textbf{Module 2：第10--27题}}
\end{center}
\qtitle{10}
To detect information about water flow, fish have sensors running from the snout tip.
Which finding, if true, would most directly support the hypothesis?
\opt{A}{The longnose gar has a much narrower head than the devil catfish.}
\opt{B}{The most sensitive sensors for both are very close to their snouts.}
\opt{C}{All sensors are equally sensitive for the devil catfish.}
\opt{D}{Sensors for the devil catfish are closer to the snout.}
\answering
\end{document}
"""

FORMAT_B = r"""\documentclass[10pt,a4paper]{article}
\usepackage{enumitem}
\begin{document}
\begin{center}
{\Large\bfseries June 2026 SAT Set 1 --- Reading Questions}
\end{center}
\section{Module 1}
\begin{enumerate}[label=\textbf{\arabic*.}]
\item In passenger vehicle maintenance guides, brake pad replacement appears to be \_\_\_\_. Which choice completes the text?
\begin{enumerate}[label=(\Alph*)]
    \item complimentary
    \item straightforward
    \item infrequent
    \item hazardous
\end{enumerate}
\item The following text is adapted from a book. On which road the woods might give way there was no deducing.
\begin{enumerate}[label=(\Alph*)]
    \item That long stretches of time intervened
    \item That the farms give the appearance of neglect
    \item That the farms aren't numerous
    \item That Agee is frustrated
\end{enumerate}
\end{enumerate}
\end{document}
"""

FORMAT_C = r"""\documentclass[10pt]{article}
\newenvironment{question}[2]{%
  \subsection*{\textcolor{headblue}{Question #1}\hfill ID: #2}
}{}
\newcommand{\prompt}{\itshape Which choice completes the text so that it conforms to the conventions of Standard English?\normalfont}
\newenvironment{choices}{%
  \begin{enumerate}[label=\Alph*., leftmargin=2.2em]
}{%
  \end{enumerate}
}
\newcommand{\blank}{\underline{\hspace{2.6cm}}}
\begin{document}
\begin{question}{1}{6f08641e}
  On April 5, 1977, Kitty Cone and 150 other activists entered a building. \blank until their demands were addressed.

  \prompt

  \begin{choices}
    \item pressure on lawmakers increased
    \item a sit-in protest staged by the activists increased pressure
    \item lawmakers came under increased pressure
    \item the activists increased pressure
  \end{choices}
\end{question}
\begin{question}{2}{1ee7b429}
  Bonnie Buratti \blank data about Saturn's rings.
  \begin{choices}
    \item studies
    \item studied
    \item was studying
    \item had studied
  \end{choices}
\end{question}
\end{document}
"""


class TestFormatDetection:
    def test_detect_a(self):
        assert detect_format(FORMAT_A) == "A"

    def test_detect_b(self):
        assert detect_format(FORMAT_B) == "B"

    def test_detect_c(self):
        assert detect_format(FORMAT_C) == "C"


class TestPreprocessA:
    def test_qtitle_to_section(self):
        out = _preprocess_format_a(FORMAT_A)
        assert "\\section*{Question 10}" in out
        assert "\\begin{enumerate}" in out
        assert "\\item A. The longnose gar" in out
        assert "\\item D. Sensors for the devil catfish" in out
        assert "\\end{enumerate}" in out


class TestDateExtraction:
    @pytest.mark.parametrize("text,expected", [
        ("0728hw/2025年6月第1套/2025.6-1_亚太A", "2025-06"),
        ("0817hw/2023March_questions.tex", "2023-03"),
        ("0821hw/SAT_2023-06_Set1_questions.tex", "2023-06"),
        ("0811hw/SAT26JUN_Reading_questions.tex", "2026-06"),
        ("0813hw/2026-06-02(finished)/26.6-2", "2026-06"),
        ("0819hw/2023June_Set2_questions.tex", "2023-06"),
    ])
    def test_dates(self, text, expected):
        d, p = _match_date(text)
        assert d == expected, text

    def test_no_date(self):
        assert _match_date("AI-practice/set2/Boundaries_Practice_1.tex") == (None, None)


class TestSkillExtraction:
    @pytest.mark.parametrize("name,expected", [
        ("Boundaries_Practice_1.tex", "boundaries"),
        ("WordInContext_questions.tex", "words-in-context"),
        ("CommandOfEvidence_Inference_Practice_1.tex", "command-of-evidence"),
        ("Transitions_Practice_1.tex", "transitions"),
        ("TextStructure_questions.tex", "text-structure"),
        ("SAT_2023-06_Set1_questions.tex", None),
    ])
    def test_skills(self, name, expected):
        assert _skill_from_name(name) == expected


class TestFileClassification:
    def test_exclude_answers(self):
        assert not _is_question_file(__import__("pathlib").Path("0815hw/grammar_answers.tex"))
        assert not _is_question_file(__import__("pathlib").Path("AI-practice/set1/FormStructureSense_Hard_Practice_1_Answers.tex"))
        assert not _is_question_file(__import__("pathlib").Path("0728hw/2025年6月第2套/2025.6-2_亚太B_标准答案与解析.tex"))

    def test_exclude_checklists(self):
        assert not _is_question_file(__import__("pathlib").Path("SAT_RW_Error_Checklist.tex"))

    def test_include_questions(self):
        assert _is_question_file(__import__("pathlib").Path("0811hw/SAT26JUN_Reading_questions.tex"))
        assert _is_question_file(__import__("pathlib").Path("0728hw/2025年6月第1套/2025.6-1_亚太A_M2_第10-27题_练习批注版.tex"))
        assert _is_question_file(__import__("pathlib").Path("AI-practice/set2/Boundaries_Practice_1.tex"))
        assert _is_question_file(__import__("pathlib").Path("0801hw/rebuild/questions.tex"))


class TestParseGfm:
    def test_format_b(self):
        pre = preprocess(FORMAT_B, "B")
        gfm = _parse_via_pandoc(pre)
        qs = parse_gfm(gfm)
        assert len(qs) == 2
        assert qs[0].options == ["complimentary", "straightforward", "infrequent", "hazardous"]
        assert "brake pad replacement" in qs[0].text
        assert "Module 1" in (qs[0].module or "")

    def test_format_c(self):
        pre = preprocess(FORMAT_C, "C")
        gfm = _parse_via_pandoc(pre)
        qs = parse_gfm(gfm)
        assert len(qs) == 2
        assert qs[0].question_id == "6f08641e"
        assert len(qs[0].options) == 4
        assert "Bonnie Buratti" in qs[1].text


def _parse_via_pandoc(tex: str) -> str:
    from satpred.collector.latex_recall import _pandoc_gfm
    return _pandoc_gfm(tex)


class TestAdapterFetch:
    def test_fetch_three_formats(self, tmp_path):
        # 构造三种格式的 fixture 目录
        (tmp_path / "0715hw").mkdir()
        (tmp_path / "0728hw" / "2025年6月第1套").mkdir(parents=True)
        (tmp_path / "AI-practice" / "set2").mkdir(parents=True)
        (tmp_path / "0801hw" / "rebuild").mkdir(parents=True)
        (tmp_path / "0715hw" / "25.5-4_answers.md").write_text("x", encoding="utf-8")
        (tmp_path / "0715hw" / "25.5-4_questions.tex").write_text(FORMAT_B, encoding="utf-8")
        (tmp_path / "0728hw" / "2025年6月第1套" / "2025.6-1_亚太A_练习批注版.tex").write_text(FORMAT_A, encoding="utf-8")
        (tmp_path / "AI-practice" / "set2" / "Boundaries_Practice_1.tex").write_text(FORMAT_B, encoding="utf-8")
        (tmp_path / "0801hw" / "rebuild" / "questions.tex").write_text(FORMAT_C, encoding="utf-8")
        (tmp_path / "SAT_RW_Error_Checklist.tex").write_text(FORMAT_B, encoding="utf-8")

        from pathlib import Path
        raw_dir = tmp_path / "raw"
        adapter = LatexRecallAdapter(root_dir=str(tmp_path),
                                     snapshot_dir=str(raw_dir / "latex_recall"))
        items = adapter.fetch("2025-01-01", raw_dir)

        dates = {it.exam_date_hint for it in items}
        assert "2025-06" in dates
        skills = {it.meta.get("skill") for it in items}
        assert "boundaries" in skills
        ids = {it.meta.get("question_id") for it in items}
        assert "6f08641e" in ids
        # 快照已复制
        snaps = list((raw_dir / "latex_recall").glob("*.tex"))
        assert len(snaps) == 4
        # 全部是 rw 且 recall
        assert all(it.section_hint == "rw" for it in items)
        assert all(it.meta["source_type"] == "recall" for it in items)

    def test_missing_root(self, tmp_path):
        from satpred.collector.base import SourceError
        from pathlib import Path
        adapter = LatexRecallAdapter(root_dir=str(tmp_path / "nope"),
                                     snapshot_dir=str(tmp_path / "raw" / "latex_recall"))
        with pytest.raises(SourceError):
            adapter.fetch("2025-01-01", tmp_path / "raw")
