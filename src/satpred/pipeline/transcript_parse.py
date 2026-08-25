"""扫描卷转录文本解析器（raw_{book}.json → 结构化题目）。

移植自实战验证的 sat_parse_transcript.py（2026-08-19，260 题 0 差异），
扩展兼容两种模型输出格式：
- ``Q1: ... OPTIONS:`` （旧 glm-4.5v 链实际输出）
- ``QUESTION1: ... OPTIONS1:`` （本 PROMPT 显式要求的编号格式）

输入格式：{"{book}_{pdf_page}" | "{page}": text}
text 为转录原文，含 HEADER/PASSAGE[n]/QUESTION[n]/OPTIONS[n]/TABLE/FOOTER/COUNT 标记。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class TranscriptQuestion:
    page: int
    module: str | None
    qnum_page: int
    stem: str
    options: list[list[str]] = field(default_factory=list)  # [[letter, text], ...]
    passage: str | None = None
    table: str | None = None
    footer: str | None = None


_Q_RE = re.compile(r"^(?:Q|QUESTION)(\d*):\s*(.*)$")
_OPT_RE = re.compile(r"^([A-D])\)\s*(.*)$")
_OPTS_HEADER_RE = re.compile(r"^OPTIONS(\d*)?:\s*$")
_PASSAGE_RE = re.compile(r"^PASSAGE(\d*):\s*(.*)$")
_MARKER_RE = re.compile(r"^(TABLE|FOOTER|PAGE|HEADER):")


def _flush_q(cur_q, qs, cur_pnum, pending_tbl):
    if cur_q is None:
        return pending_tbl, None
    stem, opts, tbl = cur_q["stem"], cur_q["opts"], cur_q["tbl"]
    if pending_tbl and not tbl:
        tbl = pending_tbl
    qs.append((cur_q["qnum"], "\n".join(stem).strip(), opts, cur_q["pass_used"], tbl))
    return "", None


def parse_page(text: str, page: int) -> list[TranscriptQuestion]:
    lines = text.split("\n")
    header = ""
    footer = ""
    passages: list[str] = []
    qs: list[tuple] = []

    # 页眉页脚
    for ln in lines:
        m = re.match(r"HEADER:\s*(.*)", ln)
        if m:
            header = m.group(1).strip()
        m = re.match(r"FOOTER:\s*(.*)", ln)
        if m:
            footer = m.group(1).strip()

    cur_pnum: int | None = None
    cur_pbuf: list[str] = []
    pending_tbl = ""
    cur_q: dict | None = None
    in_opts = False

    def flush_passage():
        nonlocal cur_pnum, cur_pbuf
        if cur_pnum is not None:
            passages.append("\n".join(cur_pbuf).strip())
        cur_pnum = None
        cur_pbuf = []

    def flush_q():
        nonlocal cur_q, in_opts, pending_tbl
        if cur_q is not None:
            qs.append((cur_q["qnum"], "\n".join(cur_q["stem"]).strip(),
                       list(cur_q["opts"]), cur_q["pass_used"], cur_q["tbl"]))
            cur_q = None
        in_opts = False
        pending_tbl = ""

    for raw_ln in lines:
        ln = raw_ln.rstrip()
        if not ln.strip():
            continue

        # PASSAGE 块开始
        m = _PASSAGE_RE.match(ln)
        if m:
            flush_passage()
            flush_q()
            cur_pnum = len(passages)
            if m.group(2).strip():
                cur_pbuf.append(m.group(2))
            continue

        # QUESTION / Q 开始（兼容 QUESTION1: 与 Q1:）
        m = _Q_RE.match(ln)
        if m:
            flush_q()
            num = int(m.group(1)) if m.group(1) else len(qs) + 1
            cur_q = {"qnum": num, "stem": [m.group(2)], "opts": [],
                     "pass_used": cur_pnum, "tbl": ""}
            in_opts = False
            continue

        # OPTIONS 头（兼容 OPTIONS: 与 OPTIONS1:）
        if _OPTS_HEADER_RE.match(ln) and cur_q is not None:
            in_opts = True
            continue

        if in_opts and cur_q is not None:
            m2 = _OPT_RE.match(ln)
            if m2:
                cur_q["opts"].append([m2.group(1), m2.group(2).strip()])
                continue
            if _MARKER_RE.match(ln) or _PASSAGE_RE.match(ln):
                if ln.startswith("TABLE:"):
                    tbl = ln.split(":", 1)[1].strip()
                    if tbl.upper() != "NONE":
                        cur_q["tbl"] = tbl
                flush_q()
                continue
            # 选项折行续接
            if cur_q["opts"]:
                cur_q["opts"][-1][1] += " " + ln.strip()
                continue
            # OPTIONS 头后无选项先来了正文（异常）→ 当题干
            cur_q["stem"].append(ln.strip())
            continue

        # passage 内续行
        if cur_pnum is not None:
            if _MARKER_RE.match(ln):
                if ln.startswith("TABLE:"):
                    tbl = ln.split(":", 1)[1].strip()
                    if tbl.upper() != "NONE":
                        if cur_q is not None:
                            cur_q["tbl"] = tbl
                        elif qs:
                            last = list(qs[-1])
                            last[4] = tbl
                            qs[-1] = tuple(last)
                        else:
                            pending_tbl = tbl
                flush_q()
                flush_passage()
                continue
            cur_pbuf.append(ln)
            continue

        # 题干续行
        if cur_q is not None and not in_opts and ln.strip() \
                and not _MARKER_RE.match(ln) and not _PASSAGE_RE.match(ln):
            cur_q["stem"].append(ln)
            continue

        if ln.startswith("TABLE:"):
            tbl = ln.split(":", 1)[1].strip()
            if tbl.upper() != "NONE":
                if cur_q is not None:
                    cur_q["tbl"] = tbl
                elif qs:
                    last = list(qs[-1])
                    last[4] = tbl
                    qs[-1] = tuple(last)
                else:
                    pending_tbl = tbl
            flush_q()
            flush_passage()
            continue
        if ln.startswith("FOOTER:") or ln.startswith("PAGE:"):
            flush_q()
            continue

    flush_passage()
    flush_q()

    out: list[TranscriptQuestion] = []
    for qnum, stem, opts, pnum, tbl in qs:
        psg = passages[pnum] if pnum is not None and pnum < len(passages) else None
        if psg and psg.strip().upper() == "NONE":
            psg = None
        for o in opts:
            o[1] = re.sub(r"\s*TABLE:\s*NONE\s*$", "", o[1])
            o[1] = re.sub(r"\s*FOOTER:\s*[^\n]*$", "", o[1]).strip()
        out.append(TranscriptQuestion(
            page=page, module=header or None, qnum_page=qnum,
            stem=stem, options=opts, passage=psg,
            table=tbl or None, footer=footer or None))
    return out


def parse_raw_book(raw: dict) -> list[TranscriptQuestion]:
    """解析整本 raw json。键支持 '{page}' 或 '{book}_{page}'。"""
    all_q: list[TranscriptQuestion] = []
    pages = []
    for k in raw.keys():
        tail = k.rsplit("_", 1)[-1]
        if tail.isdigit():
            pages.append((int(tail), k))
    for pg, key in sorted(pages):
        txt = raw[key]
        if isinstance(txt, dict):
            txt = txt.get("text", "")
        all_q.extend(parse_page(txt, pg))
    return all_q


def dedup_questions(qs: list[TranscriptQuestion]) -> list[TranscriptQuestion]:
    """页内完全重复题去重（幻觉回声）：同题干+同选项组只留一个。

    同题干不同选项是真双题页，不删。
    """
    seen: set = set()
    out = []
    for q in qs:
        sig = (q.stem.strip().lower(),
               tuple((o[0], o[1].strip().lower()) for o in q.options))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(q)
    return out
