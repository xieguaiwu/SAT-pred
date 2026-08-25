"""三级标注流水线（MODEL_MECHANISM §2.3 思路移植；SAT taxonomy 见 docs/TAXONOMY.md）。

L1 规则 → L2 统计（WordNB/CharNgramNB）→ L3 LLM（可选）。
逐级降级：L3 失败→L2；L2 未训练（<30 题）→L1；全不中→fallback。
官方标签行（annotated_by='official'）跳过标注。
"""
from __future__ import annotations

import re

# ---- L1 RW 域规则（TAXONOMY §1 关键词） ----
_RW_DOMAIN_RULES: list[tuple[str, re.Pattern]] = [
    ("II", re.compile(
        r"(main idea|central claim|best supported|according to the (text|graph|table|data)"
        r"|can most reasonably be (inferred|drawn)|evidence|which choice best supports"
        r"|most likely) ", re.I)),
    ("CS", re.compile(
        r"(as used in the text|most nearly means|main purpose|function of the underlined"
        r"|text structure|text 1 and text 2|both texts|responds to text|would (agree|disagree))", re.I)),
    ("EI", re.compile(
        r"(which (choice|transition) (best|most effectively)|rhetorical synthesis"
        r"|the student wants to|notes about|bullet|synthesize the (information|notes))", re.I)),
    ("SEC", re.compile(
        r"(conventions of standard english|standard english conventions"
        r"|subject-verb agreement|punctuation|parallelism|semicolon|comma splice"
        r"|grammatically)", re.I)),
]

_RW_QTYPE_RULES: list[tuple[str, re.Pattern]] = [
    ("grammar-boundaries", re.compile(
        r"(punctuation|semicolon|comma splice|run-on|sentence fragment|colon"
        r"|conventions of standard english)", re.I)),
    ("grammar-sense", re.compile(
        r"(subject-verb agreement|pronoun|parallel|tense|verb form|agreement)", re.I)),
    ("transition", re.compile(r"\btransition\b|however|therefore|moreover|meanwhile", re.I)),
    ("rhetorical-synthesis", re.compile(
        r"(rhetorical synthesis|the student wants to|notes about|bullet|synthesize the (information|notes))", re.I)),
    ("vocab-in-context", re.compile(
        r"(as used in the text|most nearly means)", re.I)),
    ("cross-text", re.compile(
        r"(text 1 and text 2|both texts|responds to text|would (agree|disagree))", re.I)),
    ("purpose", re.compile(r"(main purpose|function of the underlined)", re.I)),
    ("evidence", re.compile(
        r"(which choice best supports|evidence|according to the (graph|table|data))", re.I)),
    ("inference", re.compile(
        r"(can most reasonably be inferred|suggests|implies)", re.I)),
    ("main-idea", re.compile(r"(main idea|central claim|best describes)", re.I)),
]


def _longest_match(rules: list[tuple[str, re.Pattern]], text: str) -> str | None:
    best, best_len = None, 0
    for key, pat in rules:
        m = pat.search(text)
        if m and len(m.group(0)) > best_len:
            best, best_len = key, len(m.group(0))
    return best


def l1_classify_rw(text: str) -> dict[str, str | None]:
    """RW 双维规则标注：domain + qtype。未命中 → None。"""
    return {"domain": _longest_match(_RW_DOMAIN_RULES, text),
            "qtype": _longest_match(_RW_QTYPE_RULES, text)}
