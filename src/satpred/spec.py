"""College Board 官方测试规格常数（B5 基线数据源）。

数值以 CB 官网当期规格为准（EVALUATION §5）；spec_as_of 记录取值日期。
域级分布是设计常数：只引用、不预测（DESIGN_DECISIONS D-12）。
"""
from __future__ import annotations

SPEC_AS_OF = "2026-08"

RW_DOMAINS = ["II", "CS", "EI", "SEC"]
MATH_DOMAINS = ["ALG", "ADV", "PSDA", "GEO"]

RW_SPEC: dict[str, float] = {"II": 0.26, "CS": 0.28, "EI": 0.20, "SEC": 0.26}
MATH_SPEC: dict[str, float] = {"ALG": 0.35, "ADV": 0.35, "PSDA": 0.15, "GEO": 0.15}

RW_DOMAIN_LABELS = {
    "II": "Information & Ideas",
    "CS": "Craft & Structure",
    "EI": "Expression of Ideas",
    "SEC": "Standard English Conventions",
}
MATH_DOMAIN_LABELS = {
    "ALG": "Algebra",
    "ADV": "Advanced Math",
    "PSDA": "Problem-Solving & Data Analysis",
    "GEO": "Geometry & Trigonometry",
}


def domains_for(section: str) -> list[str]:
    if section == "rw":
        return list(RW_DOMAINS)
    if section == "math":
        return list(MATH_DOMAINS)
    raise ValueError(f"unknown section: {section!r} (expected 'rw' or 'math')")


def spec_for(section: str) -> dict[str, float]:
    if section == "rw":
        return dict(RW_SPEC)
    if section == "math":
        return dict(MATH_SPEC)
    raise ValueError(f"unknown section: {section!r} (expected 'rw' or 'math')")
