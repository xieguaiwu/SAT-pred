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


# ---- L1 Math 规则（TAXONOMY §2/§3） ----
_MATH_DOMAIN_RULES: list[tuple[str, re.Pattern]] = [
    ("ALG", re.compile(r"(linear|slope|intercept|system of|inequalit)", re.I)),
    ("ADV", re.compile(
        r"(quadratic|parabola|vertex|zeros|polynomial|exponential|radical|sqrt|"
        r"equivalent expression|nonlinear|discriminant)", re.I)),
    ("PSDA", re.compile(
        r"(percent|ratio|proportion|probability|mean|median|standard deviation|"
        r"scatterplot|margin of error|sample|survey|data set|conditional)", re.I)),
    ("GEO", re.compile(
        r"(circle|triangle|angle|area|volume|radius|arc|sector|hypotenuse|"
        r"trigonometry|sin\(|cos\(|tan\(|parallel lines)", re.I)),
]

_MATH_SKILL_RULES: list[tuple[str, re.Pattern]] = [
    ("alg:systems-linear", re.compile(r"system of (equations|linear)", re.I)),
    ("alg:linear-functions", re.compile(r"(slope|y-intercept|x-intercept)", re.I)),
    ("alg:linear-inequalities", re.compile(r"(inequalit|>|<)", re.I)),
    ("alg:linear-eq-1var", re.compile(r"(value of x|solve for x)", re.I)),
    ("alg:linear-eq-2var", re.compile(r"(two variables|xy-plane.*line)", re.I)),
    ("adv:nonlinear-functions", re.compile(
        r"(vertex|parabola|zeros|maximum|minimum value|increasing|decreasing)", re.I)),
    ("adv:nonlinear-eq-1var", re.compile(r"(solve.*(quadratic|radical|sqrt)|roots of)", re.I)),
    ("adv:equivalent-expressions", re.compile(r"equivalent (expression|to)|factor|expand", re.I)),
    ("adv:systems-nonlinear", re.compile(r"(quadratic.*system|system.*quadratic)", re.I)),
    ("psda:percentages", re.compile(r"percent|discount|interest", re.I)),
    ("psda:ratios-proportions", re.compile(r"ratio|proportion|per hour|per gallon|units", re.I)),
    ("psda:one-var-data", re.compile(r"(mean|median|range|standard deviation|box ?plot|histogram)", re.I)),
    ("psda:two-var-data", re.compile(r"(scatterplot|line of best fit|correlation)", re.I)),
    ("psda:probability", re.compile(r"probability|flipped|randomly selected|chance", re.I)),
    ("psda:inference-margin-error", re.compile(r"margin of error|confidence interval|sample of", re.I)),
    ("psda:statistical-claims", re.compile(r"(observational study|experiment|causal|random assignment)", re.I)),
    ("geo:circles", re.compile(r"circle|radius|arc|sector|diameter", re.I)),
    ("geo:area-volume", re.compile(r"(area|volume|surface area)", re.I)),
    ("geo:right-triangle-trig", re.compile(r"(right triangle|hypotenuse|sin\(|cos\(|tan\()", re.I)),
    ("geo:lines-angles-triangles", re.compile(r"(triangle|angle|parallel lines|similar)", re.I)),
]

_MATH_TEMPLATE_RULES: list[tuple[str, re.Pattern]] = [
    ("tpl:linear-system-solution", re.compile(r"system of (equations|linear)", re.I)),
    ("tpl:linear-slope-intercept", re.compile(r"(slope|y ?= ?mx)", re.I)),
    ("tpl:linear-x-intercept", re.compile(r"x-intercept|crosses the x-axis", re.I)),
    ("tpl:quadratic-vertex-form", re.compile(r"vertex|\(x ?- ?h\)", re.I)),
    ("tpl:quadratic-factored-roots", re.compile(r"zeros|roots|x-intercepts.*quadratic", re.I)),
    ("tpl:quadratic-discriminant", re.compile(r"discriminant|how many (real )?solutions", re.I)),
    ("tpl:exp-growth-decay", re.compile(r"exponential|growth|decay|per year", re.I)),
    ("tpl:radical-eq-isolate", re.compile(r"sqrt|radical", re.I)),
    ("tpl:percent-change", re.compile(r"percent|discount", re.I)),
    ("tpl:ratio-proportion", re.compile(r"ratio|proportion", re.I)),
    ("tpl:mean-median", re.compile(r"mean|median", re.I)),
    ("tpl:probability-complement", re.compile(r"probability|flipped", re.I)),
    ("tpl:circle-equation-center", re.compile(r"circle.*(equation|center|radius)|\(x ?-|\^2 \+ \(y", re.I)),
    ("tpl:right-triangle-sohcahtoa", re.compile(r"right triangle|hypotenuse|sin\(|cos\(|tan\(", re.I)),
    ("tpl:area-volume-composite", re.compile(r"(area|volume)", re.I)),
]


def l1_classify_math(text: str) -> dict[str, str | None]:
    """Math 三维规则标注：domain + skill + template。未命中 → None。"""
    return {"domain": _longest_match(_MATH_DOMAIN_RULES, text),
            "skill": _longest_match(_MATH_SKILL_RULES, text),
            "template_id": _longest_match(_MATH_TEMPLATE_RULES, text)}
