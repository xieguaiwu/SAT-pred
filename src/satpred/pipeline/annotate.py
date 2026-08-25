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


# ---- L2 统计层 ----
class WordNB:
    """词袋朴素贝叶斯（RW 用）。训练集只含预测时点之前的数据（调用方保证，防泄漏）。"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.word_prob: dict[str, dict[str, float]] = {}

    def fit(self, texts: list[str], labels: list[str]) -> "WordNB":
        import math
        self.classes = sorted(set(labels))
        n = len(texts)
        self.prior = {c: (sum(1 for l in labels if l == c) + 0.1) / (n + 0.1 * len(self.classes))
                      for c in self.classes}
        counts: dict[str, dict[str, int]] = {c: {} for c in self.classes}
        vocab: set[str] = set()
        for text, label in zip(texts, labels):
            for w in set(self._tokens(text)):
                counts[label][w] = counts[label].get(w, 0) + 1
                vocab.add(w)
        v = max(len(vocab), 1)
        self.word_prob = {
            c: {w: (counts[c].get(w, 0) + self.alpha) / (sum(counts[c].values()) + self.alpha * v)
                for w in vocab}
            for c in self.classes}
        return self

    def predict(self, text: str) -> str:
        import math
        best, best_score = None, -math.inf
        for c in self.classes:
            s = math.log(self.prior[c])
            for w in set(self._tokens(text)):
                p = self.word_prob[c].get(w)
                if p is None:
                    p = self.alpha / (self.alpha * (len(self.word_prob[c]) + 1) + self.alpha)
                s += math.log(max(p, 1e-12))
            if s > best_score:
                best, best_score = c, s
        return best or self.classes[0]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z']{2,}", text.lower())


class CharNgramNB:
    """字符 n-gram 朴素贝叶斯（Math 用；公式无空格分词，DESIGN_DECISIONS D-11）。"""

    def __init__(self, n_range: tuple[int, int] = (3, 5), alpha: float = 1.0):
        self.n_range = n_range
        self.alpha = alpha
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.gram_prob: dict[str, dict[str, float]] = {}

    def fit(self, texts: list[str], labels: list[str]) -> "CharNgramNB":
        import math
        self.classes = sorted(set(labels))
        n = len(texts)
        self.prior = {c: (sum(1 for l in labels if l == c) + 0.1) / (n + 0.1 * len(self.classes))
                      for c in self.classes}
        counts: dict[str, dict[str, int]] = {c: {} for c in self.classes}
        vocab: set[str] = set()
        for text, label in zip(texts, labels):
            for g in set(self._tokens(text)):
                counts[label][g] = counts[label].get(g, 0) + 1
                vocab.add(g)
        v = max(len(vocab), 1)
        self.gram_prob = {
            c: {g: (counts[c].get(g, 0) + self.alpha) / (sum(counts[c].values()) + self.alpha * v)
                for g in vocab}
            for c in self.classes}
        return self

    def predict(self, text: str) -> str:
        import math
        best, best_score = None, -math.inf
        for c in self.classes:
            s = math.log(self.prior[c])
            for g in set(self._tokens(text)):
                p = self.gram_prob[c].get(g)
                if p is None:
                    p = self.alpha / (self.alpha * (len(self.gram_prob[c]) + 1) + self.alpha)
                s += math.log(max(p, 1e-12))
            if s > best_score:
                best, best_score = c, s
        return best or self.classes[0]

    def _tokens(self, text: str) -> list[str]:
        t = text.lower()
        grams: list[str] = []
        for k in range(self.n_range[0], self.n_range[1] + 1):
            grams += [t[i:i + k] for i in range(max(len(t) - k + 1, 1))]
        return grams


# ---- 标注编排 ----
def annotate_batch(conn, section: str | None = None, use_l3: bool = False,
                   cfg_llm: dict | None = None) -> dict:
    """对 questions 未标注行执行标注流水线。返回统计。

    规则：annotated_by='official' 跳过；L2 训练集 = 已标注行（≥30 才启用）；
    L3 失败回退 L2/L1；全不中 → fallback（domain 置 NULL 保持待标）。
    """
    stats = {"l1": 0, "l2": 0, "l3": 0, "fallback": 0, "skipped_official": 0}
    where = "annotated_by IS NULL"
    args: tuple = ()
    if section:
        where += " AND section=?"
        args = (section,)
    rows = conn.execute(
        f"SELECT qid, section, text_en, domain, skill FROM questions WHERE {where}",
        args).fetchall()

    # 官方行计数（无论 section 过滤与否）
    stats["skipped_official"] = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE annotated_by='official'").fetchone()["n"]

    labeled = conn.execute(
        "SELECT text_en, section, domain FROM questions "
        "WHERE annotated_by IS NOT NULL AND domain IS NOT NULL").fetchall()

    def _build_l2(sec: str):
        rows_sec = [r for r in labeled if r["section"] == sec]
        if len(rows_sec) < 30:
            return None
        if sec == "rw":
            return WordNB().fit([r["text_en"] for r in rows_sec],
                                [r["domain"] for r in rows_sec])
        return CharNgramNB().fit([r["text_en"] for r in rows_sec],
                                 [r["domain"] for r in rows_sec])

    nb_rw, nb_math = None, None
    for r in rows:
        sec = r["section"]
        if sec == "rw":
            res = l1_classify_rw(r["text_en"])
            domain, qtype, skill, tpl = res["domain"], res["qtype"], None, None
        else:
            res = l1_classify_math(r["text_en"])
            domain, qtype, skill, tpl = (res["domain"], None,
                                         res["skill"], res["template_id"])
        method = "rule"
        if domain is None:
            if sec == "rw":
                if nb_rw is None:
                    nb_rw = _build_l2("rw")
                if nb_rw:
                    domain = nb_rw.predict(r["text_en"])
                    method = "nb"
            else:
                if nb_math is None:
                    nb_math = _build_l2("math")
                if nb_math:
                    domain = nb_math.predict(r["text_en"])
                    method = "nb"
        if domain is None:
            stats["fallback"] += 1
            continue  # 保持未标注，等 L3 人工批次
        if use_l3 and cfg_llm:
            from ..report.llm import l3_classify
            try:
                out = l3_classify(r["text_en"], sec, cfg_llm)
                if out and out.get("domain"):
                    domain = out["domain"]
                    if sec == "rw":
                        qtype = out.get("qtype") or qtype
                    else:
                        skill = out.get("skill") or skill
                        tpl = out.get("template_id") or tpl
                    method = "llm"
            except Exception:
                pass
        conn.execute(
            "UPDATE questions SET domain=?, qtype=?, skill=?, template_id=?, "
            "annotated_by=? WHERE qid=?",
            (domain, qtype, skill, tpl, method, r["qid"]))
        stats["l1" if method == "rule" else ("l2" if method == "nb" else "l3")] += 1
    conn.commit()
    return stats
