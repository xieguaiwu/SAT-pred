"""SAT 标注词表管理（taxonomy 表）。词表事实源：docs/TAXONOMY.md v1。

kind: domain | rw_skill | math_skill | math_template | qtype
status: active | candidate | retired（防词表膨胀，DESIGN_DECISIONS D-10/TAXONOMY §4）
"""
from __future__ import annotations

import sqlite3

# ---- 英语（Reading & Writing）：域 → skills（TAXONOMY §1） ----
RW_SKILLS: dict[str, list[str]] = {
    "II": ["ii:central-ideas-details", "ii:evidence-quantitative",
           "ii:evidence-textual", "ii:inferences"],
    "CS": ["cs:cross-text-connections", "cs:text-structure-purpose",
           "cs:words-in-context"],
    "EI": ["ei:rhetorical-synthesis", "ei:transitions"],
    "SEC": ["sec:boundaries", "sec:form-structure-sense"],
}

RW_QTYPES = ["main-idea", "evidence", "inference", "vocab-in-context",
             "purpose", "cross-text", "transition", "rhetorical-synthesis",
             "grammar-boundaries", "grammar-sense"]

# ---- 数学：域 → skills（TAXONOMY §2） ----
MATH_SKILLS: dict[str, list[str]] = {
    "ALG": ["alg:linear-eq-1var", "alg:linear-eq-2var", "alg:linear-functions",
            "alg:linear-inequalities", "alg:systems-linear"],
    "ADV": ["adv:equivalent-expressions", "adv:nonlinear-eq-1var",
            "adv:nonlinear-functions", "adv:systems-nonlinear"],
    "PSDA": ["psda:inference-margin-error", "psda:one-var-data",
             "psda:percentages", "psda:probability", "psda:ratios-proportions",
             "psda:statistical-claims", "psda:two-var-data"],
    "GEO": ["geo:area-volume", "geo:circles",
            "geo:lines-angles-triangles", "geo:right-triangle-trig"],
}

# ---- 数学模板词典种子（TAXONOMY §3） ----
MATH_TEMPLATES: dict[str, list[str]] = {
    "ADV": ["tpl:quadratic-vertex-form", "tpl:quadratic-factored-roots",
            "tpl:quadratic-discriminant", "tpl:quadratic-zeros-sum-product",
            "tpl:exp-growth-decay", "tpl:radical-eq-isolate",
            "tpl:rational-expr-simplify", "tpl:function-transform",
            "tpl:polynomial-remainder"],
    "ALG": ["tpl:linear-system-solution", "tpl:linear-system-nsolutions",
            "tpl:linear-slope-intercept", "tpl:linear-rate-word",
            "tpl:linear-x-intercept"],
    "PSDA": ["tpl:percent-change", "tpl:percent-compound", "tpl:ratio-proportion",
             "tpl:unit-conversion", "tpl:mean-median", "tpl:boxplot-read",
             "tpl:scatterplot-bestfit", "tpl:two-way-table-prob",
             "tpl:probability-complement", "tpl:margin-error-interpret"],
    "GEO": ["tpl:circle-equation-center", "tpl:circle-arc-sector",
            "tpl:right-triangle-sohcahtoa", "tpl:similar-triangle-ratio",
            "tpl:parallel-lines-angles", "tpl:area-volume-composite"],
}


def seed_taxonomy(conn: sqlite3.Connection, added_by: str = "seed") -> int:
    """写入全部种子词表（幂等）。返回新增行数。"""
    n = 0
    for domain, skills in RW_SKILLS.items():
        for s in skills:
            n += _insert(conn, s, domain, "rw_skill", added_by)
    for domain, skills in MATH_SKILLS.items():
        for s in skills:
            n += _insert(conn, s, domain, "math_skill", added_by)
    for domain, tpls in MATH_TEMPLATES.items():
        for t in tpls:
            n += _insert(conn, t, domain, "math_template", added_by)
    for q in RW_QTYPES:
        n += _insert(conn, q, "rw", "qtype", added_by)
    for code in ("II", "CS", "EI", "SEC"):
        n += _insert(conn, code, "rw", "domain", added_by)
    for code in ("ALG", "ADV", "PSDA", "GEO"):
        n += _insert(conn, code, "math", "domain", added_by)
    conn.commit()
    return n


def _insert(conn: sqlite3.Connection, term: str, parent: str, kind: str,
            added_by: str) -> int:
    cur = conn.execute(
        "INSERT OR IGNORE INTO taxonomy(term, parent, kind, status, added_at, added_by) "
        "VALUES(?,?,?,?,datetime('now'),?)",
        (term, parent, kind, "active", added_by))
    return cur.rowcount


def active_terms(conn: sqlite3.Connection, kind: str | None = None) -> list[tuple[str, str]]:
    # 下标访问兼容 tuple 与 sqlite3.Row 两种 row_factory
    if kind:
        rows = conn.execute(
            "SELECT term, parent FROM taxonomy WHERE status='active' AND kind=? "
            "ORDER BY parent, term", (kind,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT term, parent FROM taxonomy WHERE status='active' "
            "ORDER BY parent, term").fetchall()
    return [(r[0], r[1]) for r in rows]


def active_skills(conn: sqlite3.Connection, section: str) -> dict[str, list[str]]:
    kind = "rw_skill" if section == "rw" else "math_skill"
    out: dict[str, list[str]] = {}
    for term, parent in active_terms(conn, kind):
        out.setdefault(parent, []).append(term)
    return out
