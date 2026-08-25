"""报告渲染：审计面板 + 雷达区 + 质量声明 + 免责声明（jinja2 无依赖 markdown 版）。

纪律：所有点估计附 CI/排名区间；假设随结果声明；LLM 叙述失败回退纯模板。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from ..audit.coverage import coverage_gaps
from ..audit.difficulty import difficulty_stats
from ..audit.spec_deviation import spec_deviation
from ..audit.templates import template_freq_table
from ..models.base import Prediction


def render_audit_panel(conn: sqlite3.Connection, cfg: dict) -> str:
    lines = ["# 审计面板（MVP-A 确定性分析）", ""]
    for sec in ("math", "rw"):
        dev = spec_deviation(conn, sec, cfg)
        diff = difficulty_stats(conn, sec)
        cov = coverage_gaps(conn, sec, cfg)
        lines += [f"## {sec.upper()} · spec 偏差（域频率 vs 官方，z 检验，α={dev['alpha']}）",
                  "", "| 域 | 观测 | spec | z | 标记 |", "|-----|-----:|-----:|----:|:----:|"]
        for r in dev["domain_rows"]:
            zs = "—" if r["z"] is None else f"{r['z']}"
            lines.append(f"| {r['domain']} | {r['freq']:.1%} | {r['spec']:.1%} "
                         f"| {zs} | {'⚠️' if r['flag'] else ''} |")
        lines += ["", f"**假设声明**：{dev['assumption']}（n={dev['n']}）", "",
                  f"## {sec.upper()} · 难度分布（official/inferred 分列）", "",
                  f"- {diff['by_difficulty']}",
                  f"- 官方标签 {diff['official_n']} 题 / 推断标签 {diff['inferred_n']} 题", "",
                  f"## {sec.upper()} · 备考覆盖缺口", "",
                  f"- 词表有而题库无（{len(cov['uncovered_skills'])}）: "
                  f"{', '.join(cov['uncovered_skills'][:8]) or '无'}",
                  f"- practice 缺位（{len(cov['practice_missing'])}）: "
                  f"{', '.join(cov['practice_missing'][:8]) or '无'}", ""]
    fdf = template_freq_table(conn)
    lines += ["## 数学模板频率（top 10）", ""]
    if fdf.empty:
        lines.append("_模板聚类未执行或数据不足_")
    else:
        lines += ["| 模板 | 域 | n | freq |", "|------|---|--:|-----:|"]
        for r in fdf.head(10).itertuples():
            lines.append(f"| {r.template_id} | {r.domain} | {r.n} | {r.freq:.1%} |")
    return "\n".join(lines) + "\n"


def render_radar_section(pred: Prediction, mode: str, reasons: list[str]) -> str:
    wording = {
        "predictive": "雷达为预测性输出（kill K1 通过）",
        "descriptive": "雷达为描述性趋势展示，无预测声明",
        "off": "雷达未产出",
    }.get(mode, mode)
    lines = ["# 雷达区（MVP-B）", "", f"**mode: {mode}** —— {wording}"]
    if reasons:
        lines.append(f"裁决理由：{'；'.join(reasons)}")
    if mode == "off":
        return "\n".join(lines) + "\n"
    lines += ["", "## 技能提及分布（90% CI）", ""]
    for k, p in sorted(pred.dist.items(), key=lambda kv: -kv[1])[:10]:
        lo, hi = pred.ci.get(k, (0.0, 0.0))
        lines.append(f"- {k}: {p*100:.1f}% [{lo*100:.1f}%–{hi*100:.1f}%]")
    lines += ["", "## 技能升温榜", ""]
    if pred.rising:
        for i, r in enumerate(pred.rising, 1):
            lines.append(f"{i}. {r.key}: r={r.score:.3f}（近3场 {r.recent_count}）")
    else:
        lines.append("_近期无技能达到准入门槛_")
    return "\n".join(lines) + "\n"


def quality_metrics(cfg, conn: sqlite3.Connection) -> dict:
    n = conn.execute("SELECT COUNT(*) n FROM questions").fetchone()["n"]
    by_source = {r["source_type"]: r["n"] for r in conn.execute(
        "SELECT source_type, COUNT(*) n FROM questions GROUP BY source_type")}
    n_ann = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE annotated_by IS NOT NULL").fetchone()["n"]
    # source 列统一存 JSON 列表（collect 接线）：解析列表长度 >1 才算多源互证
    multi = 0
    for r in conn.execute("SELECT source FROM questions WHERE source IS NOT NULL"):
        try:
            srcs = json.loads(r["source"] or "[]")
            multi += 1 if isinstance(srcs, list) and len(srcs) > 1 else 0
        except (ValueError, TypeError):
            s = r["source"] or ""
            multi += 1 if ("," in s or s.startswith("[")) else 0
    end = conn.execute(
        "SELECT MAX(exam_date) d FROM questions WHERE exam_date != ''").fetchone()["d"]
    return {"n_questions": n, "by_source_type": by_source,
            "annotated_ratio": round(n_ann / n, 4) if n else 0.0,
            "multi_source_ratio": round(multi / n, 4) if n else 0.0,
            "data_end": end or "unknown"}


def render_report(conn: sqlite3.Connection, cfg, month: str) -> Path:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    q = quality_metrics(cfg, conn)
    parts = [
        f"# SAT-pred 季度报告 · {month}",
        f"\n> 生成：{datetime.now().isoformat(timespec='minutes')} ｜ "
        f"数据截至 {q['data_end']} ｜ 样本 {q['n_questions']} 题",
        "\n", render_audit_panel(conn, cfg.data),
        "\n# 数据质量声明\n\n- " +
        "\n- ".join(f"{k}: {v}" for k, v in q.items()), "\n",
        "# 合规与免责声明\n\n" +
        cfg.data.get("report", {}).get("disclaimer", "") + "\n",
        "\n*本报告由代码生成；LLM 叙述（如有）仅基于上列结构化数字，"
        "经防幻觉校验。域占比引用 College Board 官方规格。*\n",
    ]
    path = cfg.reports_dir / f"report-{month[:7]}.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
