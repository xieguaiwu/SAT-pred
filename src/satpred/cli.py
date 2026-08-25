"""CLI 入口（ARCHITECTURE §6.5）：

    sat collect    [--source NAME] [--since DATE] [--synth]
    sat import-pdf [--pdf-dir DIR] [--out-dir DIR] [--test N]
    sat annotate   [--section rw|math] [--use-l3]
    sat audit      [--section rw|math|all] [--format md|json]
    sat templates  build [--section math] [--min-cluster-size N]
    sat radar      [--session YYYY-MM] [--no-llm]
    sat backtest   --route radar --from YYYY-MM --to YYYY-MM [--show]
    sat report     [--period monthly|quarterly] [--month YYYY-MM]
    sat quality
    sat sessions   ls [--region US]
"""
from __future__ import annotations

import sys

import click
import numpy as np
import pandas as pd

from . import __version__
from .config import load_config
from .db import init_db


def _cfg():
    return load_config()


@click.group()
@click.version_option(__version__)
def main() -> None:
    """SAT 考试分析系统：技能/模板分析 + 备考覆盖审计 + 趋势雷达（非押题工具）。"""


def _todo(cmd: str) -> None:
    click.echo(f"not implemented: {cmd}")
    sys.exit(0)


@main.command()
@click.option("--source", default=None, help="只采集指定源（sources.yaml 的 name）")
@click.option("--since", default="2025-03-01", help="起始日期 YYYY-MM-DD")
@click.option("--synth", is_flag=True, help="使用合成数据源（测试/演示）")
def collect(source: str | None, since: str, synth: bool) -> None:
    """采集 → 清洗 → 入库 → 标注（全管道）。"""
    import json as _json

    cfg = _cfg()
    cfg.ensure_dirs()
    conn = init_db(cfg.db_path)
    from .taxonomy import seed_taxonomy
    seed_taxonomy(conn)
    from .collector.base import SourceError
    from .pipeline.clean import clean_raw

    adapters: list[tuple[str, object]] = []
    if synth:
        from .collector.synth import SynthAdapter
        adapters.append(("synth", SynthAdapter()))
    else:
        for s in cfg.sources:
            if source and s["name"] != source:
                continue
            if not source and not s.get("enabled", True):
                continue
            try:
                mod_name, cls_name = s["adapter"].rsplit(".", 1)
                mod = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name)
                init_vars = set(cls.__init__.__code__.co_varnames)
                kwargs = {k: v for k, v in s.items()
                          if k not in ("name", "enabled", "schedule", "adapter")
                          and k in init_vars}
                adapters.append((s["name"], cls(**kwargs)))
            except Exception as e:  # noqa: BLE001 —— 单源加载失败不阻断
                click.echo(f"⚠️ 源 {s['name']} 加载失败: {e}", err=True)

    total_new, total_dup = 0, 0
    for name, adapter in adapters:
        try:
            raw_items = adapter.fetch(since, cfg.raw_dir)
            # Reddit 等信号源：抓取后聚合 mentions/难度 → signals + sessions 表
            if name == "reddit" or getattr(adapter, "commit_hook", False):
                from .signals.reddit import commit_signals
                pulled_at = datetime.now().isoformat(timespec="seconds")
                n_sig = commit_signals(conn, raw_items, pulled_at)
                click.echo(f"📈 {name}: 信号聚合 {n_sig} 条")
        except SourceError as e:
            click.echo(f"⚠️ 源 {name} 抓取失败（跳过，不影响其他源）: {e}", err=True)
            continue
        new, dup = 0, 0
        for rq in raw_items:
            row = clean_raw(rq)
            old = conn.execute(
                "SELECT source FROM questions WHERE qid=?", (row["qid"],)).fetchone()
            if old:
                srcs = _json.loads(old["source"] or "[]")
                if row["source"] not in srcs:
                    srcs.append(row["source"])
                    conn.execute("UPDATE questions SET source=? WHERE qid=?",
                                 (_json.dumps(srcs), row["qid"]))
                dup += 1
                continue
            cols = ["qid", "section", "exam_date", "date_precision", "region",
                    "source_type", "domain", "skill", "qtype", "template_id",
                    "difficulty", "difficulty_source", "adaptive_context",
                    "text_en", "options_json", "text_orig", "source",
                    "source_url", "recall_quality", "annotated_by", "collected_at"]
            conn.execute(
                f"INSERT INTO questions({','.join(cols)}) "
                f"VALUES({','.join('?' * len(cols))})",
                [row[c] for c in cols])
            # source 列统一存 JSON 列表（多源互证合并，Global Constraint 8）
            conn.execute("UPDATE questions SET source=? WHERE qid=?",
                         (_json.dumps([row["source"]]), row["qid"]))
            new += 1
        conn.commit()
        total_new += new
        total_dup += dup
        click.echo(f"✅ {name}: 新增 {new} 题, 跳过重复 {dup} 题")

    click.echo(f"题库总计: {conn.execute('SELECT COUNT(*) n FROM questions').fetchone()['n']} 题"
               f"（本次新增 {total_new}, 重复 {total_dup}）")


@main.command()
@click.option("--pdf-dir", default="data/raw/practice_tests",
              help="线性卷 PDF 目录")
@click.option("--out-dir", default="data/imports/practice_tests",
              help="导入 JSON 输出目录")
@click.option("--test", "test_no", default=None, type=int,
              help="只解析指定卷号（如 4）")
@click.option("--manifest", default="docs/practice_tests_manifest.json",
              help="资产清单输出路径")
def import_pdf(pdf_dir: str, out_dir: str, test_no: int | None, manifest: str) -> None:
    """解析官方线性练习卷 PDF → practice-tests 导入 JSON + 资产清单。

    不解析答案键（官方卷不含）；图依赖题标 figure 跳过；失败题宁缺毋滥。
    """
    cfg = _cfg()
    cfg.ensure_dirs()
    from .collector.pdf_parse import (SourceError, parse_pdf_dir,
                                       update_manifest, write_import_json)
    results = []
    for res in parse_pdf_dir(pdf_dir):
        if test_no is not None and f"-{test_no}-" not in res.test_id:
            continue
        results.append(res)
    if not results:
        click.echo("⚠️ 未找到可解析的 PDF（sat-practice-test-*-digital.pdf）", err=True)
        return
    for res in results:
        t = res.total()
        written = write_import_json(res, out_dir)
        click.echo(f"✅ {res.test_id}: 模块 {len(res.modules)} | "
                   f"题号 {t['anchors']} | 入库 {t['kept']} | 跳过 {t['skipped']} "
                   f"{t['reasons'] or ''}")
        for s in res.modules:
            mark = "✓" if s.seq_ok else "✗序列异常"
            click.echo(f"   {s.section}-m{s.module}: 题 {s.n_anchors} 入 {s.n_kept} "
                       f"跳 {s.n_skipped} {s.skip_reasons or ''} {mark}")
    man = update_manifest(results, manifest)
    click.echo(f"📋 资产清单: {man}")


@main.command()
@click.option("--section", default=None, type=click.Choice(["rw", "math"]),
              help="只标注该板块")
@click.option("--use-l3", is_flag=True, help="启用 LLM 标注")
def annotate(section: str | None, use_l3: bool) -> None:
    """对未标注题目执行标注流水线（L1→L2→L3）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .pipeline.annotate import annotate_batch
    stats = annotate_batch(conn, section=section,
                           use_l3=use_l3,
                           cfg_llm=cfg.section("llm") if use_l3 else None)
    click.echo(f"标注完成: {stats}")


@main.command()
@click.option("--section", default="all", type=click.Choice(["rw", "math", "all"]))
@click.option("--format", "fmt", default="md", type=click.Choice(["md", "json"]))
def audit(section: str, fmt: str) -> None:
    """MVP-A 确定性分析面板：spec 偏差 / 难度分布 / 覆盖缺口。"""
    import json as _json
    from datetime import datetime

    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .audit.coverage import coverage_gaps
    from .audit.difficulty import difficulty_stats
    from .audit.spec_deviation import spec_deviation

    sections = ["rw", "math"] if section == "all" else [section]
    out = {}
    for sec in sections:
        payload = {
            "spec_deviation": spec_deviation(conn, sec, cfg.data),
            "difficulty": difficulty_stats(conn, sec),
            "coverage": coverage_gaps(conn, sec, cfg.data),
        }
        out[sec] = payload
        conn.execute(
            "INSERT INTO audits(audit_type, section, computed_at, params_json, "
            "payload_json) VALUES(?,?,?,?,?)",
            ("panel", sec, datetime.now().isoformat(timespec="seconds"),
             _json.dumps({"z_threshold": cfg.section("audit").get("z_threshold", 2.0)}),
             _json.dumps(payload)))
    conn.commit()
    if fmt == "json":
        click.echo(_json.dumps(out, ensure_ascii=False, indent=2))
        return
    for sec, payload in out.items():
        click.echo(f"\n## {sec.upper()} spec 偏差（域级）")
        for r in payload["spec_deviation"]["domain_rows"]:
            mark = "⚠️" if r["flag"] else "  "
            click.echo(f"{mark} {r['domain']}: 观测 {r['freq']:.1%} vs spec "
                       f"{r['spec']:.1%} (z={r['z']})")
        click.echo(f"覆盖缺口: 未覆盖 {len(payload['coverage']['uncovered_skills'])} 技能, "
                   f"practice 缺位 {len(payload['coverage']['practice_missing'])} 技能")


@main.group()
def templates() -> None:
    """模板词典：聚类构建与查询。"""


@templates.command("build")
@click.option("--section", default="math", type=click.Choice(["math"]))
@click.option("--min-cluster-size", default=5, type=int)
def templates_build(section: str, min_cluster_size: int) -> None:
    """数学题符号化 → embedding → 聚类 → 模板词典。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .audit.templates import build_template_clusters, template_freq_table
    tcfg = dict(cfg.section("templates"))
    tcfg["min_cluster_size"] = min_cluster_size
    out = build_template_clusters(conn, {"templates": tcfg})
    if out.get("fallback"):
        click.echo(f"⚠️ 模板聚类降级: {out.get('reason', 'unknown')}")
        return
    click.echo(f"✅ 模板聚类: {out['n_clusters']} 簇, 噪声 {out['n_noise']} 题")
    fdf = template_freq_table(conn)
    click.echo(fdf.to_string(index=False))


@main.command()
@click.option("--session", default=None, help="目标场次 YYYY-MM-DD（默认最近一场）")
@click.option("--no-llm", is_flag=True, help="跳过 LLM 叙述")
def radar(session: str | None, no_llm: bool) -> None:
    """MVP-B 场次趋势雷达（kill 裁决决定 predictive/descriptive）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .features.session_counts import (session_difficulty_series,
                                          session_skill_counts)
    from .models.radar import RadarModel

    df = session_skill_counts(conn, "math")
    if df.empty:
        click.echo("⚠️ 无回忆数据（先 sat collect --synth 或 reddit 源），"
                   "雷达未产出——审计面板不受影响")
        return
    sessions = sorted(df["exam_date"].unique())
    target = session or sessions[-1]
    diff = session_difficulty_series(conn)

    # K2 数据管道检查：近 2 个月 ≥1 场次、每场次 ≥min_mentions 条
    kcfg = cfg.data.get("kill", {})
    min_mentions = int(kcfg.get("min_mentions", 3))
    recent = [s for s in sessions
              if s >= (pd.Timestamp(target) - pd.DateOffset(months=2)).strftime("%Y-%m-%d")]
    ok_recent = sum(1 for s in recent
                    if int(df[df["exam_date"] == s]["n"].sum()) >= min_mentions)
    if ok_recent < int(kcfg.get("min_sessions_per_2_months", 1)):
        click.echo("⚠️ K2 触发：近 2 个月回忆信号不足，雷达停止产出")
        return

    model = _load_model("radar") or RadarModel()
    model.fit(df)
    pred = model.predict(target)
    click.echo(f"# SAT Math 场次雷达 · {target}")
    click.echo(f"mode: {pred.mode}（模型默认 descriptive，回测 kill 裁决决定）")
    click.echo("\n## 技能提及分布（Dirichlet 平滑，90% CI）")
    for k, p in sorted(pred.dist.items(), key=lambda kv: -kv[1]):
        lo, hi = pred.ci.get(k, (0.0, 0.0))
        click.echo(f"  {k}: {p*100:.1f}% [{lo*100:.1f}%–{hi*100:.1f}%]")
    click.echo("\n## 技能升温榜")
    if pred.rising:
        for i, r in enumerate(pred.rising, 1):
            click.echo(f"  {i}. {r.key}: r={r.score:.3f} "
                       f"(近3场 {r.recent_count}, t={r.trend_t:.2f})")
    else:
        click.echo("  _近期无技能达到准入门槛（数据稀疏）_")
    if not diff.empty:
        click.echo("\n## 感知难度时序（末 5 场）")
        for r in diff.tail(5).itertuples():
            click.echo(f"  {r.exam_date}: {r.perceived_difficulty:.2f} "
                       f"(votes={r.votes})")


@main.command()
@click.option("--route", default="radar", help="模型路线（models.yaml 注册名）")
@click.option("--from", "from_", default=None, help="评估起始场次 YYYY-MM-DD")
@click.option("--to", default=None, help="评估结束场次 YYYY-MM-DD")
@click.option("--show", is_flag=True, help="打印逐场结果")
def backtest(route: str, from_: str | None, to: str | None, show: bool) -> None:
    """Walk-forward 回测 + 基线 B1-B5 对照 + kill 裁决。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    bt = cfg.section("backtest")
    from_ = from_ or bt.get("eval_start", "2025-03-01")
    to = to or bt.get("eval_end", "2026-06-30")

    from .eval.backtest import metrics_for, rising_metrics, run_backtest
    from .eval.baselines import (b5_skill_dist, eval_sessions, longrun_skill_marginal,
                                 persistence_skill_dist, uniform_skill_dist,
                                 actual_skill_dist)
    from .eval.kill import decide_mode

    sessions = eval_sessions(conn, from_, to)
    if not sessions:
        click.echo("❌ 评估区间内无场次数据（先 sat collect）")
        sys.exit(1)
    click.echo(f"评估场次 {len(sessions)}: {sessions[0]} .. {sessions[-1]}")

    # 对每个场次用各基线预测 → 与模型同口径聚合
    baseline_agg: dict[str, dict] = {}
    for name, fn in [("b1_uniform", uniform_skill_dist),
                     ("b5_spec", b5_skill_dist)]:
        metrics = []
        for s in sessions:
            dist = fn(conn, "math")
            metrics.append(metrics_for(dist, actual_skill_dist(conn, s, "math")))
        baseline_agg[name] = {k: float(np.mean([m[k] for m in metrics]))
                              for k in ("top1", "top3", "kl", "brier", "ece")}

    model = _load_model(route)
    if model is None:
        click.echo(f"❌ 模型 {route} 未注册", err=True)
        sys.exit(1)
    result = run_backtest(conn, model, sessions, "math")
    agg = result["aggregate"]
    click.echo(f"模型 {route}: " + " | ".join(f"{k}={v:.4f}" for k, v in agg.items()))
    for name, vals in baseline_agg.items():
        click.echo(f"  {name}: " + " | ".join(f"{k}={v:.4f}" for k, v in vals.items()))

    mode, rep = decide_mode(agg, baseline_agg, len(sessions), cfg.data)
    click.echo(f"kill 裁决: {mode}（{'；'.join(rep['reasons'])}）")
    if show:
        for row in result["by_session"]:
            click.echo(f"  {row['session']}: top1={row['top1']:.3f} kl={row['kl']:.3f}")


@main.command()
@click.option("--period", default="quarterly",
              type=click.Choice(["monthly", "quarterly"]))
@click.option("--month", default=None, help="报告归属月 YYYY-MM（默认当前月）")
def report(period: str, month: str | None) -> None:
    """生成报告：审计面板 + 雷达区 + 质量声明 + 免责声明。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    if month is None:
        month = pd.Timestamp.now().strftime("%Y-%m")
    from .report.render import render_report
    path = render_report(conn, cfg, month)
    click.echo(f"✅ 报告已生成: {path}")


@main.command()
def quality() -> None:
    """数据质量报告。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .report.render import quality_metrics
    q = quality_metrics(cfg, conn)
    for k, v in q.items():
        click.echo(f"  {k}: {v}")


@main.group()
def sessions() -> None:
    """场次管理。"""


@sessions.command("ls")
@click.option("--region", default=None, help="US | INTL | APAC | ...")
def sessions_ls(region: str | None) -> None:
    """场次清单（日期、地区、回忆量、感知难度）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    sql = ("SELECT exam_date, region, n_recalls, perceived_difficulty, "
           "perceived_difficulty_votes FROM sessions")
    args: tuple = ()
    if region:
        sql += " WHERE region=?"
        args = (region,)
    rows = conn.execute(sql + " ORDER BY exam_date", args).fetchall()
    if not rows:
        click.echo("（无场次记录）")
        return
    for r in rows:
        click.echo(f"{r['exam_date']}  {r['region']}  recalls={r['n_recalls']}  "
                   f"难度={r['perceived_difficulty']} (votes={r['perceived_difficulty_votes']})")


def _load_model(route: str):
    """从 models.yaml 注册表加载模型实例。"""
    cfg = _cfg()
    entry = next((m for m in cfg.models
                  if m["name"] == route and m.get("enabled", True)), None)
    if entry is None:
        return None
    mod_name, cls_name = entry["class"].rsplit(".", 1)
    mod = __import__(mod_name, fromlist=[cls_name])
    cls = getattr(mod, cls_name)
    params = cfg.section(route)
    return cls(**{k: v for k, v in params.items()
                  if k in cls.__init__.__code__.co_varnames})


if __name__ == "__main__":
    main()
