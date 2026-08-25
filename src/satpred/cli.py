"""CLI 入口（ARCHITECTURE §6.5）：

    sat collect    [--source NAME] [--since DATE] [--synth]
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

from . import __version__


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
    _todo("collect")


@main.command()
@click.option("--section", default=None, type=click.Choice(["rw", "math"]),
              help="只标注该板块")
@click.option("--use-l3", is_flag=True, help="启用 LLM 标注")
def annotate(section: str | None, use_l3: bool) -> None:
    """对未标注题目执行标注流水线（L1→L2→L3）。"""
    _todo("annotate")


@main.command()
@click.option("--section", default="all", type=click.Choice(["rw", "math", "all"]))
@click.option("--format", "fmt", default="md", type=click.Choice(["md", "json"]))
def audit(section: str, fmt: str) -> None:
    """MVP-A 确定性分析面板：spec 偏差 / 难度分布 / 覆盖缺口。"""
    _todo("audit")


@main.group()
def templates() -> None:
    """模板词典：聚类构建与查询。"""


@templates.command("build")
@click.option("--section", default="math", type=click.Choice(["math"]))
@click.option("--min-cluster-size", default=5, type=int)
def templates_build(section: str, min_cluster_size: int) -> None:
    """数学题符号化 → embedding → 聚类 → 模板词典。"""
    _todo("templates build")


@main.command()
@click.option("--session", default=None, help="目标场次 YYYY-MM-DD（默认最近一场）")
@click.option("--no-llm", is_flag=True, help="跳过 LLM 叙述")
def radar(session: str | None, no_llm: bool) -> None:
    """MVP-B 场次趋势雷达（kill 裁决决定 predictive/descriptive）。"""
    _todo("radar")


@main.command()
@click.option("--route", default="radar", help="模型路线（models.yaml 注册名）")
@click.option("--from", "from_", default=None, help="评估起始场次 YYYY-MM-DD")
@click.option("--to", default=None, help="评估结束场次 YYYY-MM-DD")
@click.option("--show", is_flag=True, help="打印逐场结果")
def backtest(route: str, from_: str | None, to: str | None, show: bool) -> None:
    """Walk-forward 回测 + 基线 B1-B5 对照 + kill 裁决。"""
    _todo("backtest")


@main.command()
@click.option("--period", default="quarterly",
              type=click.Choice(["monthly", "quarterly"]))
@click.option("--month", default=None, help="报告归属月 YYYY-MM（默认当前月）")
def report(period: str, month: str | None) -> None:
    """生成报告：审计面板 + 雷达区 + 质量声明 + 免责声明。"""
    _todo("report")


@main.command()
def quality() -> None:
    """数据质量报告。"""
    _todo("quality")


@main.group()
def sessions() -> None:
    """场次管理。"""


@sessions.command("ls")
@click.option("--region", default=None, help="US | INTL | APAC | ...")
def sessions_ls(region: str | None) -> None:
    """场次清单（日期、地区、回忆量、感知难度）。"""
    _todo("sessions ls")


if __name__ == "__main__":
    main()
