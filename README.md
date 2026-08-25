# SAT-pred

SAT 考试分析系统：技能/模板分析 + 备考覆盖审计 + 趋势雷达（**非押题工具**）。

> 阶段 1/3 已达成（2026-08-25）：工程骨架移植 + MVP-A 审计面板 + MVP-B 雷达（诚实降级）。
> 数据资产 2583 题全量入仓，100% 标注。

## 这是什么 / 不是什么

**是**：以公开数据为基础的统计分析工具——
- **MVP-A 确定性分析**：技能频率 vs College Board 官方 spec 四域权重偏差审计（z 检验）、难度分布、数学模板聚类、备考覆盖缺口诊断
- **MVP-B 趋势雷达**：场次粒度技能趋势（Poisson z + Theil-Sen + Mann-Kendall），内置 kill-criteria——打不赢官方 spec 基线（B5）自动降级为描述性输出，**不输出虚假预测**

**不是**：
- ❌ 不是押题/预测原题工具。SAT 数字自适应（Bluebook 题库抽样）决定了"话题分布预测"范式不可行（详见 `docs/EVALUATION.md`）
- ❌ 不承诺任何命中；所有统计附置信区间与 kill 裁决
- ❌ 不做官方题库逆向工程、不存储答案键、不做任何考试作弊辅助

## 数据资产（2026-08-25 全量）

| 源 | 题数 | 说明 |
|:--|:--|:--|
| 官方数字 SAT 线性卷 #4-#11 | 775 | College Board 公开 PDF 直链 |
| 官方卷 Math/RW 图题 vision 补录 | 205 | deepseek-vision 转录（figure_dependent 标记） |
| LaTeX 真题回忆语料 | 1056 | 用户转录 `~/高一/英语/SAT/`（三种格式家族统一解析） |
| 扫描版真题 vision OCR | 547 | 11 套扫描卷（服务器批处理，9 个真实场次月） |
| 合成演示数据 | 28 | 回归测试用 |

- **总计 2583 题，100% 标注**：L3 LLM 深度标注 1722 + L2 统计 527 + L1 规则 334
- **9 个真实场次月**：2023-03 / 2023-05 / 2023-06 / 2023-12 / 2024-08 / 2025-05 / 2025-06 / 2026-06（+najun-set3 年份不明，诚实置空）
- 详细资产清单与质量评估：`docs/DATA_ASSETS.md`

## 快速开始

```bash
# 安装
python3 -m pip install -e ".[dev]"   # 或 pip install -e .
python3 -m pytest                    # 134 个测试全绿

# 数据质量
python3 -m satpred.cli quality

# 消费已入库数据（无需重跑采集）
python3 -m satpred.cli audit --section all
python3 -m satpred.cli templates build --section math   # 需 sentence-transformers（缺失走降级）
python3 -m satpred.cli radar --no-llm
python3 -m satpred.cli backtest --route radar --from 2023-03 --to 2026-06
python3 -m satpred.cli report --month 2026-08

# 重新采集（需相应数据源；服务器上已有快照）
python3 -m satpred.cli import-pdf --pdf-dir data/raw/practice_tests
python3 -m satpred.cli collect --source latex-recall
python3 -m satpred.cli collect --source scan-recall
```

LLM 层（L3 标注/报告叙述）需环境变量：`DEEPSEEK_API_KEY`（DeepSeek v4 支持 `thinking: false` 关闭思考，见 `scripts/l3_annotate.py`）。

## 文档

- `docs/EVALUATION.md` — 雅思→SAT 迁移评估（为何砍预测主线，诚实结论）
- `docs/ARCHITECTURE.md` — 架构与 SQLite DDL
- `docs/TAXONOMY.md` — SAT 标注体系（英语四域/数学四域 × 子知识点，事实源）
- `docs/DESIGN_DECISIONS.md` — 关键取舍、kill 阈值 K1-K3、数据源优先级与合规风险
- `docs/EVALUATION_COMPLIANCE.md` — 架构对评估结论的逐条落实清单
- `docs/DATA_ASSETS.md` — **数据资产清单与质量评估（更新最新）**
- `docs/PLAN.md` — 实施计划（32 任务，全程 Gate 验证）
- `docs/practice_tests_manifest.json` — 官方卷 sha256 资产清单

## 合规红线（全部遵守）

- **不存储答案键**（answer key）：仅导入题干+选项
- Question Bank 只导入人工导出文件，不实现登录/抓取逻辑
- **Reddit 源：2026-08-25 用户决策跳过**（Responsible Builder Policy 合规顾虑）。代码保留（OAuth 修复+分页+信号聚合，134 测试覆盖），`sources.yaml` 中 `enabled: false`；启用需用户账号注册 script app 并提供凭证
- LLM API key 只从环境变量读取，绝不入代码/配置/数据库
- 扫描版 OCR：只转录题目页，答案解析页不处理；页眉水印自动剥离

## 已知限制（诚实声明）

1. **雷达为 descriptive**：22 场次 walk-forward 回测 kill 裁决"预测增益不足"——趋势外推打不赢官方 spec 基线，这是设计内行为而非缺陷
2. **近 2 个月无新信号**（data_end 2026-06）→ K2 触发雷达停产，属诚实路径；后续采集新场次后自动恢复
3. Math 图题已补录但 `figure_dependent=true` 标记保留（文本含 [FIGURE: 描述]）
4. L3 标注约 72% 成功率（RW 1518/2101、math 204/277），失败行保留 L1/L2 标注
5. 模板聚类需有 embedding 环境（本地未装 sentence-transformers 走降级；结果已固化在 DB/词典）

## 变更日志

见 `CHANGELOG.md`（0.1.0 → 1.0.0 里程碑）。
