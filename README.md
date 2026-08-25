# SAT-pred

SAT 考试分析系统：技能/模板分析 + 备考覆盖审计 + 趋势雷达（非押题工具）。

- **MVP-A 确定性分析**：技能频率 vs 官方 spec 审计、难度分布、数学模板聚类、备考覆盖缺口
- **MVP-B 趋势雷达**：场次粒度趋势雷达（内置 kill-criteria，无信号自动降级为描述性输出）

> 免责声明：本系统输出为统计分析与趋势估计，仅供备考范围规划参考，
> 不构成任何形式的考试内容承诺或押题。

## 快速开始

```bash
python3 -m pip install -e ".[dev]"   # 安装依赖
sat --help                          # 查看命令
sat collect --synth                 # 合成数据端到端冒烟
python3 -m pytest                   # 运行测试
```

## 文档

- `docs/ARCHITECTURE.md` — 架构与 DDL
- `docs/TAXONOMY.md` — SAT 标注体系（事实源）
- `docs/DESIGN_DECISIONS.md` — 关键取舍与 kill 阈值
- `docs/EVALUATION.md` — 雅思→SAT 迁移评估
- `docs/EVALUATION_COMPLIANCE.md` — 架构对评估结论的逐条落实清单
- `docs/PLAN.md` — 实施计划（逐任务 Gate）

## 合规红线

- 不存储答案键（answer key）
- Question Bank 只导入人工导出文件，不实现登录/抓取逻辑
- Reddit 只经 OAuth 官方 API，raw 快照只存结构化摘要
- LLM API key 只从环境变量读取（`DEEPSEEK_API_KEY` / `GLM_API_KEY` / `OPENAI_API_KEY`）
