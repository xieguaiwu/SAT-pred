# 架构对 EVALUATION.md 结论的落实清单

| 评估结论 | 落实位置 |
|---------|---------|
| 产品重定义：审计+雷达，放弃押题 | ARCHITECTURE §0；DESIGN_DECISIONS D-1 |
| B5 官方 spec 基线 + kill-criteria | ARCHITECTURE §7；eval/kill.py；D-3 |
| R2 外部信号砍掉，仅留接口 | DESIGN_DECISIONS D-9 |
| SourceAdapter 可插拔协议复用 | ARCHITECTURE §6.1；collector/base.py |
| LLM 防幻觉数字校验零改动 | ARCHITECTURE §6；report/llm.py |
| 场次粒度 + 功效不足声明 | D-6；ARCHITECTURE §7 K3 |
| 不存答案、不逆推题库 | D-5；ARCHITECTURE §11 |
| 数据源优先级 P0-P5 + 合规风险标注 | D-4；sources.yaml |


## 数据完成态验证（2026-08-25）

| 评估结论 | 落实证据 |
|---------|---------|
| 数据源致命约束：免费结构化回忆源缺失 | 已由用户 LaTeX 语料（1056 题）+ 扫描版 OCR（547 题）缓解；9 个真实场次月 |
| Reddit 为雷达唯一持续场次源 → 致命风险 | **用户决策跳过**（Responsible Builder Policy 顾虑）；代码保留，sources.yaml `enabled: false` |
| 场次粒度统计功效不足 | 22 场次回测 kill 裁决 descriptive（K1 增益 0pp < 3pp）—— 如实降级 |

**结论**：系统按评估预言运行——预测主线验证为不可行（诚实死亡），MVP-A 审计独立存活并有真实产出。
