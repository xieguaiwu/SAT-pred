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
