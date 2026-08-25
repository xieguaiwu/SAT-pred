# Changelog

## 1.0.0 (2026-08-25) — 数据全量入仓 + 模型训练收官

**数据（里程碑）**
- 官方数字 SAT 线性卷 #4-#11（8 套）PDF 解析导入：775 题（图依赖题合规跳过）
- 官方卷 Math/RW **图题 vision 补录**：205 题（deepseek-v4-flash-vision-exp，209 裁剪区转录）
- **LaTeX 真题回忆语料**：1056 题（三种格式家族统一 pandoc→gfm→状态机解析；答案文件排除）
- **扫描版真题 vision OCR**：547 题（11 套扫描卷服务器批处理；pdftoppm + exam_worker 断点续跑 + transcript_parse 移植）
- 总计 **2583 题，100% 标注**（LLM 1722 / NB 527 / rule 334）；9 个真实场次月
- 模板词典 183 个模板（L3 聚合 + 服务器聚类 validate）；图题 figure_dependent 标记

**模型层**
- L2 统计标注器（WordNB/CharNgramNB）随全量数据自动 fit
- 最新版 RadarModel 回测：22 场次 walk-forward，kill 裁决 **descriptive**（诚实降级）
- spawn `scripts/l3_annotate.py`（DeepSeek L3 全量标注：taxonomy 词汇约束、thinking 关闭、并发+断点）
- spawn `scripts/figure_extract.py` / `session worker`（服务器 OCR 流水线）

**工程**
- Reddit 源增强：OAuth POST+Basic auth 修复、分页抓取（max_pages）、信号聚合接入 `sat collect`；**用户决策跳过**（Responsible Builder Policy 顾虑，sources.yaml `enabled: false`）
- scan-recall 适配器 + 页眉水印清洗；transcript_parse 兼容 QUESTIONn:/Qn: 两种标记格式
- 服务器部署（Ubuntu 22.04, 8C/15G）：模板聚类（transformers 4.46.3 + all-MiniLM-L6-v2 384 维）、vision OCR、L3 标注；脚本/快照保留 `/opt/satpred/`

**测试**：134 通过（目标 ≥69）；42+ commits

## 0.1.0 (2026-08-25)

- MVP-A：spec 偏差审计（z 检验）、难度分布、覆盖缺口、数学模板聚类与词典
- MVP-B：场次粒度趋势雷达（Poisson z + Theil-Sen + MK），kill-criteria 自动降级
- 工程骨架：SourceAdapter 协议、三级标注（L1 规则/L2 NB/L3 LLM）、walk-forward 回测、B1-B5 基线、LLM 防幻觉数字校验、失败降级矩阵
- 评估报告 `docs/EVALUATION.md`（ultrabrain）+ 架构设计 `docs/ARCHITECTURE.md` + 实施计划 `docs/PLAN.md`（32 任务）
