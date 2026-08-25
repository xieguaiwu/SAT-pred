# CONTEXT_FOR_NEXT_AGENT.md

## 项目当前状态

SAT 考试分析系统 **v1.0.0 —— 已完成**（2026-08-25）：工程骨架 + MVP-A 审计 + MVP-B 雷达（诚实降级）+ 数据全量入仓。用户已确认进入「文档全面更新」收官。

## 一句话定位

非押题工具。SAT 数字自适应的题目机制决定了"话题分布预测"不可行（EVALUATION.md 已论证）——本系统提供**诚实的**技能/模板审计、备考覆盖缺口诊断、带 kill 裁决的趋势雷达。

## 数据（data/satpred.db，2583 题，100% 标注）

- practice 980 = 官方 8 卷 775 + 图题 vision 补录 205（figure_dependent=true）
- recall 1603 = LaTeX 语料 1056 + 扫描版 OCR 547 + synth 28
- 标注：LLM 1722 / NB 527 / rule 334；9 个真实场次月（2023-03/05/06/12、2024-08、2025-05/06、2026-06）
- 模板词典 183（L3 聚合）；data_end 2026-06

## 关键命令（本机）

```bash
cd ~/Desktop/ML/SAT-pred
python3 -m pytest                        # 134 全绿
python3 -m satpred.cli quality           # 2583 题 100% 标注
python3 -m satpred.cli audit --section all
python3 -m satpred.cli backtest --route radar --from 2023-03 --to 2026-06   # kill: descriptive
python3 -m satpred.cli radar --no-llm    # K2 停产（近 2 月无信号，诚实）
python3 -m satpred.cli report --month 2026-08
```

LLM 相关（L3/叙述）：`export DEEPSEEK_API_KEY=$(grep DEEPSEEK ~/Desktop/ML/IELTS-composition-pred/.env.local | cut -d= -f2)`；
⚠️ DeepSeek v4 默认开思考——调用必须 `chat_template_kwargs: {"thinking": false}` + max_tokens ≥500（scripts/l3_annotate.py 已内置）。

## 服务器资产（2026-08-25 已全部归档本地，服务器已关停）

- **密钥已从服务器清除**（本地备份齐全）；关键数据已拉回，无残留依赖
- OCR 原始转录：`data/raw/scan_recall/raw_*.json` ×11（565 页 COUNT）
- 图题转录：`data/figures/figure_out.json`（209 裁剪，208 可用）+ `data/figures/crops/`（209 PNG）+ `jobs.json`
- L3 标注缓存：`data/l3_ckpt.json`（2378 条，1722 有效——失败行可复查/重试）
- 服务器流水线脚本（可复现）：`scripts/sat_ocr_server/`（exam_worker / figure_worker / run_all.sh / test_vision.py）
- 服务器运行日志：`data/server_logs/`（15 个：worker_*.log / figure_worker.log / l3_rw.log / l3_math.log / driver.log）
- 扫描原卷 PDF 在 `~/高一/英语/SAT/`（source of truth）；服务器 `/opt/satpred/pdfs` 副本已弃

## 决策记录（重要）

1. **预测主线诚实死亡**：雷达 22 场次回测 kill=descriptive（趋势外推无增益）——不改产品逻辑去"造"预测
2. **Reddit 源用户决策跳过**（2026-08-25）：Responsible Builder Policy 顾虑。代码就绪（OAuth POST+Basic/分页/信号聚合/测试），sources.yaml `enabled: false`；启用需用户账号注册 script app
3. **L3 标注 72% 成功率**：失败行保留 L1/L2，不重试刷量（诚实路径）
4. najun-set3 年份不明 → 日期 None，不猜测
5. 数据/ 不 commit（gitignore）；资产清单在 docs/DATA_ASSETS.md

## 下一步候选（未启动）

- 定期增量采集（新场次 → 雷达自动恢复输出）
- LLM L3 补跑失败 583+73 题（成功率提升空间）
- Web 面板/报告 CI（阶段 2/3 = MVP-C 外部信号实验，条件触发：仅当雷达显示残余可预测信号）
- 扫描版 Math 模块图题（2025-06 等卷含数学页面未处理——只转录了 RW 页）

## 知识图谱

graphify-out/ 不存在（本项目结构清晰，暂未建图）。
