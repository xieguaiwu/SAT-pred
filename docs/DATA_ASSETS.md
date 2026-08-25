# DATA_ASSETS.md — 训练数据资产清单

> 更新时间：2026-08-25（本机收集，服务器未到位）
> 数据库：`data/satpred.db`（2378 题，100% 已标注）

## 一、已收集资产

### 1.1 官方数字 SAT 线性练习卷（practice，775 题）✅

| 卷号 | 下载直链 | 状态 |
|:--|:--|:--|
| #4 - #11（8 套） | `https://satsuite.collegeboard.org/media/pdf/sat-practice-test-N-digital.pdf` | ✅ 已入库 |
| #1 - #3 | 已退役（301 → paper 页） | ❌ 不可得 |

- 原始 PDF 快照：`data/raw/practice_tests/sat-practice-test-{4..11}-digital.pdf`（不可变）
- 解析产物：`data/imports/practice_tests/practice-{N}-{rw|math}-m{1|2}.json`（32 文件）
- 清单：`docs/practice_tests_manifest.json`（sha256 + 各卷统计）
- 质量：RW 每模块 29-33 题；Math 每模块 10-21 题（**图依赖题按合规策略跳过**，宁缺毋滥）
- 合规：无答案键；仅官方公开 PDF

### 1.2 LaTeX 真题回忆语料（recall，1056 题）✅

来源：`~/高一/英语/SAT/`（用户已有转录资源，2026-08-25 新增导入）

| 子源 | 题数 | 场次/技能信息 |
|:--|:--|:--|
| 0813hw/2026-06-02（26.6-2 真题） | 54 | 2026-06 |
| 0811hw/SAT26JUN（2026-06 真题） | ~28 | 2026-06 |
| 0728hw/2025年6月第1套（亚太A M2） | ~35 | 2025-06 |
| 0728hw/2025年6月第2套（亚太B） | ~35 | 2025-06 |
| 0817hw/2023March | 23 | 2023-03 |
| 0819hw/2023June_Set2 | ~28 | 2023-06 |
| 0820hw/2023-06_Set3 | 40 | 2023-06 |
| 0821hw/2023-06_Set1 | ~30 | 2023-06 |
| 0801hw/rebuild（Form/Structure/Sense 专项） | 49 | 技能专项 |
| 0804hw/WordInContext | 130 | words-in-context |
| 0804hw/TextStructure | 52 | text-structure |
| AI-practice/set1-4（Boundaries/Transitions/CoE 等） | ~350 | 技能专项 |
| 0815hw（reading + grammar） | 150 | 无日期练习 |
| 其余（0722hw/0725hw 等） | ~50 | 技能专项 |

- **场次分布**（有日期 recall）：2023-03(23) / 2023-06(66) / 2025-06(112) / 2026-06(111) + 合成每日粒度 23 题
- 快照：`data/raw/latex_recall/`（.tex 不可变副本）
- 技能标签：AI-practice/专项文件名 → meta.skill 标注先验（boundaries / transitions / command-of-evidence / words-in-context / text-structure / form-structure-sense）
- 合规：**只导题干+选项，答案与解析文件（*_answers.tex / *答案与解析*.tex）一律排除**
- 解析：三种格式家族（自定义宏 A / enumerate B / question 环境 C）统一 pandoc → 状态机提取

### 1.3 既有合成数据（recall 28 题，已并入）

- 早期 e2e 演示数据，保留用于回归。


### 1.4 扫描版真题 vision 转录（scan-recall，547 题）✅ [2026-08-25 服务器批处理]

服务器 <SERVER_IP_REDACTED>（8 核/15G，无 GPU）跑 deepseek-v4-flash-vision-exp 转录 11 套扫描卷：

| 书目 | 场次 | 转录题数 |
|:--|:--|:--|
| s2023-03 | 2023-03 | 52 |
| s2023-05 | 2023-05 | 38 |
| s2023-06set1/2/3 | 2023-06 | 54/46/53 |
| s2023-12 | 2023-12 | 54 |
| s2024-08nac | 2024-08 | 54 |
| s2025-05 | 2025-05 | 52 |
| s2025-06a/b | 2025-06 | 54/54 |
| najun-set3 | 未定（年份不明，诚实置空） | 54 |

- 引擎：`deepseek-v4-flash-vision-exp`（DeepSeek 官方 API 新增 vision 实验模型，.env.local key 有效；fish 配置的 DEEPSEEK key 已失效）
- 流水线：pdftoppm 200DPI → exam_worker.py（断点续跑/增量保存/线程硬超时）→ transcript_parse 移植解析（兼容 QUESTIONn:/Qn: 格式）→ scan_recall 适配器入库
- 合规：答案解析卷未上传；watermark 页眉自动剥离；选项残缺题弃
- 服务器残留：/opt/satpred/work/raw_*.json + pages/（可重跑）

## 二、质量评估

| 指标 | 值 | 说明 |
|:--|:--|:--|
| 总题数 | 2378 | practice 775 + recall 1603 |
| 标注覆盖率 | 100% | L1 规则 + L2 统计（WordNB/CharNgramNB） |
| 多源互证 | 0.05% | 极低——不同来源题目重合少（待 QAS/Reddit 补源） |
| 数据时间跨度 | 2023-03 ~ 2026-06 | **8 个真实场次月**（2023-03/05/06/12、2024-08、2025-05/06、2026-06）+ 合成日粒度 |

已知缺陷：
1. **Math 图题缺失**（官方卷跳过 figure-dependent 题）——数学题量偏少（每卷 ~10-21 题/模块 vs 实际 22-27），影响数学域审计精度
2. **recall 中 716 题无日期**（技能练习集，属预期）
3. **技能标注以 L1/L2 为主**，LLM L3 未跑（需 API key；月预算 1000 次）
4. 部分真题 tex 文件源文件有 LaTeX 语法瑕疵（已用 `_generic_repair` 兜底修复）

## 三、待用户提供输入（服务器到位前可做）

### 3.1 可立即做（无需服务器）
1. **Reddit OAuth 凭证**（REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET）：
   - 注册：https://www.reddit.com/prefs/apps → create app → 选 "script"
   - 填到环境变量后 `sat collect --source reddit`（r/SAT 场后讨论流 → signals + sessions，雷达场次数据）
2. **官方 Question Bank 手动导出**：登录 satsuite.collegeboard.org → Question Bank 页 → 手动导出 JSON/CSV → 放 `data/imports/question_bank/`（只导入题干+选项，**不导答案键**）
3. 更多真题回忆 tex/md（直接放 `~/高一/英语/SAT/` 即可被 latex-recall 源扫描）

### 3.2 服务器到位后
1. **扫描版真题 PDF vision OCR**（`~/高一/英语/SAT/*hw/Reading only-*_扫描版.pdf`，2023-12 至 2025-05 多套）：用 glm-4.5v 多路转录 → 补全 Math 图题 + 更多场次 recall（参照 sat-exercise-splitter 的 OCR 流水线）
2. **LLM L3 标注**（DeepSeek key）：全量重标提升技能标注精度
3. **sentence-transformers/hdbscan**：模板聚类完整版（当前降级路径）
4. Google Trends R2 外部信号（海外节点）


### 1.5 2026-08-25 最终状态确认

- 数据库 2583 题 / 100% 标注；sessions 表 0 行（**Reddit 源跳过**，场次数据完全来自 questions.exam_date）
- 模板词典 183 模板（L3 标注聚合恢复；服务器聚类验证一致）
- najun-set3：年份不明（与 2025-06/2026-06/2025-05 无题干重叠），**诚实置空**不猜测
- Reddit 源：代码就绪（OAuth/分页/信号聚合），用户决策跳过 → sources.yaml `enabled: false`


### 1.6 服务器归档（2026-08-25 关停前全量拉回）

- 原始转录 raw_*.json ×11、figure_out.json（209）、l3_ckpt.json（2378 条标注缓存）、
  服务器脚本 ×4（scripts/sat_ocr_server/）、日志 ×15（data/server_logs/）已全部本地化
- API key 已从服务器清除（本地备份齐全）；pages/ 中间渲染产物弃（原卷 PDF 在 ~/高一/英语/SAT/ 可重渲染）

## 四、雷达可用性结论

`sat backtest --route radar --from 2025-06 --to 2026-06` 已真实跑通：
- 模型机制正常（Poisson z / Theil-Sen / Mann-Kendall 全部工作）
- 当前 4 个真实场次 → 统计功效不足 → **kill 裁决正确降级为 descriptive**（诚实路径，符合设计）
- 场次数 ≥10（min_eval_sessions）后雷达才进入 predictive 判定区间；Reddit 场后流 + 后续真题补录是扩场次的关键

## 五、数据收集命令速查

```bash
cd ~/Desktop/ML/SAT-pred
# 官方卷（已有缓存，重跑无害）
python -m satpred.cli import-pdf --pdf-dir data/raw/practice_tests
# LaTeX 回忆语料（增量）
python -m satpred.cli collect --source latex-recall
# 标注 + 质量
python -m satpred.cli annotate
python -m satpred.cli quality
```
