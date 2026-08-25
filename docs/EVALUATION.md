# IELTS-composition-pred → SAT 考试预测：技术考察与迁移可行性评估

> 评估对象：`~/Desktop/ML/IELTS-composition-pred`（v1.1.0，2026-08-25）
> 评估目标：将「雅思写作话题趋势预测」思路迁移到「SAT 英语（Reading & Writing）+ 数学」任务
> 日期：2026-08-25 ｜ 考察方式：通读 README/CONTEXT/三份设计文档 + 通读 src/ielts 全部核心源码（约 2200 行）+ 全部三份 YAML 配置 + 测试与数据现状

---

## 0. 结论速览（TL;DR）

| 维度 | 评级 | 一句话理由 |
|------|------|-----------|
| **架构/工程资产迁移** | **高** | 采集协议、三级标注、注册制模型、walk-forward 回测、防幻觉护栏、降级矩阵、CLI/报告骨架 ≈60-70% 可原样复用 |
| **预测范式迁移** | **低** | SAT 四域分布由官方 spec 固定（不是涌现变量），「话题概率分布预测」这一核心价值主张在 SAT 上坍缩为「照抄官方规格表」 |
| **数据源可行性** | **中低（致命约束）** | 雅思侧免费的持续结构化回忆源（ielts-blog/ielts777 模式）在 SAT 侧无等价物；可用源全部带登录/API 限制/ToS/付费等条件 |
| **整体迁移价值** | **中** | 工程骨架值得搬，但产品目标必须重定义（从「预测下月考什么」改为「技能/模板频率分析 + 难度感知雷达」），且必须先解决数据可持续性问题，否则预测部分死亡 |

**一句话结论**：可以迁移「挖矿与冶炼的工厂」，但挖的不是同一种矿——SAT 数字自适应的题库抽样机制使雅思的「话题分布漂移预测」范式基本失效；建议 MVP 转向**确定性分析为主、趋势雷达为辅**的「SAT 备考分析」产品，并诚实声明「域分布由官方 spec 固定，无预测价值」。

---

# 第一部分：IELTS 系统考察

## 1. 系统总览

**产品定位**：雅思写作 Task 2 话题趋势分析辅助备考工具。输入公开考生回忆题，输出①话题类别概率分布（8 类）②子话题升温榜（top-5）③题型分布，全部附 90% 置信区间与历史回测成绩。显式放弃题目原文预测与「押题」。

**技术栈**：Python 3.10+，SQLite 主库 + parquet 特征，httpx + selectolax 采集，pandas/numpy/sklearn/statsmodels 建模，sentence-transformers（MiniLM 384 维）embedding，pytrends 外部信号，jinja2 + matplotlib 报告，DeepSeek/GLM/OpenAI 任选 LLM 层。

**当前数据**：425 题（ielts777 102 + ielts-blog 归档 323，2020-2026），424 题 LLM 标注完成，21/21 测试通过，服务器已停用、全部资产本地备份。

## 2. 架构分层与数据流

```
调度层(cron/CLI) → collector(N×SourceAdapter) → raw/不可变快照 → pipeline(清洗/去重/三级标注)
→ SQLite(questions/taxonomy/variants/signals/predictions/metrics) → features(月度计数/embedding)
→ models(R0→R1→R2 注册制) → eval(walk-forward + B1-B4 基线) → report(jinja2+matplotlib+LLM叙述)
```

核心设计原则：**任何单点失败只降级不阻断**（降级矩阵：源失败→跳过并标注数据截至日；Trends 失败→R2 权重 w→0 回退 R1；LLM 失败→标注回 L2、报告回纯模板；embedding 缺失→TF-IDF；DB 损坏→raw/ 幂等重建）。

## 3. 关键机制逐项考察（源码级）

### 3.1 SourceAdapter 协议（collector/base.py）

```python
class SourceAdapter(Protocol):
    name: str
    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]: ...
    # 单源失败必须抛 SourceError，由调用方隔离，不吞掉
```

- `RawQuestion`：source/url/fetched_at/raw_text/raw_html_path/exam_date_hint/region_hint/meta；`qid = sha1(归一化文本)[:16]` 精确去重。
- **原始 HTML 不可变快照**落盘 `raw/{source}/{fetch_date}/{sha1(url)[:10]}.html`，解析全在下游（源页面会被编辑/删除）。
- 新源 = 实现 adapter + sources.yaml 注册一行，其余模块零改动（cli 用 importlib 动态加载，源级配置透传给构造函数）。
- 实战经验沉淀在 CONTEXT：ielts-blog 分页真实格式、JSON-LD 是稳定解析路径（正文 JS 懒加载）、rsync 误建副本导致错包导入等坑。

### 3.2 三级标注（pipeline/annotate.py）

| 级别 | 方法 | 预期一致率 |
|------|------|-----------|
| L1 规则 | 13 组关键词正则（命中多个取最长匹配），另有 23 组子话题正则 | 65-75% |
| L2 统计 | 词袋朴素贝叶斯（Laplace 平滑），训练集 = 已标注题 | 80-88% |
| L3 LLM | taxonomy + few-shot JSON 输出，温度 0 + schema 校验，失败重试 2 次回退 | 88-94% |

- 逐级降级：L3 失败→L2；L2 未训练（<30 题）→L1；全不中→OTHER。
- 防泄漏：L2 训练集只用预测时点之前的数据（调用方保证）。
- 金标集 200 题（分层抽样每类 ≥20）用于一切标注质量评估；人工抽检每周 30 题 + 全部新子话题。

### 3.3 R0 统计基线（models/r0.py）

- **Dirichlet 平滑滚动频率**：`p̂_k = (n_k + α·π_k) / (N + α)`，24 月窗、α=20、先验 = 十年边际（实测 0.5×经验 + 0.5×调研先验混合），再与长期边际指数混合（λ=0.15），季节修正 χ² 检验（≥5 年数据才启用）。
- 题型条件分布 `p̂(qtype|topic)`（β=10 先验）→ 联合分布。
- bootstrap（按月重采样，B=1000）输出 90% CI——报告禁止裸点估计。

### 3.4 R1 子话题雷达（models/r1.py）

- 主路径不依赖聚类：子话题直接来自 L1 词表（subtopic 字段）；聚类增强（embedding→UMAP→HDBSCAN→c-TF-IDF+LLM 命名）需 ≥1500 题才触发。
- 升温分三信号合成：`r_i = 0.4·z_i(Poisson 突发, EWMA 半衰期 6 月) + 0.4·τ_i(Theil-Sen 斜率 + Kendall τ 显著性代理) + 0.2·MK_i(Mann-Kendall)`；准入门槛近 3 月计数 ≥3；bootstrap 排名区间。
- 类别分布复用 R0 内核（递进包含：R0 ⊂ R1 ⊂ R2）。

### 3.5 R2 滞后信号（models/r2.py + signals/trends.py）

- 每子话题策展 2-5 个 Google Trends 关键词 → 互相关定滞后 L*∈[0,12] → 显著性门槛 |ρ|>2/√T → 滚动稳定性（波动 >3 月弃用）→ z 分数修正升温分（w=0.5 集成）。
- **存档快照纪律**：signals 表带 pulled_at + snapshot_id，回测只用「预测时点已拉取的快照」（防 Trends 回溯修订）；固定 5 年窗口查询（防窗口归一化）。
- 信号缺失 → w=0 自动降级 R1（当前部署环境 Trends 不可达，R2 长期处于降级态）。

### 3.6 Walk-forward 回测 + B1-B4 基线（eval/backtest.py）

- 逐月滚动：`fit(当月之前数据) → predict(月) → 与实际分布对比`，落盘 predictions + metrics（含模型/数据版本）。
- 基线：B1 均匀 / B2 十年边际 / B3 持久性（上月实际）/ B4 季节边际。**保留判据：新路线 top-1 相对最强基线 +3pp，或 P@5 +5pp，否则不进生产**——回测是一切路线的统一裁判。
- 8 项指标：top-1/top-3 命中、KL、多类 Brier、ECE、P@5/R@5（子话题）、提前量、标注一致率。
- 5 条防泄漏硬约束：L2 训练窗口、超参只在训练期验证折调、信号快照时点、实际分布可得性核对、清洗规则变更后全量重跑。

### 3.7 tomorrow 明日预判 + LLM 防幻觉（cli.py / report/llm.py）

- `ielts tomorrow`：考试日前一天输出 R0 分布（+CI）+ R1 升温榜（放宽门槛 min_recent_count=1 适配小数据）+ 题型 + 历史同月参考 + LLM 综合解读。
- **防幻觉三重护栏**：①数字全部由代码计算，LLM 输入是结构化 JSON，只做叙述 ②生成后正则抽取全部数字与源 JSON 比对（浮点 2 位容差、>24 整数精确匹配）③失败重生成 ≤3 次 → 回退纯模板。
- 报告头部固定数据质量声明 + 免责声明。

## 4. 核心架构思想提炼

### 4.1 领域无关的可迁移资产（工程骨架层）

| # | 资产 | 说明 |
|---|------|------|
| A1 | **SourceAdapter 协议 + 原始快照制度** | 可插拔多源采集、不可变 HTML 落盘、多源 qid 合并互证（recall_quality）——任何「从公开网络收集文本+元数据」任务通用 |
| A2 | **三级标注流水线 + 逐级降级** | L1 规则→L2 统计→L3 LLM，金标集评估，防泄漏训练窗口——标注体系换 taxonomy 即可复用 |
| A3 | **RouteModel 协议 + yaml 注册制** | 模型与回测/报告解耦，新路线注册即接入统一裁判 |
| A4 | **Walk-forward 回测 + 基线对照 + 保留判据** | 时间序列预测任务的通用评估 harness，防泄漏硬约束清单直接可用 |
| A5 | **Bootstrap 不确定性量化** | 分布 CI + 升温榜排名区间，「禁止裸点估计」纪律 |
| A6 | **失败降级矩阵** | 任何单点失败不阻断产出、只降级并声明——生产系统韧性模式 |
| A7 | **LLM 防幻觉数字校验** | 数字代码计算 + 自动比对 + 模板回退——与领域完全无关，零改动迁移 |
| A8 | **CLI/cron/报告产品骨架** | collect/annotate/backtest/report/tomorrow 命令形态 + 月报模板结构 |
| A9 | **taxonomy 版本化词表管理** | active/candidate/retired + 新词人工审核队列（防词表膨胀） |
| A10 | **synth 合成数据源** | 按真实分布采样做离线端到端验证——SAT 版同样需要 |

### 4.2 雅思写作特有的领域假设（不可迁移部分）

| # | 假设 | 雅思中为何成立 | SAT 中是否成立 |
|---|------|--------------|---------------|
| D1 | **「每场考试 = 全场共享的新题」** | 每场 Task 2 题目固定，全体考生看到同一题，考后 1-3 天完整回忆可得 | ❌ 数字自适应：题库抽样 + 模块 2 依表现路由，**同一场考试不同考生看到不同题**，单场无统一题面 |
| D2 | **话题分布是涌现变量** | 出题人写新题 → 话题随社会热点漂移（3-12 月滞后） | ❌ 四域分布由 College Board **规格固定**（印刷在官网上），不是可预测的随机变量 |
| D3 | **考题文本可观测且完整** | 回忆题逐字复述率高，题目文本即标注对象 | ⚠️ 数学题可逐字回忆（公式/数字唯一），英语文章题多为转述且完整度差 |
| D4 | **免费持续的结构化回忆源存在** | ielts-blog（每场 1-3 天后发文）+ ielts777（季度聚合） | ❌ SAT 侧无等价物（详见 §7 数据源评估） |
| D5 | **「社会热点→考题」外生信号机制** | 出题人受时事影响，Trends 滞后相关成立 | ❌ SAT 题库预校准、慢速更新，无「时事→题目」生成通道；外部信号需另找 |
| D6 | **月度时间粒度充足** | 雅思每周考试 → 月度计数平稳 | ⚠️ SAT 每年约 7 场 → 需改「场次」粒度，样本点数骤降 |

**核心洞察**：雅思系统的全部价值来自 D2——「话题分布是一个随出题人行为漂移的随机过程，可用历史回忆数据估计其转移」。SAT 数字自适应摧毁的是 D1+D2 这对根基假设：域分布是设计常数，单场无共享题面，题库是缓慢更新的预校准 item bank。**预测目标本身需要重新发明**，而不仅是换数据。

---

# 第二部分：SAT 迁移评估

## 5. SAT 考试机制基线（评估前提）

| 维度 | 事实 | 置信度 |
|------|------|--------|
| 考试形式 | Digital Adaptive（Bluebook 平台）：2023-03 国际先行，2024-03 美国全面转数字化 | 高 |
| 结构与题量 | RW 两个模块 27+27=54 题（64 分钟）；Math 两个模块 22+22=44 题（70 分钟）；模块 2 依模块 1 表现路由（多阶段自适应 MST） | 高 |
| 官方四域（RW） | Information & Ideas ~26% / Craft & Structure ~28% / Expression of Ideas ~20% / Standard English Conventions ~26%（CB 公布的比例） | 高（比例数字以 CB 官网为准） |
| 官方四域（Math） | Algebra ~35% / Advanced Math ~35% / Problem-Solving & Data Analysis ~15% / Geometry & Trig ~15% | 高（同上） |
| 难度体系 | 每道题标 Easy/Medium/Hard 三档；题库 item 经预测校准（pretest/equating） | 高 |
| 年度场次 | 美国与国际各约 7 个周六场次 + 美国 School Day 场次 | 高 |
| 题库机制 | 大型预构建 item bank（数千题量级），跨场次复用，慢速更新（新 item 注入 + 退役） | 中高 |

## 6. 可预测性分析（任务要求问题 1）

### 6.1 本质差异：题目生成机制

```
雅思写作：出题人每场写新 prompt → 全场共享 → 考后公开回忆 → 话题分布自然漂移（社会驱动）
SAT：预构建 item bank → 按学生能力自适应抽样 → 单场 = 数千个不同「卷面」→ 域分布 = 设计规格常数
```

**雅思的预测对象（话题分布）是一个真实的随机过程**：出题人的话题选择受社会热点影响、有漂移、可被滞后信号部分预见。

**SAT 的对应物是设计常数**：RW/Math 的四域占比由 College Board 测试规格固定，任何数据驱动模型在这个粒度上都在逼近一个公开已知的常数——B2 十年边际基线在这里 ≈ 官方 spec 本身，预测任务平凡化（trivialized）。

### 6.2 逐层分析：SAT 上还剩什么可变的？

| 层面 | 可变性 | 可观测性 | 可预测性评估 |
|------|--------|---------|-------------|
| 域分布（4 域 × 2 板块） | ❌ spec 固定 | 官方公开 | **无预测价值**（直接读官网） |
| 技能级分布（域内 skill，如 Math 的 quadratic / linear systems） | 缓慢变化（新 item 注入） | 官方 Question Bank 可查 + QAS/回忆弱信号 | 弱；变化慢，静态统计已够用 |
| 数学**题型模板**分布（问题结构：如「二次函数求顶点」「单位圆三角」） | 题库内模板空间**有限且稳定** | 官方题库 + practice tests + 回忆（数学题可逐字回忆） | **中——这是 SAT 版最接近雅思「子话题」的对象**，模板频率可统计、趋势可跟踪 |
| 阅读文章主题（文学/历史/社科/科学/诗歌） | 新 passage 注入缓慢漂移 | practice tests + Question Bank + 回忆（转述、零散） | 弱；数据太稀 |
| 单场**感知难度**（"curve 严不严"） | 逐场波动（学生感知） | r/SAT 场后大规模讨论、投票 | 中低——**可观测、可事后验证**，但感知 ≠ 真实难度（自适应使「场难度」本身定义模糊） |
| 数学难易混成趋势（hard 题占比感知） | 有社区共识的波动（如「近几场 Module 2 变难」） | 同上 | 中低，适合做「难度感知雷达」而非精确预测 |

### 6.3 「话题概率分布范式」对 Bluebook 题库机制的含义

1. **范式坍缩**：雅思「预测下月话题分布」→ SAT「预测下场域分布」= 预测 spec 常数，无信息量。
2. **适应性引入双重不可观测**：a) 每个学生看到不同的 item 集（无统一题面）；b) 难度混成随学生能力内生（考生群体能力 ≠ 题目难度）。
3. **可迁移的残余价值在题库内部**：SAT 题库是**有限 item 空间**（数学尤其如此——模板有限、换数字复用）。这与雅思「题目原文空间无限、不可建模」正好相反：SAT 的**模板级/技能级频率统计是可行且诚实可验证的**。这是迁移后最值得投入的预测/分析对象。
4. **伦理红线**：不做真实 item bank 逆向工程、不收集泄露题（test security 违规，可能导致成绩作废与法律风险）。产品定位必须与雅思版一致：「备考范围分析辅助」，非「押题」。

## 7. 数据源可行性评估（任务要求问题 2）—— 致命约束

### 7.1 候选源盘点

| 源 | 类型 | 结构 | 规模 | 可持续性 | 主要风险 | 验证状态（2026-08-25 实测） |
|----|------|------|------|---------|---------|---------------------------|
| **College Board SAT Suite Question Bank**（satsuitequestionbank.collegeboard.org） | 官方题库检索 | **极高**：每道题带 domain/skill/difficulty 官方标签，可筛选导出 | 数千题 | 高（官方维护） | 需 Educator 账号登录；无公开 API；站内 JSON 接口反爬；**ToS 禁止批量抓取** | 匿名访问 403（存在但拦截） |
| **Bluebook 官方模考**（practice tests 1-6 + PSAT 若干套） | 官方样题 | 高：自适应模考 + PDF 线性版 | 6 套×~98 题 ≈ 600 题 | 中（CB 每年新增 1-2 套） | 样本小；无 domain/skill 官方逐题标签（需自标注，但可交叉验证） | satsuite.collegeboard.org 页面 200 可达 |
| **QAS（Question-and-Answer Service）** | 半官方真题 | 高：含题目 + 正确答案 + 难度 + skill（纸笔时代为 1-5 难度） | 纸笔时代（2016-2023）公开流传数千题；数字时代 QAS 按学生出题 | 低-中 | 付费（限美国部分场次）；数字时代 per-student 自适应题集，非完整卷面 | 未实测（需付费） |
| **r/SAT**（Reddit） | 考生回忆/讨论 | 低-中：每场官方 megathread + 散贴，需 NLP 抽取 | 大：数十万级成员，每场数千评论 | 高（社区活跃） | Reddit 封锁匿名爬取（403）；官方 API 免费额度 ~100 QPM；**回忆偏差**：难题/错题被不成比例回忆 | 实测：匿名 JSON 接口 403，需 OAuth/镜像 |
| **Khan Academy Official Digital SAT Prep** | 官方合作练习 | 中：按域/技能组织 | 数千练习题 | 高 | 练习题 ≠ 真题；页面可公开访问但题数据需自行采集 | 实测 200 可达 |
| 中文社区（小红书/知乎场次回忆贴） | 考生回忆 | 低 | 国际场次（亚太）有零散回忆 | 低 | 反爬强、碎片化、语言转换噪声 | 未实测 |
| 第三方教辅机构题集（Princeton/Barron 等） | 模拟题 | 中 | 大 | 高 | **非真题**，分布有机构偏差，只能作参考 | — |

### 7.2 诚实结论：数据约束是致命的

雅思系统成立的前提是 D4——**免费、持续、结构化、考后 1-3 天更新的回忆源**（ielts-blog 每场必发全文回忆，ielts777 季度聚合带 Type/Topic/Exam date 元数据）。SAT 侧：

1. **不存在**「每场考试后发布全文题面」的公共源（College Board 明确禁止讨论考题，且自适应使任何单个考生只见过 ~1/数千的题库）；
2. 唯一高结构官方数据（Question Bank）有登录墙 + ToS 风险，**不能作为无人值守 cron 采集的可持续源**；
3. Reddit 回忆规模大但**结构差、偏差大、API 受限**，抽取成本高（雅思侧是「题面即数据」，SAT 侧是「评论流中捞信号」）；
4. QAS 是纸笔时代遗产，数字时代退化为一学生一题集，历史可比性断裂。

**替代方案（若直接迁移失败，MVP 必须走的路）**：
- **方案 X（推荐主路径）**：以「官方 Question Bank + Bluebook practice tests + Khan Academy」为**结构化主数据**（合法、稳定、带官方域/技能/难度标签），构建**静态技能/模板分析**（频率 vs spec、难度分布、模板聚类、备考覆盖缺口）——这部分**根本不需要预测也不需要持续回忆流**；
- **方案 Y（辅路径，趋势雷达）**：Reddit 场次讨论流（OAuth 合规采集）→ 抽取「被讨论的技能/题型 + 感知难度信号」→ 场次粒度趋势雷达；数据稀疏时自动降级为纯描述；
- **方案 Z（一次性补历史）**：纸笔时代 QAS 公开题集（2016-2023）作金标集与模板词典来源，不依赖其持续供给。

> **明说**：如果 X+Y+Z 都无法落地，则 SAT「预测」产品不可行，只剩静态分析工具的价值——这是本评估最重要的负面结论。

## 8. 模型层迁移评估（任务要求问题 3）

| 组件 | 直接可用？ | 改造点 |
|------|-----------|--------|
| **R0 Dirichlet 基线** | 代码可用，**目标必须换** | 预测对象从 topic_cluster 换成**技能级/模板级分布**或**感知难度混成**。域级直接引用官方 spec 常数（连建模都不用）。若强行域级建模，Dirichlet 后验会收敛到 spec——模型退化 |
| **R1 Poisson z + Theil-Sen + Mann-Kendall** | **几乎原样可用**（最佳迁移对象） | 时间轴从「月」改「场次」（~7 场/年）；计数对象改为「场次内被回忆/被讨论的技能 k 次数」「场次内 hard 感知题占比」等；min_recent_count、EWMA 半衰期重调；注意**回忆偏差修正**（用 QAS/题库先验加权） |
| **R1 embedding 聚类** | 可用且价值更高 | 数学：聚类对象是**题型模板**（problem template），MiniLM 对公式文本区分度一般，建议加符号化预处理（变量统一、数字遮蔽）再做 embedding；英语：按 question type + skill 聚类，需带题干+选项文本 |
| **R2 外部信号** | **基本不可用，建议砍掉** | 雅思的「社会热点→考题」滞后机制在 SAT 不存在。可试验的替代外生变量：CB 公告（新模考发布/政策变动）、Khan Academy 单元访问热度——但预期信号弱，**建议从 MVP 中移除，仅留接口** |
| **L1 规则标注** | 可用，且数学侧精度可能显著高于雅思 | 数学术语高度判别（quadratic/sin/probability/percent…），规则引擎预期一致率可到 80%+；英语需 question type 措辞规则（transition/subject-verb agreement/main idea…），精度中等 |
| **L2 朴素贝叶斯/最近邻** | 可用 | 训练集换官方题库 + 已标回忆题；数学建议用字符 n-gram 而非词袋（公式无空格分词） |
| **L3 LLM 标注** | 可用 | prompt 换 SAT taxonomy（四域 × skill × 难度），数学题让 LLM 同时输出「解题技能标签」与「模板 ID 候选」，校验同雅思（JSON schema + 回退 L2） |
| **R4 深度时序** | 结论照搬 | 触发门槛更高（场次粒度数据点更少）；预期结论相同：不值得，条件触发且大概率负结果归档 |

## 9. 标注体系设计（任务要求问题 4）

### 9.1 SAT 英语（Reading & Writing）三级标注

```
L1 规则层（冷启动/兜底）
  - 域判定关键词：transition/placement → Expression of Ideas；subject-verb agreement/
    punctuation/parallelism → Standard English Conventions；main idea/claim/evidence/
    inference → Information & Ideas；words in context/purpose/cross-text → Craft & Structure
  - 题型判定：修辞综合题(notes/bullet) → Rhetorical Synthesis 等
L2 统计层（NB/最近邻，训练集 = 官方题库 + practice tests + 已标回忆题）
L3 LLM 层（prompt 含四域 × ~15 官方 skills × 难度带 taxonomy + few-shot）
```

**双维度标注**：`skill_domain`（4 域）+ `question_type`（evidence-based / vocabulary-in-context / transition / grammar 等）交叉标注——雅思只标「话题」一维，SAT 英语必须二维（域稳定但题型混成有波动）。

**难度带**：官方题库自带 Easy/Medium/Hard（不预测、直接引用）；回忆题难度为「推断标签」，必须标 `difficulty_source ∈ {official, inferred}` 并注明推断置信度——**回忆题难度有系统性偏差**（难题被高估频率）。

### 9.2 SAT 数学三级标注

```
domain（4）：Algebra / Advanced Math / Problem-Solving & Data Analysis / Geometry & Trig
skill（~25-30 子知识点，官方题库 skill 列表即初始词表）：
  Algebra: linear equations in one/two variables, linear functions, systems of linear equations,
           linear inequalities, linear graphs
  Advanced Math: equivalent expressions, nonlinear equations, nonlinear functions
                 (quadratic/polynomial/radical/rational/exponential), systems involving quadratics
  PSDA: ratios/rates/proportional relationships, percentages, one-variable data (center/spread),
        two-variable data (scatterplots/models), probability & conditional probability,
        inference from sample statistics, evaluating statistical claims
  Geometry & Trig: area/volume, lines/angles/triangles, right-triangle trig & identities,
                   circles (arcs/sectors/equations)
template（模板 ID，L3 归纳或聚类产出）：
  e.g. "quadratic-vertex-form", "linear-system-solution", "circle-equation-center-radius",
       "percent-change-compound", "similar-triangle-shadow"
```

- **L1 数学规则引擎预期可达 80%+**（数学关键词判别力远高于雅思话题词），标注成本显著低于雅思。
- **模板层是 SAT 独有的第三级标注维度**（雅思无此概念）——模板 = 「同一数学结构换数字」，是**有限空间**，模板频率统计是可行且诚实的分析目标（对应雅思子话题升温榜的位置）。

### 9.3 金标集与词表

- 金标集：官方题库 + practice tests **全量人工复核**（~600-1000 题，官方标签可作参照，只需抽检一致性）；回忆题另行分层抽样。
- taxonomy 表三张：`sat_rw_skills`、`sat_math_skills`、`sat_math_templates`，沿用 active/candidate/retired 状态机 + 人工审核队列。
- 新增字段：`adaptive_context`（module1/module2-hard/module2-easy/unknown）、`difficulty_source`。

## 10. 回测与防幻觉框架迁移（任务要求问题 5）

| 组件 | 结论 | 说明 |
|------|------|------|
| Walk-forward harness | ✅ 原样可迁移 | 循环单位从「月」改「场次」（或场次聚合到月）；fit 只用时点前数据、实际分布用最终版题库——全部照搬 |
| B1-B4 基线 | ⚠️ 需增补 **B5 = 官方 spec 分布** | B5 在域级几乎必胜（spec 是设计常数）——**任何模型在域级必须与 B5 比较**；B3 持久性在场次级更有意义 |
| 8 项指标 | ✅ 照搬 | top-1/top-3/KL/Brier/ECE 作用于「技能/模板分布」而非域分布；P@5 作用于「模板升温榜」 |
| 升温榜金标定义 | ✅ 照搬 | 期末完整数据重算 top-5 作金标，预测方只用时点前数据 |
| Bootstrap CI + 排名区间 | ✅ 照搬 | 场次级样本点少（7 场/年），CI 会显著更宽——必须保留并在报告注明 |
| 防泄漏硬约束 5 条 | ✅ 照搬 | 信号快照纪律对任何外部信号源适用 |
| **LLM 防幻觉数字校验** | ✅ **零改动** | 数字由代码计算 + 自动比对 + 模板回退，与领域完全无关 |
| 降级矩阵 | ✅ 照搬 | 新增条目：Question Bank 不可达→只用 practice tests；Reddit API 限流→趋势雷达降级为描述 |
| 评估期设计 | ⚠️ 需诚实 | 场次粒度 2 年 = 仅 ~14 个评估点，统计功效不足；建议：a) 评估期拉长到 3-5 年 b) 部分指标降到场内题级（per-question）计算 c) 报告标注「小样本，结论谨慎」 |

## 11. 明确结论（任务要求问题 6）

### 11.1 迁移价值评级

| 层 | 评级 | 理由 |
|----|------|------|
| 工程骨架（采集/标注/回测/报告/防幻觉） | **高** | A1-A10 十项资产 ≈60-70% 代码级复用，预计 5-10 人日完成骨架移植 |
| 预测范式（话题分布预测） | **低** | D1/D2 根基假设被数字自适应摧毁；域级预测平凡化 |
| 数据管道 | **中低** | 无雅思式免费结构化回忆源；主数据源需登录/合规操作 |
| **整体** | **中** | 「工厂可搬，矿不同」——建议以**静态分析 + 模板/技能趋势雷达**重定义产品，而非照搬「预测下月话题分布」 |

### 11.2 MVP 范围建议（重定义后的最小可行产品）

```
MVP-A（1-2 周，确定性分析，无预测）★ 立即
  数据：官方 Question Bank + Bluebook practice tests 1-6（+PDF 线性版）
  产出：SAT 技能/模板分析面板
    ① 技能频率 vs 官方 spec 偏差（哪些技能实际出现率高于/低于规格）
    ② 难度分布统计（Easy/Med/Hard × 域）
    ③ 数学模板聚类 + 模板词典（embedding + L3 命名）
    ④ 备考覆盖缺口报告（practice tests 未覆盖的技能清单）
  价值：即使后面预测全失败，这部分独立成立，且是后续一切的地基

MVP-B（2-4 周，趋势雷达）★ 验证数据假设
  数据：Reddit 场次讨论流（OAuth 合规）+ 场后感知难度信号
  产出：场次粒度雷达——被讨论技能的频率时序、感知难度时序
  模型：R1 全套（Poisson z + Theil-Sen + MK）场次粒度原样迁移
  验证：walk-forward（场次粒度）+ B1-B5 基线；打不赢 B5/持久性就诚实降级为描述

MVP-C（条件触发，外部信号实验）☆
  仅当 MVP-B 显示可预测残余信号才做；R4 不启动
```

### 11.3 最大风险点（按严重度排序）

1. **【致命】数据源不可持续**：Question Bank 登录墙/ToS + Reddit 反爬/API 限制 + 无雅思式回忆聚合站。若 X+Y 方案落地失败，预测部分直接死亡，产品收缩为 MVP-A 静态分析。（缓解：MVP-A 先行，独立成立；Y 方案用官方 API 合规采集）
2. **【根本】预测目标坍缩**：域分布 spec 固定 → 旗舰卖点「预测分布」无信息量；新目标（技能漂移/模板频率/感知难度）是否真存在可预测信号**未经证实**，可能最终结论是「SAT 无题面级可预测性」——需接受负结果为合法交付物（项目文化已具备：R4 即负结果导向）。
3. **【方法论】回忆偏差**：难题/错题不成比例被回忆 → 技能频率与难度信号系统性扭曲；无官方对照则雷达输出是「学生焦虑雷达」而非「考试趋势雷达」。（缓解：官方题库先验加权、只报置信区间、报告注明偏差方向）
4. **【统计】场次粒度功效不足**：~7 场/年 → 评估点太少，回测结论脆弱（缓解：拉长窗口、题级指标、明确标注不确定性）。
5. **【合规】题库逆向工程红线**：批量抓取官方 Question Bank、收集泄露真题、重建 item pool 均越线；产品定位与免责声明必须与雅思版同规格，并明确排除「押题/真题预测」。

### 11.4 最终建议

1. **骨架先搬**：fork IELTS 仓库 → 替换 taxonomy/pipeline/报告文案为 SAT 版本，回测/防幻觉/降级矩阵零改动；预计 5-10 人日。
2. **产品重定义**：不卖「预测下月考什么」，卖「**技能与模板全景分析 + 备考覆盖审计 + 趋势雷达（如有信号）**」。
3. **MVP-A 无条件先行**：确定性分析不依赖预测假设与持续数据流，价值独立成立。
4. **MVP-B 设 kill-criteria**：2 个月内若 Reddit 数据管道无法稳定产出（或雷达打不赢 B5），停止预测投入，保留静态分析产品——**诚实承认「SAT 无雅思式可预测性」也是本评估的合格交付物**。

---

## 附录 A：考察证据清单

| 证据 | 位置 |
|------|------|
| 源码全量通读 | src/ielts/{collector,pipeline,models,eval,report,signals}/ 全部 26 个 .py（2198 行） |
| 设计文档 | docs/ARCHITECTURE.md、MODEL_MECHANISM.md、ROUTES.md |
| 运维上下文 | CONTEXT_FOR_NEXT_AGENT.md、BACKUP_RESTORE.md、README.md |
| 配置 | config.yaml、models.yaml、sources.yaml |
| 数据现状 | data/ielts.db：425 题、424 题已标注（sqlite3 实测）；raw/ 157MB 快照 |
| 测试 | tests/ 21 个测试（pipeline/models/backtest） |
| SAT 侧可达性实测（2026-08-25） | Question Bank 匿名 403；r/SAT JSON 接口 403；Khan Academy DSAT 课程 200；satsuite.collegeboard.org 模考页 200 |

## 附录 B：置信度声明

- SAT 考试结构事实（§5）基于 2023-2026 公开信息，域占比具体数字以 College Board 官网当期规格为准（列为「高」置信度，非「确定」）。
- Question Bank 题量「数千题」、r/SAT 成员规模为量级估计，未逐一核实（网络实测仅验证可达性）。
- 本报告中所有「SAT 无 X」类负面结论，凡涉及数据生态现状的，建议在 MVP-B 启动前做一次专项数据源尽调复核。
