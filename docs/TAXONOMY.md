# SAT 标注体系：四域 × 子知识点 Taxonomy（初版 v1）

> 依据：EVALUATION.md §5（CB 官方四域规格）、§9（标注体系设计）。域比例数字以 College Board 官网当期规格为准（spec_as_of = 2026-08）。
> 本文件是 `src/satpred/taxonomy.py` 种子词表与 `src/satpred/spec.py` 常数的事实源。词表生命周期沿用雅思设计：`active / candidate / retired` + 人工审核队列。

## 0. 设计约定

- **域代码**（RW）：`II` Information & Ideas、`CS` Craft & Structure、`EI` Expression of Ideas、`SEC` Standard English Conventions
- **域代码**（Math）：`ALG` Algebra、`ADV` Advanced Math、`PSDA` Problem-Solving & Data Analysis、`GEO` Geometry & Trigonometry
- **skill slug 格式**：`{域代码小写}:{kebab-case}`，如 `alg:linear-eq-1var`、`ii:central-ideas-details`
- **template slug 格式**：`tpl:{kebab-case}`，如 `tpl:quadratic-vertex-form`（模板 = 「同一数学结构换数字」的题面范式，SAT 独有第三级标注维度）
- **难度带**：`easy / medium / hard`，官方标签直接引用；非官方题一律标 `difficulty_source=inferred`
- **标注维度组合规则**：
  - RW 题：`domain`（必标）+ `qtype`（必标，双维交叉）
  - Math 题：`domain`（必标）+ `skill`（必标）+ `template_id`（L3/聚类产出，可空）
- **adaptive_context 枚举**：`module1 / module2-hard / module2-easy / unknown`（MST 路由语境；QAS per-student 题集与回忆题多为 unknown）

## 1. 英语（Reading & Writing）四域

官方比例（CB 公布，spec_as_of 2026-08）：II ~26% / CS ~28% / EI ~20% / SEC ~26%。

### 1.1 Information & Ideas（II，信息与观点）

| skill slug | 名称 | 定义 | L1 识别关键词 |
|---|---|---|---|
| `ii:central-ideas-details` | Central ideas and details | 识别段落主旨、核心细节及其功能 | main idea, central claim, primarily, best describes |
| `ii:evidence-textual` | Command of evidence (textual) | 为结论选最支持的文本证据 | which choice best supports, evidence, lines, best illustrates |
| `ii:evidence-quantitative` | Command of evidence (quantitative) | 用图表/数据支撑或反驳结论 | graph, table, data, chart, according to the figure |
| `ii:inferences` | Inferences | 由文本推断未明说的结论（强推断） | can be inferred, most likely, suggests, implies |

### 1.2 Craft & Structure（CS，手法与结构）

| skill slug | 名称 | 定义 | L1 识别关键词 |
|---|---|---|---|
| `cs:words-in-context` | Words in context | 在语境中选最贴切词义 | as used in the text, most nearly means |
| `cs:text-structure-purpose` | Text structure and purpose | 分析句/段的功能与全文目的 | main purpose, function of the underlined, primarily to |
| `cs:cross-text-connections` | Cross-text connections | 双文本观点异同、回应关系 | both texts, Text 1 and Text 2, respond to, would agree |

### 1.3 Expression of Ideas（EI，观点表达）

| skill slug | 名称 | 定义 | L1 识别关键词 |
|---|---|---|---|
| `ei:transitions` | Transitions | 选逻辑连接词衔接句间关系 | transition, however, therefore, for example, meanwhile |
| `ei:rhetorical-synthesis` | Rhetorical synthesis | 依据 bullet/notes 整合信息达成写作目标 | notes, bullet, the student wants to, which choice most effectively |

### 1.4 Standard English Conventions（SEC，标准英语规范）

| skill slug | 名称 | 定义 | L1 识别关键词 |
|---|---|---|---|
| `sec:boundaries` | Boundaries | 句子边界、标点、连写句/残缺句 | punctuation, colon, semicolon, comma, period |
| `sec:form-structure-sense` | Form, structure, and sense | 主谓一致、时态、代词、平行结构等语法规范 | subject-verb, agreement, pronoun, parallel, tense |

### 1.5 RW 题型（qtype，双维标注第二轴）

`main-idea / evidence / inference / vocab-in-context / purpose / cross-text / transition / rhetorical-synthesis / grammar-boundaries / grammar-sense`

映射关系（规则层用）：`main-idea,purpose → CS/II`、`evidence,inference → II`、`vocab-in-context,cross-text → CS`、`transition,rhetorical-synthesis → EI`、`grammar-* → SEC`。qtype 与 domain 交叉不一致时（如 transition 题被判到 II）记入人工抽检队列。

## 2. 数学四域

官方比例（spec_as_of 2026-08）：ALG ~35% / ADV ~35% / PSDA ~15% / GEO ~15%。

### 2.1 Algebra（ALG，代数）

| skill slug | 名称 | 定义 |
|---|---|---|
| `alg:linear-eq-1var` | Linear equations in one variable | 一元一次方程求解、含参一次方程 |
| `alg:linear-eq-2var` | Linear equations in two variables | 二元一次方程、点是否在线上 |
| `alg:linear-functions` | Linear functions | 斜率/截距含义、线性函数求值、x/y 截距 |
| `alg:systems-linear` | Systems of two linear equations | 二元一次方程组（代入/消元/图交点）、解的个数判定 |
| `alg:linear-inequalities` | Linear inequalities in one or two variables | 不等式求解、数轴/平面区域 |

### 2.2 Advanced Math（ADV，进阶数学）

| skill slug | 名称 | 定义 |
|---|---|---|
| `adv:equivalent-expressions` | Equivalent expressions | 多项式/分式/根式等价变形、因式分解 |
| `adv:nonlinear-eq-1var` | Nonlinear equations in one variable | 二次/根式/分式方程求解、根的个数 |
| `adv:systems-nonlinear` | Systems involving quadratics | 二次+线性方程组、交点 |
| `adv:nonlinear-functions` | Nonlinear functions | 二次/多项式/指数/根式函数：顶点、零点、变换、增长率 |

### 2.3 Problem-Solving & Data Analysis（PSDA，问题解决与数据分析）

| skill slug | 名称 | 定义 |
|---|---|---|
| `psda:ratios-proportions` | Ratios, rates, proportional relationships, and units | 比例、比率、单位换算、相似比例 |
| `psda:percentages` | Percentages | 百分数、增减、复合变化 |
| `psda:one-var-data` | One-variable data: center and spread | 均值/中位数/极差/标准差、直方图箱线图解读 |
| `psda:two-var-data` | Two-variable data: models and scatterplots | 散点图、最佳拟合线、相关性 |
| `psda:probability` | Probability and conditional probability | 古典概率、条件概率、双表/树图 |
| `psda:inference-margin-error` | Inference from sample statistics and margin of error | 抽样推断、误差边界解读 |
| `psda:statistical-claims` | Evaluating statistical claims | 观测研究 vs 实验、因果 vs 相关判断 |

### 2.4 Geometry & Trigonometry（GEO，几何与三角）

| skill slug | 名称 | 定义 |
|---|---|---|
| `geo:area-volume` | Area and volume | 面积/体积公式、复合图形 |
| `geo:lines-angles-triangles` | Lines, angles, and triangles | 平行线角、三角形角关系、相似/全等 |
| `geo:right-triangle-trig` | Right triangles and trigonometry | SOHCAHTOA、特殊角、三角恒等式 |
| `geo:circles` | Circles | 圆方程、圆心半径、弧长扇形面积、切线与弦 |

## 3. 数学模板词典（初版种子，`tpl:` 命名空间）

模板 = 有限且稳定的「题面结构」空间（EVALUATION §6.2：SAT 最接近雅思「子话题」的对象）。种子由 L3 归纳 + 聚类命名维护；`canonical_pattern` 采用符号化范式（变量统一 x/y/z，数字遮蔽 NUM）。

| template slug | 名称 | canonical_pattern |
|---|---|---|
| `tpl:quadratic-vertex-form` | 二次函数顶点式 | `f(x)=a(x-h)^2+k` 求顶点/最值 |
| `tpl:quadratic-factored-roots` | 二次函数根式分解 | `f(x)=(x-r1)(x-r2)` 求零点 |
| `tpl:quadratic-discriminant` | 判别式定根数 | `b^2-4ac` 判定根个数 |
| `tpl:quadratic-zeros-sum-product` | 韦达定理 | 根和/根积 ↔ 系数 |
| `tpl:linear-system-solution` | 二元一次方程组求解 | `a1x+b1y=c1, a2x+b2y=c2` |
| `tpl:linear-system-nsolutions` | 方程组解的个数 | 斜率截距比较判定 0/1/∞ 解 |
| `tpl:linear-slope-intercept` | 斜率截距式 | `y=mx+b` 求 m/b/截距 |
| `tpl:linear-rate-word` | 线性应用题（速率） | 单位速率 × 时间/量 + 初始值 |
| `tpl:linear-x-intercept` | x 截距 | `0=mx+b` 求 x |
| `tpl:percent-change` | 百分比增减 | `new = old × (1 ± p%)` |
| `tpl:percent-compound` | 复合百分比 | 连续两次百分比变化 |
| `tpl:ratio-proportion` | 比例与比例式 | `a:b = c:d` 交叉相乘 |
| `tpl:unit-conversion` | 单位换算 | 复合单位链式换算 |
| `tpl:mean-median` | 均值/中位数计算 | 数据表/频数表求中心 |
| `tpl:boxplot-read` | 箱线图解读 | 五数概括读取 |
| `tpl:scatterplot-bestfit` | 散点图拟合线 | 判方向/预测值 |
| `tpl:two-way-table-prob` | 双表条件概率 | 联合频数表 → P(A\|B) |
| `tpl:probability-complement` | 概率补事件 | `P(A') = 1 - P(A)` |
| `tpl:margin-error-interpret` | 误差边界解读 | margin of error 语义判定 |
| `tpl:exp-growth-decay` | 指数增长/衰减 | `y = a·b^x`（b>1 / 0<b<1） |
| `tpl:radical-eq-isolate` | 根式方程 | 移项平方去根号、验根 |
| `tpl:rational-expr-simplify` | 分式化简 | 通分/约分/限制域 |
| `tpl:circle-equation-center` | 圆方程求圆心半径 | `(x-h)^2+(y-k)^2=r^2` |
| `tpl:circle-arc-sector` | 弧长与扇形 | `arc = r·θ`, `sector = θr²/2` |
| `tpl:right-triangle-sohcahtoa` | 直角三角形三角比 | sin/cos/tan 求边角 |
| `tpl:similar-triangle-ratio` | 相似三角形比例 | 对应边成比例 |
| `tpl:parallel-lines-angles` | 平行线角关系 | 同位角/内错角/同旁内角 |
| `tpl:function-transform` | 函数变换 | `f(x)+k / f(x+k) / -f(x)` 平移反射 |
| `tpl:polynomial-remainder` | 多项式余数 | 因式定理/余数定理 |
| `tpl:area-volume-composite` | 复合图形面积体积 | 加减法拆分 |

## 4. taxonomy 生命周期

- **状态机**：`active`（在用）→ `candidate`（候选，观察期）→ `retired`（退役，保留历史标注）
- **新增路径**：
  1. L3 LLM 标注判 `is_new_skill / is_new_template = true` → 写入 status=candidate，进人工审核队列
  2. 聚类新簇 size ≥ min_cluster_size 且与现有模板质心最大余弦 < 0.75 → 候选模板
  3. 人工审核通过 → active（两周一批）
- **退役**：连续 24 个月零标注的模板 → retired（词表防膨胀，沿用雅思 A9 纪律）
- **金标集**：官方题库 + practice tests 全量复核（官方标签仅作参照）；回忆题分层抽样 ≥50 题/域人工精标

## 5. 与雅思 taxonomy 的差异（迁移改造点）

| 维度 | 雅思 | SAT |
|---|---|---|
| 标注轴数 | 1 维（topic + subtopic 词表） | RW 2 维（domain × qtype）；Math 3 维（domain × skill × template） |
| 域分布 | 涌现变量，需预测 | spec 常数（spec.py 直接引用，B5 基线） |
| 模板层 | 无 | 新增第一公民（有限空间、可统计） |
| L1 规则精度 | 65-75% | Math 预期 80%+（术语判别力强）；RW 中等 |
| L2 特征 | 词袋 | Math 用字符 n-gram（公式无空格分词） |
| 难度标签 | 无 | official / inferred 双源标注 |
| 语境 | region/module/task | region / adaptive_context（MST 路由） |
