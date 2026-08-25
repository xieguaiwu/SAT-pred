# SAT-pred 系统架构设计

> 模块边界、数据流、接口契约、失败降级与扩展方式。
> 依据：EVALUATION.md（迁移评估结论，本文一切取舍以其为准）；taxonomy 定义见 TAXONOMY.md；关键取舍论证见 DESIGN_DECISIONS.md；实施计划见 PLAN.md。
> 参照项目：`~/Desktop/ML/IELTS-composition-pred`（v1.1.0）——工程骨架 60-70% 复用（对应关系见 §3）。

## 0. 产品定位（一句话）

**SAT 技能/模板分析 + 备考覆盖审计 + 趋势雷达**——不押题、不承诺原题命中、不做题库逆向工程；域分布由官方 spec 固定，属引用常数而非预测对象。

三个独立价值支柱：

| 支柱 | 命令 | 依赖假设 | 失败后果 |
|------|------|---------|---------|
| MVP-A 确定性分析（审计面板 + 模板词典） | `sat audit` / `sat templates build` | 无预测假设，仅需结构化题库 | 独立成立，不因雷达失败而受损 |
| MVP-B 趋势雷达（场次粒度） | `sat radar` | 回忆信号可持续 + 存在可预测残余 | kill-criteria 触发 → 自动降级描述性输出 |
| 备考覆盖审计（缺口报告） | `sat audit` | 无 | 独立成立 |

## 1. 总体架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    调度层（cron / CLI）                                  │
│  每场次后 +48h：collect(reddit) + annotate + radar                      │
│  每月 1 号：audit 面板刷新 + 季度报告                                    │
└───────────────┬─────────────────────────────────────────────────────────┘
                │
┌───────────────▼────────────┐  ┌───────────────────┐  ┌──────────────────────────────┐
│ collector                  │─▶│ raw store         │─▶│ pipeline                     │
│ SourceAdapter × N 可插拔   │  │ 不可变快照         │  │ clean（含数学符号归一化）      │
│ question_bank(人工导出)    │  │ raw/{source}/      │  │ dedup（qid=sha1）             │
│ practice_tests / khan /    │  │ {fetch_date}/      │  │ annotate L1→L2→L3 三级标注    │
│ reddit(OAuth) / qas / synth│  │                    │  │ （RW 双维 / Math 三维）        │
└────────────────────────────┘  └───────────────────┘  └──────────────┬────────────────┘
                                                                       │
┌──────────────────────────────────────────────────────────────────────▼──────────┐
│               storage（SQLite 主库 + parquet embedding 缓存）                    │
│  questions / taxonomy / templates / sessions / signals / audits /              │
│  predictions / metrics / variants / raw_fetches                                │
└──────┬───────────────────────┬───────────────────────────┬─────────────────────┘
       │                       │                           │
┌──────▼──────────┐  ┌─────────▼──────────┐  ┌─────────────▼────────────┐
│ audit（MVP-A）   │  │ models（MVP-B）     │  │ eval                     │
│ spec 偏差 z 检验 │  │ radar：R1 场次版    │  │ walk-forward（场次粒度）  │
│ 难度分布统计     │  │ Poisson z +        │  │ 基线 B1-B5（B5=官方 spec）│
│ 覆盖缺口审计     │  │ Theil-Sen + MK     │  │ kill-criteria 裁决        │
│ 模板聚类 + 词典  │  │ 感知难度序列        │  │ 防泄漏 5 条硬约束          │
└──────────────────┘  └─────────┬──────────┘  └─────────────┬────────────┘
                                │                            │
                      ┌─────────▼────────────────────────────▼─────┐
                      │ report                                     │
                      │ 季度报告 = 审计面板 + 雷达区 + 质量声明 + 免责 │
                      │ jinja2/markdown + matplotlib + LLM 叙述      │
                      │ （LLM 失败 → 纯模板；防幻觉数字校验零改动）    │
                      └─────────────────────────────────────────────┘
```

## 2. 模块划分

| 模块 | 职责 | 输入 | 输出 | 技术选型 | 单点失败影响 |
|------|------|------|------|---------|-------------|
| collector | 拉取/导入各源原始数据 | sources.yaml | raw/ 快照 | httpx + 本地文件导入器 | 单源失败不影响其他源 |
| pipeline | 清洗 / 去重 / 三级标注 | raw/ | questions 表 | 规则 + char-ngram NB + L3 API | 阻塞下游（有上次结果兜底） |
| features | 场次计数、数学符号化 embedding 缓存 | questions | features/*.parquet | SentenceTransformer（缺失→模板聚类跳过） | 仅模板聚类受影响 |
| signals | Reddit 场后信号聚合 + 存档快照 | OAuth API | signals 表 + sessions 表 | httpx + L1 规则抽取 | 雷达降级描述性 |
| audit | MVP-A 确定性分析 | questions + taxonomy | audits 表 + 面板数据 | pandas / scipy | 无（离线任务） |
| models | radar（R1 场次版） | features | predictions 表 | scipy / numpy | 单路线失败回退描述模式 |
| eval | 回测 + 基线 + kill 裁决 | predictions + questions | metrics 表 | 自研 harness | 无（离线任务） |
| report | 季度报告生成 | audits + predictions + metrics | reports/YYYY-Qn.md | jinja2 + matplotlib + LLM | LLM 失败 → 模板报告 |

## 3. 与雅思项目（IELTS-composition-pred v1.1.0）的模块对应关系

| 雅思资产 | SAT 对应 | 迁移类型 | 说明 |
|---------|---------|---------|------|
| `src/ielts/config.py` | `src/satpred/config.py` | **直接移植** | 路径/LLM key 环境变量读取逻辑不变 |
| `src/ielts/db.py` | `src/satpred/db.py` | 改造 | schema 全部换（§5 DDL），WAL/integrity_check 保留 |
| `src/ielts/taxonomy.py` | `src/satpred/taxonomy.py` | 改造 | 词表换 SAT 四张（rw_skills/math_skills/math_templates/qtype），状态机保留 |
| `src/ielts/collector/base.py` | `src/satpred/collector/base.py` | **直接移植** | `SourceAdapter/RawQuestion/SourceError` 协议不变；RawQuestion.meta 承载 section/source_type/difficulty |
| `src/ielts/collector/{ielts777,ielts_blog,xhd}.py` | `collector/{question_bank,practice_tests,khan,reddit,qas}.py` | **新增** | SAT 侧无雅思式回忆聚合站；Question Bank = 官方人工导出导入器（合规路径，不碰登录墙） |
| `src/ielts/collector/synth.py` | `src/satpred/collector/synth.py` | 移植改造 | 按 SAT taxonomy + spec 权重采样生成合成题 |
| `src/ielts/pipeline/clean.py` | `src/satpred/pipeline/clean.py` | 改造 | 新增数学符号归一化（变量统一 x、数字遮蔽 NUM） |
| `src/ielts/pipeline/annotate.py` | `src/satpred/pipeline/annotate.py` | 改造 | 三级标注保留；RW 双维（domain+qtype）、Math 三维（domain+skill+template）；L2 数学用字符 n-gram；官方标签行跳过标注 |
| `src/ielts/features/monthly.py` | `src/satpred/features/{embed.py,session_counts.py}` | 改造 | 月计数→场次计数；embedding 前加符号化预处理 |
| `src/ielts/models/base.py` | `src/satpred/models/base.py` | **直接移植** | `RouteModel/Prediction/RisingItem`；Prediction 增 `mode: predictive|descriptive` 字段 |
| `src/ielts/models/r0.py` | `src/satpred/spec.py` + 审计模块 | 改造 | 域级预测平凡化 → spec 常数直接引用（B5）；Dirichlet 平滑降级为审计内技能频率平滑 |
| `src/ielts/models/r1.py` | `src/satpred/models/radar.py` | **直接移植**（时间轴换场次） | Poisson z + Theil-Sen + MK 全套；计数对象换技能/模板提及次数；min_recent_count/EWMA 重调 |
| `src/ielts/models/r2.py` | （删除） | **砍掉** | 外部滞后信号在 SAT 无机制（EVALUATION §8）；signals 表与快照纪律保留，供 MVP-C 条件触发 |
| `src/ielts/signals/trends.py` | `src/satpred/signals/reddit.py` | 改造 | Reddit 场后讨论聚合 + 感知难度信号；存档快照纪律（pulled_at + snapshot_id）保留 |
| `src/ielts/eval/backtest.py` | `src/satpred/eval/{backtest.py,baselines.py,kill.py}` | 改造 | 循环单位月→场次；**新增 B5 官方 spec 基线**；新增 kill-criteria 裁决器 |
| `src/ielts/report/render.py` | `src/satpred/report/render.py` | 移植改造 | 模板改审计面板 + 雷达区；数据质量声明 + 合规声明升级 |
| `src/ielts/report/llm.py` | `src/satpred/report/llm.py` | **直接移植** | 防幻觉数字校验三重护栏零改动（A7 资产） |
| `src/ielts/cli.py` | `src/satpred/cli.py` | 改造 | 命令集换 `sat collect/annotate/audit/templates/radar/backtest/report/quality/sessions` |
| `src/ielts/eval/backtest.py`（8 指标） | 同左 | 移植 | top-1/top-3/KL/Brier/ECE 作用于技能分布；P@5/R@5 作用于模板升温榜 |
| —（无对应） | `src/satpred/audit/{freq,spec_deviation,difficulty,coverage,templates}.py` | **新增** | MVP-A 核心，雅思无此产品面 |
| —（无对应） | `src/satpred/eval/kill.py` | **新增** | kill-criteria 裁决器，雅思无此需求 |

## 4. 数据流（含失败路径）

```
[question_bank 人工导出] [practice tests] [khan] [qas 历史] ──import──▶ [raw/ 快照]
[reddit OAuth 讨论流] ──fetch──▶ [raw/ 快照] + [signals 表(存档快照)] + [sessions 表(感知难度)]
        │                                     │
        │ reddit 限流/403:                     │ 页面被删/导出文件丢失:
        │ 跳过该场次, 雷达降级描述性            │ 快照仍在, 可重解析
        ▼                                     ▼
  报告注明「雷达为描述性」            [pipeline: clean → dedup → annotate]
                                              │
                                              ▼
                              [questions] ──▶ [audit] ──▶ 审计面板(MVP-A)
                                  │                └──▶ [templates] 模板词典
                                  │
                                  ├─▶ [features 场次计数] ──▶ [models/radar] ──▶ [predictions]
                                  │                                        │
                                  └─▶ [eval: walk-forward + B1-B5] ◀────────┘
                                              │
                                              ▼
                                       [kill 裁决] ── 败 → mode=descriptive（雷达降级）
                                              │ 胜 → mode=predictive
                                              ▼
                                       [report] ──▶ 季度报告
```

## 5. 存储设计（完整 DDL）

SQLite 主库 `data/satpred.db`（WAL 模式、foreign_keys=ON）。parquet 缓存：`data/features/embeddings-{model_version}.parquet`（qid + dim_0..383）、`data/features/session_skill_counts.parquet`（session × skill 计数矩阵）。

```sql
-- 核心题库表：官方/练习/回忆/合成四类数据统一落此表
CREATE TABLE IF NOT EXISTS questions (
  qid TEXT PRIMARY KEY,              -- sha1(normalized_text)[:16]，精确去重
  section TEXT NOT NULL,             -- rw | math
  exam_date TEXT NOT NULL,           -- ISO 8601；回忆题=场次日期；官方题库项=导出日期或 NULL 记为 ''
  date_precision TEXT,               -- day | month | year | unknown
  region TEXT,                       -- US | INTL | APAC | EU | GLOBAL | UNKNOWN
  source_type TEXT NOT NULL,         -- official | practice | khan | qas | recall | third_party | synth
  domain TEXT,                       -- II/CS/EI/SEC | ALG/ADV/PSDA/GEO（NULL=未标注）
  skill TEXT,                        -- 受控词表 slug（taxonomy kind=rw_skill|math_skill）
  qtype TEXT,                        -- RW 题型（Math 为 NULL）
  template_id TEXT,                  -- Math 模板 slug（可空）
  difficulty TEXT,                   -- easy | medium | hard
  difficulty_source TEXT,            -- official | inferred（回忆题难度有系统偏差，必须标注）
  adaptive_context TEXT,             -- module1 | module2-hard | module2-easy | unknown
  text_en TEXT NOT NULL,             -- 归一化题干（数学已符号化）
  options_json TEXT,                 -- 选项文本 JSON 数组（**不含答案键**，见 DESIGN_DECISIONS D-5）
  text_orig TEXT,                    -- 原始文本（未归一化）
  source TEXT,                       -- 源列表 JSON（多源互证合并）
  source_url TEXT,
  recall_quality TEXT,               -- HIGH | MED | LOW
  annotated_by TEXT,                 -- official | rule | nb | llm | human（official=官方标签，跳过标注流水线）
  collected_at TEXT NOT NULL
);

-- 场次表：真实考试日期元数据 + 感知难度聚合
CREATE TABLE IF NOT EXISTS sessions (
  exam_date TEXT PRIMARY KEY,
  region TEXT NOT NULL,
  exam_type TEXT,                    -- sat | psat | school_day
  n_questions INTEGER DEFAULT 0,     -- 结构化题目数
  n_recalls INTEGER DEFAULT 0,       -- 回忆信号条数
  perceived_difficulty REAL,         -- 场次感知难度分 0-1（reddit 聚合，可空）
  perceived_difficulty_votes INTEGER DEFAULT 0,
  updated_at TEXT
);

-- taxonomy：四张词表合一（kind 区分）
CREATE TABLE IF NOT EXISTS taxonomy (
  term TEXT PRIMARY KEY,             -- slug，如 alg:linear-eq-1var / tpl:quadratic-vertex-form
  parent TEXT,                       -- 域代码或空
  kind TEXT NOT NULL,                -- domain | rw_skill | math_skill | math_template | qtype
  status TEXT NOT NULL,              -- active | candidate | retired
  added_at TEXT,
  added_by TEXT
);

-- 模板词典（聚类命名产物；种子见 TAXONOMY §3）
CREATE TABLE IF NOT EXISTS templates (
  template_id TEXT PRIMARY KEY,      -- tpl:xxx
  section TEXT NOT NULL,             -- math（RW 模板后续扩展）
  domain TEXT NOT NULL,
  name TEXT NOT NULL,
  canonical_pattern TEXT,            -- 符号化范式（变量统一、数字遮蔽）
  seed_exemplars TEXT,               -- 种子题 qid JSON 数组
  status TEXT NOT NULL,              -- active | candidate | retired
  added_at TEXT,
  added_by TEXT
);

-- 场次级信号（存档快照纪律：回测只用预测时点已拉取的快照）
CREATE TABLE IF NOT EXISTS signals (
  signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
  exam_date TEXT NOT NULL,
  signal_type TEXT NOT NULL,         -- skill_mention | template_mention | perceived_difficulty
  key TEXT NOT NULL,                 -- skill/template slug 或 '__difficulty__'
  value REAL NOT NULL,
  pulled_at TEXT NOT NULL,
  snapshot_id TEXT NOT NULL,         -- 防回溯修订
  UNIQUE (exam_date, signal_type, key, snapshot_id)
);

-- 审计结果落盘（可复现、可追溯）
CREATE TABLE IF NOT EXISTS audits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  audit_type TEXT NOT NULL,          -- spec_deviation | difficulty_stats | coverage_gap | template_freq
  section TEXT NOT NULL,
  computed_at TEXT NOT NULL,
  params_json TEXT,
  payload_json TEXT NOT NULL
);

-- 预测与指标（复用雅思表结构，target_month → target_session）
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model TEXT,
  version TEXT,
  target_session TEXT,
  mode TEXT,                         -- predictive | descriptive（kill 裁决结果，必填）
  payload JSON,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model TEXT,
  eval_window TEXT,
  metric TEXT,
  value REAL,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS variants (
  qid TEXT,
  variant_qid TEXT,
  similarity REAL,
  PRIMARY KEY (qid, variant_qid)
);

CREATE TABLE IF NOT EXISTS raw_fetches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT,
  fetched_at TEXT,
  raw_path TEXT,
  n_items INTEGER,
  status TEXT
);

CREATE INDEX IF NOT EXISTS idx_q_exam_date ON questions(exam_date);
CREATE INDEX IF NOT EXISTS idx_q_section_domain ON questions(section, domain);
CREATE INDEX IF NOT EXISTS idx_q_skill ON questions(skill);
CREATE INDEX IF NOT EXISTS idx_q_template ON questions(template_id);
CREATE INDEX IF NOT EXISTS idx_q_source_type ON questions(source_type);
CREATE INDEX IF NOT EXISTS idx_sig_session ON signals(exam_date, signal_type);
```

## 6. 接口设计

### 6.1 源适配器协议（collector/base.py，雅思协议直接移植）

```python
@dataclass
class RawQuestion:
    source: str
    source_url: str
    fetched_at: str
    raw_text: str
    raw_html_path: Path | None
    exam_date_hint: str | None
    section_hint: str | None        # "rw" | "math" | None   ← SAT 新增
    meta: dict                      # {"source_type": "official", "difficulty": "hard",
                                    #  "difficulty_source": "official", "region": ...,
                                    #  "adaptive_context": ..., "recall_quality": ...}

class SourceAdapter(Protocol):
    name: str
    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]: ...
    # 单源失败必须抛 SourceError，由调用方隔离，不吞掉
```

sources.yaml（新源 = 实现 adapter + 注册一行）：

```yaml
- name: question-bank
  enabled: true
  schedule: manual          # 人工导出后导入；合规路径，不碰登录墙
  adapter: satpred.collector.question_bank.QuestionBankAdapter
  export_dir: data/imports/question_bank   # 官方导出 JSON/CSV 落此目录
- name: practice-tests
  enabled: true
  schedule: manual
  adapter: satpred.collector.practice_tests.PracticeTestsAdapter
  export_dir: data/imports/practice_tests
- name: khan
  enabled: false            # 默认关闭：练习题≠真题，分布有机构偏差
  adapter: satpred.collector.khan.KhanAdapter
- name: qas
  enabled: true
  schedule: manual          # 纸笔时代历史题集（2016-2023），一次性补历史
  adapter: satpred.collector.qas.QasAdapter
  export_dir: data/imports/qas
- name: reddit
  enabled: true
  schedule: post-exam+48h   # OAuth 合规采集；匿名 403 已实测
  adapter: satpred.collector.reddit.RedditAdapter
  subreddit: SAT
  max_comments: 2000
- name: synth
  enabled: false
  adapter: satpred.collector.synth.SynthAdapter
```

### 6.2 模型接口（models/base.py，雅思协议直接移植 + mode 字段）

```python
class RouteModel(Protocol):
    name: str                                   # "radar"
    def fit(self, questions: pd.DataFrame,
            signals: pd.DataFrame | None) -> None: ...
    def predict(self, session: str) -> Prediction: ...

@dataclass
class Prediction:
    dist: dict[str, float]                      # skill → 概率（回忆提及分布）
    rising: list[RisingItem]                    # 模板/技能升温榜
    ci: dict[str, tuple[float, float]]          # bootstrap 90% CI（禁裸点估计）
    mode: str                                   # "predictive" | "descriptive"
    meta: dict

@dataclass
class RisingItem:
    key: str
    score: float
    recent_count: int
    trend_t: float
    evidence: dict
```

### 6.3 审计接口（audit/，MVP-A 新增）

```python
# audit/freq.py
def skill_freq_table(conn, section: str) -> pd.DataFrame
    # 列: [domain, skill, n, freq]，freq 为该域内占比

# audit/spec_deviation.py
def spec_deviation(conn, section: str, cfg) -> dict
    # 域级: z_k = (freq_k - spec_k)/sqrt(spec_k(1-spec_k)/N)，|z|>=threshold → flag
    # 技能级: 域内均匀分配为期望（官方不公布 per-skill 比例，假设须在报告声明）
    # 返回 {"rows": [...], "alpha": 0.05, "threshold": 2.0, "n": N}

# audit/difficulty.py
def difficulty_stats(conn, section: str) -> dict
# audit/coverage.py
def coverage_gaps(conn, section: str, cfg) -> dict
    # {"uncovered_skills": [...], "low_freq_skills": [...], "practice_missing": [...]}
# audit/templates.py
def build_template_clusters(conn, cfg) -> dict   # embedding→HDBSCAN→命名→落 templates 表
def template_freq_table(conn) -> pd.DataFrame
```

### 6.4 kill-criteria 裁决接口（eval/kill.py，MVP-B 新增）

```python
def decide_mode(model_agg: dict, baseline_agg: dict,
                n_eval_sessions: int, cfg: dict) -> tuple[str, dict]:
    # 返回 ("predictive"|"descriptive", {"reasons": [...], "top1_gain_pp": float, ...})
```

### 6.5 CLI 接口

```
sat collect    [--source NAME] [--since DATE] [--synth]
sat annotate   [--section rw|math] [--use-l3]
sat audit      [--section rw|math|all] [--format md|json]     # MVP-A 面板
sat templates  build [--section math] [--min-cluster-size N]  # 模板聚类+词典
sat radar      [--session YYYY-MM] [--no-llm]                 # MVP-B 场次雷达
sat backtest   --route radar --from YYYY-MM --to YYYY-MM [--show]
sat report     [--period monthly|quarterly] [--month YYYY-MM] # 默认季度
sat quality                                                    # 数据质量报告
sat sessions   ls [--region US]                                # 场次清单
```

各命令行为：

| 命令 | 行为 |
|------|------|
| `sat collect` | 加载 sources.yaml 启用源 → adapter.fetch → clean_raw → qid 去重（多源合并 source 列表）→ 入库 → 对新增行跑标注（use_l3=False 默认）。单源 SourceError 跳过并提示，不影响其余源 |
| `sat annotate` | 对 questions 中 annotated_by IS NULL 的行执行 L1→L2→L3 流水线（`--use-l3` 时启用 LLM，失败回退 L2→L1→fallback） |
| `sat audit` | 读取 questions + taxonomy → spec 偏差 z 检验、难度分布、覆盖缺口 → 写 audits 表 → 输出面板（md/json） |
| `sat templates build` | 数学题符号化 → embedding → HDBSCAN → 命名 → 写 templates 表 + 回填 questions.template_id；新簇余弦 <0.75 → candidate 待人工审核 |
| `sat radar` | 加载 recall 数据 → 检查 K2（近 2 场次信号充足性）与 K3（评估样本）→ RadarModel.predict → mode 标注 → 输出升温榜 + 分布（附 CI） |
| `sat backtest` | walk-forward：fit(场次前数据) → predict(场次) → 与实际对比 → 指标聚合 + B1-B5 基线对照 → kill 裁决 → 打印 mode |
| `sat report` | 组装季度报告：审计面板 + 雷达区（mode 决定措辞）+ 质量声明 + 回测成绩卡 + 免责声明 |
| `sat quality` | n_questions by source_type、标注覆盖率、多源互证率、金标抽检状态 |
| `sat sessions ls` | 场次清单（日期、地区、回忆量、感知难度） |

### 6.6 配置（config.yaml）

```yaml
paths:
  raw_dir: data/raw
  db_path: data/satpred.db
  features_dir: data/features
  reports_dir: reports

spec:                        # 官方规格常数（spec.py 的 YAML 化镜像；以 spec.py 为准）
  as_of: "2026-08"
  rw:  {II: 0.26, CS: 0.28, EI: 0.20, SEC: 0.26}
  math: {ALG: 0.35, ADV: 0.35, PSDA: 0.15, GEO: 0.15}

audit:
  z_threshold: 2.0           # spec 偏差 z 检验显著门槛
  alpha: 0.05
  min_n_per_domain: 30       # 域级审计最低样本
  low_freq_threshold: 0.03   # 覆盖率缺口阈值（技能占比低于此 → low_freq）
  skill_equal_split_assumption: true   # 技能级期望=域内均匀分配（报告须声明）

templates:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  min_cluster_size: 5
  new_template_cos_threshold: 0.75
  min_samples_for_cluster: 200     # 题库数学题 < 200 → 只跑种子词表 L1 匹配，不聚类

radar:
  ewma_halflife_sessions: 6
  trend_window_sessions: 14        # ≈2 年场次
  rising_topk: 5
  min_recent_count: 3              # 近 3 场次提及门槛
  w_z: 0.4
  w_tau: 0.4
  w_mk: 0.2
  dirichlet_alpha: 2.0             # 技能分布 Dirichlet 平滑
  n_bootstrap: 200

kill:                        # kill-criteria 阈值（DESIGN_DECISIONS D-3）
  min_eval_sessions: 10
  top1_gain_pp: 3.0          # top-1 须超最强基线 +3pp
  p_at5_gain_pp: 5.0         # 或 P@5 +5pp
  min_sessions_per_2_months: 1   # K2：2 个月内 ≥1 场次有 ≥min_mentions 条回忆
  min_mentions: 3

backtest:
  eval_start: "2025-03"
  eval_end: "2026-06"

llm:
  provider: ""               # deepseek | glm | openai；key 走环境变量，绝不入库
  base_url: ""
  model: ""
  monthly_call_budget: 1000

report:
  disclaimer: "本系统输出为统计分析与趋势估计，基于官方样题与考生回忆等数据，存在回忆偏差与样本偏差。域占比引用 College Board 官方规格。输出仅供备考范围规划参考，不构成任何形式的考试内容承诺或押题。"
```

## 7. kill-criteria 机制（MVP-B 内置自毁开关）

| 编号 | 触发条件 | 动作 | 依据 |
|------|---------|------|------|
| **K1** | walk-forward（≥10 个评估场次）下，radar 技能分布 top-1 相对最强基线（B1/B2/B3/B5-skill）增益 < +3pp **且** 模板升温榜 P@5 增益 < +5pp | `predictions.mode=descriptive`；报告雷达区标注「描述性趋势展示，无预测声明」 | EVALUATION §11.2/§11.3-2 |
| **K2** | 连续 2 个月内 reddit 管道产出 <1 个场次（每场次 <3 条技能提及） | 雷达停止产出（报告无雷达区），审计面板不受影响 | EVALUATION §7.2（数据致命约束） |
| **K3** | 评估场次 <10（场次粒度 2 年 ≈ 14 点，功效不足） | 不跑回测；radar 强制 descriptive | EVALUATION §10（评估期设计） |

域级分布永不作为预测输出（B5 即 spec 常数，直接引用）；K1 的 top-1 比较对象为**技能级**分布。裁决器 `eval/kill.py:decide_mode` 是唯一裁决入口，radar 命令与报告都必须消费其结果。

## 8. 失败降级矩阵

设计原则同雅思：**任何单点失败都不阻断产出**，只降低质量并在报告头部声明；降级路径每季度干跑一次。

| 故障 | 检测方式 | 降级动作 | 报告标注 |
|------|---------|---------|---------|
| 数据源不可达 | HTTP 5xx / 超时 >30s / 导入文件缺失 | 跳过该源，其余源继续 | 「数据截至 X」 |
| Question Bank 导出缺失 | export_dir 无文件 | 仅用 practice tests + QAS + Khan | 「官方题库缺失，审计样本降级」 |
| Reddit 限流/403 | 429 / 403 / OAuth 失败 | 该场次信号缺档；连续 2 月 → K2 触发雷达降级 | 「雷达为描述性/未产出」 |
| LLM API 失败 | 重试 3 次失败 | 标注回退 L2；报告回退纯模板 | 「标注置信降低」 |
| embedding 模型缺失 | 启动自检 import 失败 | 模板聚类跳过（仅种子词表匹配） | 「聚类未执行」 |
| DB 损坏 | PRAGMA integrity_check | 从 raw/ 全量幂等重建 | 重建日志附报告 |
| 回忆偏差 | 难题/错题被不成比例回忆 | 官方题库先验加权、只报 CI、报告注明偏差方向 | 「回忆样本存在系统偏差」 |
| 回测样本不足 | 评估场次 <10 | 不跑回测，radar 强制 descriptive（K3） | 「小样本，结论谨慎」 |

## 9. 报告结构（季度，默认交付物）

1. **审计面板（MVP-A）**：四域频率 vs 官方 spec（z 值 + flag 表）；域内技能频率表；难度分布（Easy/Med/Hard × 域，official/inferred 分列）；备考覆盖缺口清单（未覆盖技能、低频技能、practice tests 缺失技能）
2. **模板词典摘要**：模板频率表 + 新增候选模板（待审核）
3. **雷达区（MVP-B）**：mode 声明（predictive/descriptive/未产出 + 触发理由）；技能提及分布（附 90% CI）；模板升温榜 top-5（rank 区间 + 证据链）；感知难度时序
4. **回测成绩卡**：radar vs B1-B5 近 12 场滚动指标 + kill 裁决记录
5. **数据质量声明**：各源题数、标注覆盖率、多源互证率、金标抽检状态、数据截止日
6. **合规与免责声明**（固定文案；明确排除押题/原题预测/题库逆向工程）

## 10. 部署形态

| 形态 | 适用 | 配置要求 | 说明 |
|------|------|---------|------|
| 本机 cron | 开发 / 个人使用 | 任意 4 核 16GB | 场次后 collect+annotate+radar；每月 1 号 audit+report |
| 轻量 VPS | 持续运行 | 2C4G，¥30-60/月 | 全流程（radar 无外部信号依赖，轻量） |
| GPU 按需租用 | 模板聚类重跑 | 4090，~¥2/小时 | embedding 批量重算时按需租用，不常驻 |

## 11. 合规边界（架构级约束）

1. **不存答案键**：`options_json` 不含正确答案；L3 标注 prompt 不要求输出答案（DESIGN_DECISIONS D-5）
2. **不逆推 item bank**：不收集泄露真题、不做题库重建、不按场次还原完整卷面；模板聚类只产出「题面结构范式」而非题目复刻
3. **不碰登录墙**：Question Bank 仅走人工导出导入（educator 账号合规使用），无自动化抓取代码路径
4. **Reddit 合规**：OAuth 官方 API + 遵守 API 条款与速率限制；只聚合统计信号，不全文存档用户评论（raw 快照仅存抽取后的结构化摘要）
5. 免责声明与雅思版同规格，并显式声明「域分布由官方 spec 固定，无预测价值」
