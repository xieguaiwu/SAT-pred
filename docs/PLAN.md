# SAT-pred 实施计划（MVP-A + MVP-B）

> **For agentic workers:** 按本计划任务逐项实施。步骤用 checkbox（`- [ ]`）跟踪。**假设执行者对本代码库零上下文**：每个任务自带全部所需代码、测试与验证命令，不依赖其他任务文本。任务按序执行，每任务完成后跑 Gate Function 命令，全部通过才进入下一任务。

**Goal:** 在 `~/Desktop/ML/SAT-pred/` 从零构建 SAT 考试分析系统 v0.1.0：MVP-A 确定性分析（技能频率 vs 官方 spec 审计、难度分布、数学模板聚类、备考覆盖缺口）+ MVP-B 场次粒度趋势雷达（内置 kill-criteria）。

**Vision:** SAT-pred 长期规划 阶段 1/3（目标 G1：工程骨架移植；G2：MVP-A 审计面板；G3：MVP-B 雷达 + kill 裁决）。阶段 2 = MVP-C 外部信号实验（仅当 G3 显示残余可预测信号，条件触发）；阶段 3 = 产品化（Web 面板/持续调度/多考区）。本计划交付阶段 1 全部三目标。

**Architecture:** 复用 IELTS-composition-pred 工程骨架（SourceAdapter 协议、三级标注、注册制模型、walk-forward 回测、LLM 防幻觉、降级矩阵），替换 taxonomy/schema/模型目标为 SAT 版本。数据层以官方人工导出 + practice tests 为主（审计），Reddit OAuth 讨论流为辅（雷达）。`src/satpred/` 包布局：collector / pipeline / features / models / eval / audit / signals / report + cli/config/db/taxonomy/spec。

**Tech Stack:** Python ≥3.10；click（CLI）、PyYAML、pandas、numpy、scipy、httpx、jinja2、matplotlib（报告）；SQLite（主库）+ parquet（embedding 缓存）；可选依赖 sentence-transformers / umap-learn / hdbscan（缺失时自动降级）；pytest ≥8。

**Spec:** `docs/ARCHITECTURE.md`（架构与 DDL）、`docs/DESIGN_DECISIONS.md`（取舍与 kill 阈值）、`docs/TAXONOMY.md`（taxonomy 事实源）、`docs/EVALUATION.md`（迁移评估结论）。执行者开工前先读这四份。

## Global Constraints

1. 工作目录：`~/Desktop/ML/SAT-pred/`（所有命令在项目根目录执行；`python -m pytest` 而非 `pytest`，保证 cwd 稳定）。
2. Python ≥3.10，语法不得用 3.11+ 特性。`from __future__ import annotations` 每个模块顶部。
3. 包名 `satpred`，源码在 `src/satpred/`；测试在 `tests/`；CLI 入口 `sat = satpred.cli:main`。
4. LLM API key 只从环境变量读取（`DEEPSEEK_API_KEY`/`GLM_API_KEY`/`OPENAI_API_KEY`），绝不写入代码、配置或数据库。测试不得发起真实网络请求（httpx 一律 monkeypatch）。
5. **合规红线**：任何代码/数据不存储答案键（answer key）；Question Bank 只导入人工导出文件，不实现登录/抓取逻辑；Reddit 只经 OAuth 官方 API，raw 快照只存结构化摘要。违反即返工。
6. 每个任务完成后 commit（信息格式 `feat: <任务名>`）；git 仓库已在项目根初始化（若无则 `git init`）。
7. 数值纪律：报告中所有点估计必须附 90% CI 或排名区间（禁裸点估计）。
8. `qid = sha1(normalize_text(text, section))[:16]`；同一 qid 多源出现时合并 source 列表。
9. 配置数值从 spec 逐字复制：spec 比例（II .26/CS .28/EI .20/SEC .26；ALG .35/ADV .35/PSDA .15/GEO .15）、kill 阈值（min_eval_sessions=10、top1_gain_pp=3.0、p_at5_gain_pp=5.0、min_sessions_per_2_months=1、min_mentions=3）。
10. 每步 Gate 命令输出必须真实跑过（截图/文本留档），禁止伪造验证结果。

---

## Phase 0：脚手架

### Task 1: 项目脚手架与配置加载

**Files:**
- Create: `pyproject.toml`
- Create: `config.yaml`
- Create: `sources.yaml`
- Create: `models.yaml`
- Create: `src/satpred/__init__.py`
- Create: `src/satpred/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: 无（首任务）
- Produces:
  - `Config` dataclass（`src/satpred/config.py`）：属性 `root: Path`、`data: dict`、`sources: list[dict]`、`models: list[dict]`、`raw_dir/db_path/features_dir/reports_dir: Path`、方法 `section(name: str) -> dict`、`ensure_dirs() -> None`
  - `load_config(root: str | Path | None = None) -> Config`
  - `llm_api_key(cfg: Config) -> str | None`

- [ ] **Step 1: 写失败测试**

`tests/test_config.py`：

```python
"""config.py 测试：根目录发现、路径解析、API key 环境变量读取。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from satpred.config import Config, load_config, llm_api_key


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_discover_root(tmp_path, monkeypatch):
    # 在子目录运行也能向上找到含 config.yaml 的根目录
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    cfg = load_config(str(_root()))
    assert cfg.root == _root().resolve()


def test_paths_absolute():
    cfg = load_config(str(_root()))
    assert cfg.db_path == _root() / "data" / "satpred.db"
    assert cfg.raw_dir == _root() / "data" / "raw"
    assert cfg.features_dir == _root() / "data" / "features"
    assert cfg.reports_dir == _root() / "reports"


def test_llm_key_from_env(monkeypatch):
    cfg = Config(root=Path("."), data={"llm": {"provider": "deepseek"}},
                 sources=[], models=[])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-123")
    assert llm_api_key(cfg) == "sk-test-123"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert llm_api_key(cfg) is None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'satpred'`）

- [ ] **Step 3: 写最小实现**

`pyproject.toml`：

```toml
[project]
name = "satpred"
version = "0.1.0"
description = "SAT 技能/模板分析 + 备考覆盖审计 + 趋势雷达（非押题工具）"
requires-python = ">=3.10"
dependencies = [
  "click>=8.1",
  "pyyaml>=6.0",
  "pandas>=2.0",
  "numpy>=1.24",
  "scipy>=1.10",
  "httpx>=0.27",
  "jinja2>=3.1",
  "matplotlib>=3.7",
]

[project.optional-dependencies]
embed = ["sentence-transformers>=2.7"]
cluster = ["umap-learn>=0.5", "hdbscan>=0.8"]
dev = ["pytest>=8.0"]

[project.scripts]
sat = "satpred.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

`src/satpred/__init__.py`：

```python
"""SAT 考试分析系统：审计 + 雷达（非押题工具）。"""
__version__ = "0.1.0"
```

`src/satpred/config.py`：

```python
"""配置加载：config.yaml / sources.yaml / models.yaml → 对象。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    root: Path
    data: dict[str, Any]
    sources: list[dict[str, Any]]
    models: list[dict[str, Any]]

    @property
    def raw_dir(self) -> Path:
        return self.root / self.data["paths"]["raw_dir"]

    @property
    def db_path(self) -> Path:
        return self.root / self.data["paths"]["db_path"]

    @property
    def features_dir(self) -> Path:
        return self.root / self.data["paths"]["features_dir"]

    @property
    def reports_dir(self) -> Path:
        return self.root / self.data["paths"]["reports_dir"]

    def section(self, name: str) -> dict[str, Any]:
        return self.data.get(name, {})

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.features_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(root: str | Path | None = None) -> Config:
    """从项目根目录加载全部 YAML 配置。root 缺省时向上查找含 config.yaml 的目录。"""
    root = Path(root) if root else _discover_root()
    data = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    sources = yaml.safe_load((root / "sources.yaml").read_text(encoding="utf-8")) or []
    models = yaml.safe_load((root / "models.yaml").read_text(encoding="utf-8")) or []
    return Config(root=root.resolve(), data=data, sources=sources, models=models)


def _discover_root() -> Path:
    cur = Path.cwd().resolve()
    for d in [cur, *cur.parents]:
        if (d / "config.yaml").exists():
            return d
    raise FileNotFoundError("config.yaml not found in cwd or any parent directory")


def llm_api_key(cfg: Config) -> str | None:
    """LLM API key 只从环境变量读取，绝不入库。"""
    provider = cfg.section("llm").get("provider", "")
    key_env = {
        "deepseek": "DEEPSEEK_API_KEY",
        "glm": "GLM_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider, "")
    return os.environ.get(key_env) or None
```

`config.yaml`（内容 = ARCHITECTURE.md §6.6 全文，逐字复制，不要改数值）：

```yaml
paths:
  raw_dir: data/raw
  db_path: data/satpred.db
  features_dir: data/features
  reports_dir: reports

spec:
  as_of: "2026-08"
  rw:  {II: 0.26, CS: 0.28, EI: 0.20, SEC: 0.26}
  math: {ALG: 0.35, ADV: 0.35, PSDA: 0.15, GEO: 0.15}

audit:
  z_threshold: 2.0
  alpha: 0.05
  min_n_per_domain: 30
  low_freq_threshold: 0.03
  skill_equal_split_assumption: true

templates:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  min_cluster_size: 5
  new_template_cos_threshold: 0.75
  min_samples_for_cluster: 200

radar:
  ewma_halflife_sessions: 6
  trend_window_sessions: 14
  rising_topk: 5
  min_recent_count: 3
  w_z: 0.4
  w_tau: 0.4
  w_mk: 0.2
  dirichlet_alpha: 2.0
  n_bootstrap: 200

kill:
  min_eval_sessions: 10
  top1_gain_pp: 3.0
  p_at5_gain_pp: 5.0
  min_sessions_per_2_months: 1
  min_mentions: 3

backtest:
  eval_start: "2025-03"
  eval_end: "2026-06"

llm:
  provider: ""
  base_url: ""
  model: ""
  monthly_call_budget: 1000

report:
  disclaimer: "本系统输出为统计分析与趋势估计，基于官方样题与考生回忆等数据，存在回忆偏差与样本偏差。域占比引用 College Board 官方规格。输出仅供备考范围规划参考，不构成任何形式的考试内容承诺或押题。"
```

`sources.yaml`：

```yaml
- name: question-bank
  enabled: true
  schedule: manual
  adapter: satpred.collector.question_bank.QuestionBankAdapter
  export_dir: data/imports/question_bank
- name: practice-tests
  enabled: true
  schedule: manual
  adapter: satpred.collector.practice_tests.PracticeTestsAdapter
  export_dir: data/imports/practice_tests
- name: qas
  enabled: true
  schedule: manual
  adapter: satpred.collector.qas.QasAdapter
  export_dir: data/imports/qas
- name: reddit
  enabled: true
  schedule: post-exam+48h
  adapter: satpred.collector.reddit.RedditAdapter
  subreddit: SAT
  max_comments: 2000
- name: synth
  enabled: false
  adapter: satpred.collector.synth.SynthAdapter
```

`models.yaml`：

```yaml
- name: radar
  enabled: true
  class: satpred.models.radar.RadarModel
  description: "R1 场次版趋势雷达：Poisson z + Theil-Sen + Mann-Kendall（kill 裁决决定 predictive/descriptive）"
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pip install -e ".[dev]"` 然后 `python -m pytest tests/test_config.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add pyproject.toml config.yaml sources.yaml models.yaml src/satpred/__init__.py src/satpred/config.py tests/test_config.py
git commit -m "feat: 项目脚手架与配置加载"
```

### Task 2: 官方 spec 常数模块

**Files:**
- Create: `src/satpred/spec.py`
- Test: `tests/test_spec.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `RW_DOMAINS = ["II", "CS", "EI", "SEC"]`；`MATH_DOMAINS = ["ALG", "ADV", "PSDA", "GEO"]`
  - `RW_SPEC: dict[str, float]`；`MATH_SPEC: dict[str, float]`；`SPEC_AS_OF = "2026-08"`
  - `domains_for(section: str) -> list[str]`（"rw" → RW_DOMAINS，"math" → MATH_DOMAINS，其他值抛 `ValueError`）
  - `spec_for(section: str) -> dict[str, float]`（返回副本，禁止调用方原地修改常数）
  - `RW_DOMAIN_LABELS: dict[str, str]`、`MATH_DOMAIN_LABELS: dict[str, str]`（报告用全称）

- [ ] **Step 1: 写失败测试**

`tests/test_spec.py`：

```python
"""spec.py 测试：官方比例常数完整性。"""
from __future__ import annotations

import pytest

from satpred.spec import (MATH_DOMAINS, MATH_SPEC, RW_DOMAINS, RW_SPEC,
                          domains_for, spec_for)


def test_spec_sums_to_one():
    assert abs(sum(RW_SPEC.values()) - 1.0) < 1e-9
    assert abs(sum(MATH_SPEC.values()) - 1.0) < 1e-9


def test_domains_and_keys_align():
    assert set(RW_SPEC) == set(RW_DOMAINS)
    assert set(MATH_SPEC) == set(MATH_DOMAINS)


def test_domains_for_and_immutability():
    assert domains_for("rw") == RW_DOMAINS
    assert domains_for("math") == MATH_DOMAINS
    d = spec_for("math")
    d["ALG"] = 0.99  # 修改副本不得影响常数
    assert MATH_SPEC["ALG"] == 0.35
    with pytest.raises(ValueError):
        domains_for("verbal")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_spec.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/spec.py`：

```python
"""College Board 官方测试规格常数（B5 基线数据源）。

数值以 CB 官网当期规格为准（EVALUATION §5）；spec_as_of 记录取值日期。
域级分布是设计常数：只引用、不预测（DESIGN_DECISIONS D-12）。
"""
from __future__ import annotations

SPEC_AS_OF = "2026-08"

RW_DOMAINS = ["II", "CS", "EI", "SEC"]
MATH_DOMAINS = ["ALG", "ADV", "PSDA", "GEO"]

RW_SPEC: dict[str, float] = {"II": 0.26, "CS": 0.28, "EI": 0.20, "SEC": 0.26}
MATH_SPEC: dict[str, float] = {"ALG": 0.35, "ADV": 0.35, "PSDA": 0.15, "GEO": 0.15}

RW_DOMAIN_LABELS = {
    "II": "Information & Ideas",
    "CS": "Craft & Structure",
    "EI": "Expression of Ideas",
    "SEC": "Standard English Conventions",
}
MATH_DOMAIN_LABELS = {
    "ALG": "Algebra",
    "ADV": "Advanced Math",
    "PSDA": "Problem-Solving & Data Analysis",
    "GEO": "Geometry & Trigonometry",
}


def domains_for(section: str) -> list[str]:
    if section == "rw":
        return list(RW_DOMAINS)
    if section == "math":
        return list(MATH_DOMAINS)
    raise ValueError(f"unknown section: {section!r} (expected 'rw' or 'math')")


def spec_for(section: str) -> dict[str, float]:
    if section == "rw":
        return dict(RW_SPEC)
    if section == "math":
        return dict(MATH_SPEC)
    raise ValueError(f"unknown section: {section!r} (expected 'rw' or 'math')")
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_spec.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/spec.py tests/test_spec.py
git commit -m "feat: 官方 spec 常数模块"
```

### Task 3: taxonomy 词表模块

**Files:**
- Create: `src/satpred/taxonomy.py`
- Test: `tests/test_taxonomy.py`

**Interfaces:**
- Consumes: `db.connect`（Task 4 实现——本任务测试用临时 sqlite3 直连即可，不必依赖 Task 4）
- Produces:
  - `RW_SKILLS: dict[str, list[str]]`（域代码 → skill slugs，内容 = TAXONOMY.md §1）
  - `MATH_SKILLS: dict[str, list[str]]`（= TAXONOMY.md §2）
  - `MATH_TEMPLATES: dict[str, list[str]]`（= TAXONOMY.md §3 的 template slugs）
  - `RW_QTYPES: list[str]`（10 个，= TAXONOMY.md §1.5）
  - `seed_taxonomy(conn: sqlite3.Connection, added_by: str = "seed") -> int`（幂等 INSERT OR IGNORE，返回新增行数）
  - `active_terms(conn, kind: str | None = None) -> list[tuple[str, str]]`（[(term, parent)]）
  - `active_skills(conn, section: str) -> dict[str, list[str]]`（域代码 → 活动 skill slugs）

- [ ] **Step 1: 写失败测试**

`tests/test_taxonomy.py`：

```python
"""taxonomy.py 测试：种子词表幂等与活动词表查询。"""
from __future__ import annotations

import sqlite3

from satpred.taxonomy import (MATH_SKILLS, MATH_TEMPLATES, RW_QTYPES,
                              RW_SKILLS, active_skills, seed_taxonomy)


def _tmp_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE taxonomy (term TEXT PRIMARY KEY, parent TEXT, "
        "kind TEXT NOT NULL, status TEXT NOT NULL, added_at TEXT, added_by TEXT)")
    return conn


def test_seed_idempotent():
    conn = _tmp_conn()
    n1 = seed_taxonomy(conn)
    n2 = seed_taxonomy(conn)  # 二次播种新增 0
    assert n1 > 0
    assert n2 == 0
    total = conn.execute("SELECT COUNT(*) n FROM taxonomy").fetchone()[0]
    assert total == n1


def test_seed_counts_match_source():
    expected = (sum(len(v) for v in RW_SKILLS.values())
                + sum(len(v) for v in MATH_SKILLS.values())
                + sum(len(v) for v in MATH_TEMPLATES.values())
                + len(RW_QTYPES)
                + 8)  # 另插入 8 个域代码行（rw 4 + math 4）
    conn = _tmp_conn()
    assert seed_taxonomy(conn) == expected
    assert len(RW_QTYPES) == 10


def test_active_skills_grouped_by_domain():
    conn = _tmp_conn()
    seed_taxonomy(conn)
    skills = active_skills(conn, "math")
    assert set(skills) == set(MATH_SKILLS)
    assert skills["ALG"] == MATH_SKILLS["ALG"]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_taxonomy.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/taxonomy.py`（词表内容与 docs/TAXONOMY.md §1/§2/§3 逐字一致）：

```python
"""SAT 标注词表管理（taxonomy 表）。词表事实源：docs/TAXONOMY.md v1。

kind: domain | rw_skill | math_skill | math_template | qtype
status: active | candidate | retired（防词表膨胀，DESIGN_DECISIONS D-10/TAXONOMY §4）
"""
from __future__ import annotations

import sqlite3

# ---- 英语（Reading & Writing）：域 → skills（TAXONOMY §1） ----
RW_SKILLS: dict[str, list[str]] = {
    "II": ["ii:central-ideas-details", "ii:evidence-textual",
           "ii:evidence-quantitative", "ii:inferences"],
    "CS": ["cs:words-in-context", "cs:text-structure-purpose",
           "cs:cross-text-connections"],
    "EI": ["ei:transitions", "ei:rhetorical-synthesis"],
    "SEC": ["sec:boundaries", "sec:form-structure-sense"],
}

RW_QTYPES = ["main-idea", "evidence", "inference", "vocab-in-context",
             "purpose", "cross-text", "transition", "rhetorical-synthesis",
             "grammar-boundaries", "grammar-sense"]

# ---- 数学：域 → skills（TAXONOMY §2） ----
MATH_SKILLS: dict[str, list[str]] = {
    "ALG": ["alg:linear-eq-1var", "alg:linear-eq-2var", "alg:linear-functions",
            "alg:systems-linear", "alg:linear-inequalities"],
    "ADV": ["adv:equivalent-expressions", "adv:nonlinear-eq-1var",
            "adv:systems-nonlinear", "adv:nonlinear-functions"],
    "PSDA": ["psda:ratios-proportions", "psda:percentages", "psda:one-var-data",
             "psda:two-var-data", "psda:probability", "psda:inference-margin-error",
             "psda:statistical-claims"],
    "GEO": ["geo:area-volume", "geo:lines-angles-triangles",
            "geo:right-triangle-trig", "geo:circles"],
}

# ---- 数学模板词典种子（TAXONOMY §3） ----
MATH_TEMPLATES: dict[str, list[str]] = {
    "ADV": ["tpl:quadratic-vertex-form", "tpl:quadratic-factored-roots",
            "tpl:quadratic-discriminant", "tpl:quadratic-zeros-sum-product",
            "tpl:exp-growth-decay", "tpl:radical-eq-isolate",
            "tpl:rational-expr-simplify", "tpl:function-transform",
            "tpl:polynomial-remainder"],
    "ALG": ["tpl:linear-system-solution", "tpl:linear-system-nsolutions",
            "tpl:linear-slope-intercept", "tpl:linear-rate-word",
            "tpl:linear-x-intercept"],
    "PSDA": ["tpl:percent-change", "tpl:percent-compound", "tpl:ratio-proportion",
             "tpl:unit-conversion", "tpl:mean-median", "tpl:boxplot-read",
             "tpl:scatterplot-bestfit", "tpl:two-way-table-prob",
             "tpl:probability-complement", "tpl:margin-error-interpret"],
    "GEO": ["tpl:circle-equation-center", "tpl:circle-arc-sector",
            "tpl:right-triangle-sohcahtoa", "tpl:similar-triangle-ratio",
            "tpl:parallel-lines-angles", "tpl:area-volume-composite"],
}


def seed_taxonomy(conn: sqlite3.Connection, added_by: str = "seed") -> int:
    """写入全部种子词表（幂等）。返回新增行数。"""
    n = 0
    for domain, skills in RW_SKILLS.items():
        for s in skills:
            n += _insert(conn, s, domain, "rw_skill", added_by)
    for domain, skills in MATH_SKILLS.items():
        for s in skills:
            n += _insert(conn, s, domain, "math_skill", added_by)
    for domain, tpls in MATH_TEMPLATES.items():
        for t in tpls:
            n += _insert(conn, t, domain, "math_template", added_by)
    for q in RW_QTYPES:
        n += _insert(conn, q, "rw", "qtype", added_by)
    for code in ("II", "CS", "EI", "SEC"):
        n += _insert(conn, code, "rw", "domain", added_by)
    for code in ("ALG", "ADV", "PSDA", "GEO"):
        n += _insert(conn, code, "math", "domain", added_by)
    conn.commit()
    return n


def _insert(conn: sqlite3.Connection, term: str, parent: str, kind: str,
            added_by: str) -> int:
    cur = conn.execute(
        "INSERT OR IGNORE INTO taxonomy(term, parent, kind, status, added_at, added_by) "
        "VALUES(?,?,?,?,datetime('now'),?)",
        (term, parent, kind, "active", added_by))
    return cur.rowcount


def active_terms(conn: sqlite3.Connection, kind: str | None = None) -> list[tuple[str, str]]:
    if kind:
        rows = conn.execute(
            "SELECT term, parent FROM taxonomy WHERE status='active' AND kind=? "
            "ORDER BY parent, term", (kind,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT term, parent FROM taxonomy WHERE status='active' "
            "ORDER BY parent, term").fetchall()
    return [(r["term"], r["parent"]) for r in rows]


def active_skills(conn: sqlite3.Connection, section: str) -> dict[str, list[str]]:
    kind = "rw_skill" if section == "rw" else "math_skill"
    out: dict[str, list[str]] = {}
    for term, parent in active_terms(conn, kind):
        out.setdefault(parent, []).append(term)
    return out
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_taxonomy.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/taxonomy.py tests/test_taxonomy.py
git commit -m "feat: SAT taxonomy 词表与种子"
```

### Task 4: SQLite schema

**Files:**
- Create: `src/satpred/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `SCHEMA: str`（完整 DDL，= ARCHITECTURE.md §5 逐字一致）
  - `connect(db_path: str | Path) -> sqlite3.Connection`（row_factory=Row、WAL、foreign_keys=ON）
  - `init_db(db_path: str | Path) -> sqlite3.Connection`
  - `integrity_check(db_path: str | Path) -> list[str]`（非 "ok" 行列表，空 = 健康）

- [ ] **Step 1: 写失败测试**

`tests/test_db.py`：

```python
"""db.py 测试：建表与完整性检查。"""
from __future__ import annotations

from satpred.db import init_db, integrity_check

EXPECTED_TABLES = {"questions", "sessions", "taxonomy", "templates",
                   "signals", "audits", "predictions", "metrics",
                   "variants", "raw_fetches"}


def test_init_creates_all_tables(tmp_path):
    db = tmp_path / "test.db"
    conn = init_db(db)
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {r["name"] for r in rows}
    assert EXPECTED_TABLES <= names
    conn.close()


def test_integrity_ok(tmp_path):
    db = tmp_path / "test.db"
    init_db(db)
    assert integrity_check(db) == []


def test_questions_columns_match_schema(tmp_path):
    db = tmp_path / "test.db"
    conn = init_db(db)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(questions)")}
    assert cols == {"qid", "section", "exam_date", "date_precision", "region",
                    "source_type", "domain", "skill", "qtype", "template_id",
                    "difficulty", "difficulty_source", "adaptive_context",
                    "text_en", "options_json", "text_orig", "source",
                    "source_url", "recall_quality", "annotated_by", "collected_at"}
    conn.close()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_db.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/db.py`：

```python
"""SQLite 存储层：schema 建表 + 读写辅助。DDL 对齐 ARCHITECTURE.md §5。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
  qid TEXT PRIMARY KEY,
  section TEXT NOT NULL,
  exam_date TEXT NOT NULL,
  date_precision TEXT,
  region TEXT,
  source_type TEXT NOT NULL,
  domain TEXT,
  skill TEXT,
  qtype TEXT,
  template_id TEXT,
  difficulty TEXT,
  difficulty_source TEXT,
  adaptive_context TEXT,
  text_en TEXT NOT NULL,
  options_json TEXT,
  text_orig TEXT,
  source TEXT,
  source_url TEXT,
  recall_quality TEXT,
  annotated_by TEXT,
  collected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  exam_date TEXT PRIMARY KEY,
  region TEXT NOT NULL,
  exam_type TEXT,
  n_questions INTEGER DEFAULT 0,
  n_recalls INTEGER DEFAULT 0,
  perceived_difficulty REAL,
  perceived_difficulty_votes INTEGER DEFAULT 0,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS taxonomy (
  term TEXT PRIMARY KEY,
  parent TEXT,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  added_at TEXT,
  added_by TEXT
);

CREATE TABLE IF NOT EXISTS templates (
  template_id TEXT PRIMARY KEY,
  section TEXT NOT NULL,
  domain TEXT NOT NULL,
  name TEXT NOT NULL,
  canonical_pattern TEXT,
  seed_exemplars TEXT,
  status TEXT NOT NULL,
  added_at TEXT,
  added_by TEXT
);

CREATE TABLE IF NOT EXISTS signals (
  signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
  exam_date TEXT NOT NULL,
  signal_type TEXT NOT NULL,
  key TEXT NOT NULL,
  value REAL NOT NULL,
  pulled_at TEXT NOT NULL,
  snapshot_id TEXT NOT NULL,
  UNIQUE (exam_date, signal_type, key, snapshot_id)
);

CREATE TABLE IF NOT EXISTS audits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  audit_type TEXT NOT NULL,
  section TEXT NOT NULL,
  computed_at TEXT NOT NULL,
  params_json TEXT,
  payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model TEXT,
  version TEXT,
  target_session TEXT,
  mode TEXT,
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
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def integrity_check(db_path: str | Path) -> list[str]:
    conn = connect(db_path)
    rows = conn.execute("PRAGMA integrity_check").fetchall()
    conn.close()
    return [r[0] for r in rows if r[0] != "ok"]
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_db.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/db.py tests/test_db.py
git commit -m "feat: SQLite schema 与存储层"
```

### Task 5: CLI 骨架（全部命令注册）

**Files:**
- Create: `src/satpred/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config`（Task 1）、`init_db`（Task 4）
- Produces:
  - `main: click.Group`，命令清单固定为：`collect / annotate / audit / templates / radar / backtest / report / quality / sessions`
  - 每个命令参数签名（后续任务只填实现体，不改签名）：
    - `collect(source: str | None, since: str, synth: bool)`
    - `annotate(section: str | None, use_l3: bool)`
    - `audit(section: str, fmt: str)`
    - `templates(action: str, section: str, min_cluster_size: int)`
    - `radar(session: str | None, no_llm: bool)`
    - `backtest(route: str, from_: str | None, to: str | None, show: bool)`
    - `report(period: str, month: str | None)`
    - `quality()`
    - `sessions_cmd(action: str, region: str | None)`
  - 本任务各命令体统一：`click.echo("not implemented: <cmd>")` 并 `sys.exit(0)`（后续任务逐一替换）

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py`：

```python
"""cli.py 测试：命令注册与 --help。"""
from __future__ import annotations

from click.testing import CliRunner

from satpred.cli import main


def test_help_lists_all_commands():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for cmd in ("collect", "annotate", "audit", "templates", "radar",
                "backtest", "report", "quality", "sessions"):
        assert cmd in result.output
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py`：

```python
"""CLI 入口（ARCHITECTURE §6.5）：

    sat collect    [--source NAME] [--since DATE] [--synth]
    sat annotate   [--section rw|math] [--use-l3]
    sat audit      [--section rw|math|all] [--format md|json]
    sat templates  build [--section math] [--min-cluster-size N]
    sat radar      [--session YYYY-MM] [--no-llm]
    sat backtest   --route radar --from YYYY-MM --to YYYY-MM [--show]
    sat report     [--period monthly|quarterly] [--month YYYY-MM]
    sat quality
    sat sessions   ls [--region US]
"""
from __future__ import annotations

import sys

import click

from . import __version__


@click.group()
@click.version_option(__version__)
def main() -> None:
    """SAT 考试分析系统：技能/模板分析 + 备考覆盖审计 + 趋势雷达（非押题工具）。"""


def _todo(cmd: str) -> None:
    click.echo(f"not implemented: {cmd}")
    sys.exit(0)


@main.command()
@click.option("--source", default=None, help="只采集指定源（sources.yaml 的 name）")
@click.option("--since", default="2025-03-01", help="起始日期 YYYY-MM-DD")
@click.option("--synth", is_flag=True, help="使用合成数据源（测试/演示）")
def collect(source: str | None, since: str, synth: bool) -> None:
    """采集 → 清洗 → 入库 → 标注（全管道）。"""
    _todo("collect")


@main.command()
@click.option("--section", default=None, type=click.Choice(["rw", "math"]),
              help="只标注该板块")
@click.option("--use-l3", is_flag=True, help="启用 LLM 标注")
def annotate(section: str | None, use_l3: bool) -> None:
    """对未标注题目执行标注流水线（L1→L2→L3）。"""
    _todo("annotate")


@main.command()
@click.option("--section", default="all", type=click.Choice(["rw", "math", "all"]))
@click.option("--format", "fmt", default="md", type=click.Choice(["md", "json"]))
def audit(section: str, fmt: str) -> None:
    """MVP-A 确定性分析面板：spec 偏差 / 难度分布 / 覆盖缺口。"""
    _todo("audit")


@main.group()
def templates() -> None:
    """模板词典：聚类构建与查询。"""


@templates.command("build")
@click.option("--section", default="math", type=click.Choice(["math"]))
@click.option("--min-cluster-size", default=5, type=int)
def templates_build(section: str, min_cluster_size: int) -> None:
    """数学题符号化 → embedding → 聚类 → 模板词典。"""
    _todo("templates build")


@main.command()
@click.option("--session", default=None, help="目标场次 YYYY-MM-DD（默认最近一场）")
@click.option("--no-llm", is_flag=True, help="跳过 LLM 叙述")
def radar(session: str | None, no_llm: bool) -> None:
    """MVP-B 场次趋势雷达（kill 裁决决定 predictive/descriptive）。"""
    _todo("radar")


@main.command()
@click.option("--route", default="radar", help="模型路线（models.yaml 注册名）")
@click.option("--from", "from_", default=None, help="评估起始场次 YYYY-MM-DD")
@click.option("--to", default=None, help="评估结束场次 YYYY-MM-DD")
@click.option("--show", is_flag=True, help="打印逐场结果")
def backtest(route: str, from_: str | None, to: str | None, show: bool) -> None:
    """Walk-forward 回测 + 基线 B1-B5 对照 + kill 裁决。"""
    _todo("backtest")


@main.command()
@click.option("--period", default="quarterly",
              type=click.Choice(["monthly", "quarterly"]))
@click.option("--month", default=None, help="报告归属月 YYYY-MM（默认当前月）")
def report(period: str, month: str | None) -> None:
    """生成报告：审计面板 + 雷达区 + 质量声明 + 免责声明。"""
    _todo("report")


@main.command()
def quality() -> None:
    """数据质量报告。"""
    _todo("quality")


@main.group()
def sessions() -> None:
    """场次管理。"""


@sessions.command("ls")
@click.option("--region", default=None, help="US | INTL | APAC | ...")
def sessions_ls(region: str | None) -> None:
    """场次清单（日期、地区、回忆量、感知难度）。"""
    _todo("sessions ls")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（1 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
git commit -m "feat: CLI 骨架（九命令注册）"
```

### Task 6: 采集协议 + 合成数据源

**Files:**
- Create: `src/satpred/collector/__init__.py`
- Create: `src/satpred/collector/base.py`
- Create: `src/satpred/collector/synth.py`
- Test: `tests/test_collector.py`

**Interfaces:**
- Consumes: `RawQuestion` 字段将被 Task 7 `clean_raw` 消费；meta 键约定：`source_type / region / recall_quality / date_precision / domain / skill / qtype / template_id / difficulty / difficulty_source / adaptive_context / options`
- Produces:
  - `SourceError(Exception)`
  - `RawQuestion` dataclass：字段 `source: str, source_url: str, fetched_at: str, raw_text: str, raw_html_path: Path | None, exam_date_hint: str | None, section_hint: str | None, meta: dict`
  - `SourceAdapter(Protocol)`：`name: str`、`fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]`
  - `SynthAdapter`：`__init__(self, n_per_section: int = 30, seed: int = 42, start: str = "2025-03-01", recall_ratio: float = 0.4)`、`name = "synth"`、`fetch(...)` 确定性生成（同 seed 同输出）

- [ ] **Step 1: 写失败测试**

`tests/test_collector.py`：

```python
"""collector 测试：协议字段与合成源确定性。"""
from __future__ import annotations

from pathlib import Path

from satpred.collector.base import RawQuestion
from satpred.collector.synth import SynthAdapter


def test_synth_fetch_deterministic(tmp_path):
    a = SynthAdapter(n_per_section=20, seed=42)
    b = SynthAdapter(n_per_section=20, seed=42)
    ra = a.fetch("2025-01-01", tmp_path)
    rb = b.fetch("2025-01-01", tmp_path)
    assert len(ra) == len(rb) == 40
    assert [r.raw_text for r in ra] == [r.raw_text for r in rb]


def test_synth_fields_valid(tmp_path):
    items = SynthAdapter(n_per_section=10, seed=7).fetch("2025-01-01", tmp_path)
    for r in items:
        assert isinstance(r, RawQuestion)
        assert r.section_hint in ("rw", "math")
        assert r.source == "synth"
        assert r.meta["source_type"] in ("recall", "practice")
        assert r.exam_date_hint and r.exam_date_hint >= "2025-03-01"
        assert len(r.raw_text) > 10
    n_recall = sum(1 for r in items if r.meta["source_type"] == "recall")
    assert 0 < n_recall < len(items)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_collector.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/collector/__init__.py`：空文件。

`src/satpred/collector/base.py`：

```python
"""源适配器协议（雅思 SourceAdapter 直接移植，ARCHITECTURE §6.1）。

RawQuestion.meta 键约定（下游 clean_raw 消费）：
  source_type(必) / region / recall_quality / date_precision /
  domain / skill / qtype / template_id / difficulty / difficulty_source /
  adaptive_context / options（选项文本 list，不含答案）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class SourceError(Exception):
    """单源失败信号，由调用方隔离（不吞掉，不阻断其他源）。"""


@dataclass
class RawQuestion:
    source: str
    source_url: str
    fetched_at: str
    raw_text: str
    raw_html_path: Path | None
    exam_date_hint: str | None
    section_hint: str | None
    meta: dict = field(default_factory=dict)


class SourceAdapter(Protocol):
    name: str

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]: ...
```

`src/satpred/collector/synth.py`：

```python
"""合成数据源（A10 资产移植）：按 taxonomy 采样生成题面，离线端到端验证用。

不标 domain/skill —— 让标注流水线分类，合成源专门用于测试全链路。
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

from .base import RawQuestion

_MATH_STEMS: dict[str, list[str]] = {
    "ALG": [
        "If 3x + 5 = 20, what is the value of x?",
        "The line y = 2x - 4 crosses the x-axis at (k, 0). What is k?",
        "Solve the system: 2x + y = 10 and x - y = 2. What is x?",
        "Which of the following is equivalent to 4x - 2 > 10?",
    ],
    "ADV": [
        "What is the vertex of f(x) = 2(x - 3)^2 + 5?",
        "For f(x) = x^2 - 5x + 6, what are the zeros?",
        "The function f(x) = 100 * 1.05^x models growth. What is the growth rate?",
        "Solve sqrt(2x + 3) = 5 for x.",
    ],
    "PSDA": [
        "A shirt costs 40 dollars. After a 25 percent discount, what is the price?",
        "If the ratio of boys to girls is 3 to 5 and there are 24 boys, how many girls?",
        "What is the mean of the data set 4, 7, 9, 12, 18?",
        "A fair coin is flipped twice. What is the probability of two heads?",
    ],
    "GEO": [
        "What is the area of a circle with radius 6?",
        "In a right triangle, the legs are 3 and 4. What is the hypotenuse?",
        "What is the volume of a cube with side length 5?",
        "Two parallel lines are cut by a transversal. One angle is 70 degrees. What is its alternate interior angle?",
    ],
}

_RW_STEMS: dict[str, list[str]] = {
    "II": [
        "The passage suggests that the author's main claim is most directly supported by which evidence?",
        "According to the data in the graph, which conclusion can most reasonably be drawn?",
        "Which statement is best supported by the text?",
        "It can most reasonably be inferred from the text that the researchers believed which of the following?",
    ],
    "CS": [
        "As used in the text, the word 'novel' most nearly means which of the following?",
        "What is the main purpose of the underlined sentence?",
        "Text 1 and Text 2 both discuss X, but Text 2 responds to Text 1 by arguing that...",
    ],
    "EI": [
        "Which transition best completes the sentence? The team trained hard; ____ they won the final.",
        "The student wants to synthesize the notes about a historical figure. Which choice most effectively uses the information?",
    ],
    "SEC": [
        "The committee of experts ____ scheduled to meet next week. Which choice completes the text?",
        "Which choice completes the text so that it conforms to the conventions of Standard English?",
    ],
}

_DOMAIN_BY_SECTION = {"math": ["ALG", "ADV", "PSDA", "GEO"],
                      "rw": ["II", "CS", "EI", "SEC"]}


class SynthAdapter:
    name = "synth"

    def __init__(self, n_per_section: int = 30, seed: int = 42,
                 start: str = "2025-03-01", recall_ratio: float = 0.4):
        self.n_per_section = n_per_section
        self.seed = seed
        self.start = start
        self.recall_ratio = recall_ratio

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        rng = random.Random(self.seed)
        out: list[RawQuestion] = []
        start_dt = datetime.fromisoformat(self.start)
        i = 0
        for section, domains in _DOMAIN_BY_SECTION.items():
            stems = _MATH_STEMS if section == "math" else _RW_STEMS
            for _ in range(self.n_per_section):
                domain = rng.choice(domains)
                exam_dt = start_dt + timedelta(days=28 * (i % 14))
                source_type = ("recall" if rng.random() < self.recall_ratio
                               else "practice")
                out.append(RawQuestion(
                    source="synth",
                    source_url=f"synth://{section}/{i}",
                    fetched_at=datetime.now().isoformat(timespec="seconds"),
                    raw_text=rng.choice(stems[domain]),
                    raw_html_path=None,
                    exam_date_hint=exam_dt.strftime("%Y-%m-%d"),
                    section_hint=section,
                    meta={"source_type": source_type,
                          "region": rng.choice(["US", "INTL"]),
                          "recall_quality": ("MED" if source_type == "recall"
                                             else None),
                          "date_precision": "day"},
                ))
                i += 1
        return out
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_collector.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/collector/__init__.py src/satpred/collector/base.py src/satpred/collector/synth.py tests/test_collector.py
git commit -m "feat: 采集协议与合成数据源"
```

---

## Phase 1：数据层

### Task 7: 清洗与归一化（含数学符号化）

**Files:**
- Create: `src/satpred/pipeline/__init__.py`
- Create: `src/satpred/pipeline/clean.py`
- Test: `tests/test_clean.py`

**Interfaces:**
- Consumes: `RawQuestion`（Task 6）、`qid` 规则（Global Constraint 8）
- Produces:
  - `normalize_text(text: str, section: str | None = None) -> str`（通用：HTML 剥离、全角转半角、空白折叠；math 额外：数字遮蔽 NUM、单字母变量统一 x、空白移除）
  - `qid_of(text: str, section: str | None = None) -> str`（sha1(normalize_text)[:16]）
  - `clean_raw(rq: RawQuestion) -> dict`（→ questions 表行；键集合 = Task 4 测试锁定的 22 列）

- [ ] **Step 1: 写失败测试**

`tests/test_clean.py`：

```python
"""clean.py 测试：数学符号化、qid 稳定、行构造。"""
from __future__ import annotations

from pathlib import Path

from satpred.collector.base import RawQuestion
from satpred.pipeline.clean import clean_raw, normalize_text, qid_of


def test_math_number_masking():
    t1 = normalize_text("If 3x + 5 = 20, what is the value of x?", "math")
    t2 = normalize_text("If 7x + 9 = 31, what is the value of x?", "math")
    assert "3" not in t1 and "5" not in t1 and "20" not in t1
    assert t1 == t2  # 数字不同、结构相同 → 符号化后一致


def test_qid_stable_and_section_sensitive():
    text = "Solve the system: 2x + y = 10 and x - y = 2. What is x?"
    assert qid_of(text, "math") == qid_of(text, "math")
    assert len(qid_of(text, "math")) == 16
    assert qid_of(text, "math") != qid_of(text, "rw")  # 归一化规则不同


def test_clean_raw_meta_mapping():
    rq = RawQuestion(
        source="qb", source_url="https://example.com/1",
        fetched_at="2026-08-25T10:00:00",
        raw_text="If 2x + 1 = 7, what is x?", raw_html_path=None,
        exam_date_hint="2026-03-14", section_hint="math",
        meta={"source_type": "official", "domain": "ALG",
              "skill": "alg:linear-eq-1var", "difficulty": "easy",
              "difficulty_source": "official", "region": "US",
              "adaptive_context": "module1"},
    )
    row = clean_raw(rq)
    assert row["qid"] == qid_of(rq.raw_text, "math")
    assert row["source_type"] == "official"
    assert row["annotated_by"] == "official"  # 官方标签完整 → 跳过标注
    assert row["domain"] == "ALG" and row["difficulty"] == "easy"
    assert row["text_en"] != row["text_orig"] or "2" not in row["text_en"]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_clean.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/pipeline/__init__.py`：空文件。

`src/satpred/pipeline/clean.py`：

```python
"""清洗与归一化（DESIGN_DECISIONS D-7）：

数学符号化（section='math'）：数字遮蔽 NUM、单字母变量统一 x、空白移除。
代价（已记录）：独立单词 a/i 会被统一为 x —— 数学题可接受，text_orig 保留原文。
qid 用符号化文本计算：数字不同结构相同 → 不同 qid（正确行为），近似去重交给 variants。
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import re

from ..collector.base import RawQuestion

_TAG_RE = re.compile(r"<[^>]+>")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_.])")
_VAR_RE = re.compile(r"(?<![A-Za-z])[a-z](?![A-Za-z])")
_FULLWIDTH = {c: chr(ord(c) - 0xFEE0) for c in "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～"}


def normalize_text(text: str, section: str | None = None) -> str:
    t = _TAG_RE.sub(" ", text)
    t = t.translate(str.maketrans(_FULLWIDTH))
    t = re.sub(r"\s+", " ", t).strip()
    if section == "math":
        t = _NUM_RE.sub("NUM", t)
        t = _VAR_RE.sub("x", t)
        t = re.sub(r"\s+", "", t)
    return t


def qid_of(text: str, section: str | None = None) -> str:
    return hashlib.sha1(normalize_text(text, section).encode("utf-8")).hexdigest()[:16]


def clean_raw(rq: RawQuestion) -> dict:
    """RawQuestion → questions 行。键集合 = db.SCHEMA questions 全列。"""
    meta = rq.meta
    difficulty = meta.get("difficulty")
    has_official_labels = bool(meta.get("domain") and meta.get("skill"))
    section = rq.section_hint or "rw"
    return {
        "qid": qid_of(rq.raw_text, section),
        "section": section,
        "exam_date": rq.exam_date_hint or "",
        "date_precision": meta.get("date_precision", "day"),
        "region": meta.get("region", "UNKNOWN"),
        "source_type": meta.get("source_type", "recall"),
        "domain": meta.get("domain"),
        "skill": meta.get("skill"),
        "qtype": meta.get("qtype"),
        "template_id": meta.get("template_id"),
        "difficulty": difficulty,
        "difficulty_source": meta.get("difficulty_source",
                                      "official" if difficulty else "inferred"),
        "adaptive_context": meta.get("adaptive_context", "unknown"),
        "text_en": normalize_text(rq.raw_text, section),
        "options_json": json.dumps(meta["options"]) if meta.get("options") else None,
        "text_orig": rq.raw_text,
        "source": rq.source,
        "source_url": rq.source_url,
        "recall_quality": meta.get("recall_quality"),
        "annotated_by": "official" if has_official_labels else None,
        "collected_at": rq.fetched_at,
    }
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_clean.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/pipeline/__init__.py src/satpred/pipeline/clean.py tests/test_clean.py
git commit -m "feat: 清洗与数学符号归一化"
```

### Task 8: 官方题库与模考导入器

**Files:**
- Create: `src/satpred/collector/question_bank.py`
- Create: `src/satpred/collector/practice_tests.py`
- Create: `src/satpred/collector/qas.py`
- Test: `tests/test_importers.py`

**Interfaces:**
- Consumes: `RawQuestion`、sources.yaml 的 `export_dir` 配置
- Produces:
  - `QuestionBankAdapter(export_dir: str | Path)`：`name = "question-bank"`、`fetch(since, raw_dir)`；扫描 `export_dir/question-bank-*.json`，schema：`{"items": [{"text": str, "choices": [str], "section": "rw"|"math", "domain": str, "skill": str, "difficulty": str, "adaptive_context": str}]}`；**choices 不含答案**（合规 D-5）；docstring 必须含 `compliance_risk:` 行
  - `PracticeTestsAdapter(export_dir)`：`name = "practice-tests"`；schema：`{"test_id": str, "section": str, "adaptive_context": str, "items": [{"text": str, "choices": [str]}]}`（无官方标签 → 标注流水线分类）
  - `QasAdapter(export_dir)`：`name = "qas"`；schema 同 practice-tests 但文件前缀 `qas-*`，meta.source_type="qas"、recall_quality 从文件读取
  - 三者 `fetch` 对无匹配文件返回 `[]`（不抛错）

- [ ] **Step 1: 写失败测试**

`tests/test_importers.py`：

```python
"""导入器测试：官方导出文件 → RawQuestion。"""
from __future__ import annotations

import json

from satpred.collector.question_bank import QuestionBankAdapter
from satpred.collector.practice_tests import PracticeTestsAdapter


def _write_qb(tmp_path):
    d = tmp_path / "qb"
    d.mkdir()
    payload = {"items": [
        {"text": "If 2x + 1 = 7, what is x?", "choices": ["1", "2", "3", "4"],
         "section": "math", "domain": "ALG", "skill": "alg:linear-eq-1var",
         "difficulty": "easy", "adaptive_context": "module1"},
    ]}
    (d / "question-bank-1.json").write_text(json.dumps(payload))
    return d


def test_question_bank_import(tmp_path):
    d = _write_qb(tmp_path)
    items = QuestionBankAdapter(export_dir=str(d)).fetch("2025-01-01", tmp_path)
    assert len(items) == 1
    r = items[0]
    assert r.source == "question-bank"
    assert r.meta["source_type"] == "official"
    assert r.meta["domain"] == "ALG" and r.meta["skill"] == "alg:linear-eq-1var"
    assert "3" not in json.dumps(r.meta["options"] + [""]) or "answer" not in r.meta


def test_practice_tests_import_no_labels(tmp_path):
    d = tmp_path / "pt"
    d.mkdir()
    payload = {"test_id": "pt1", "section": "rw",
               "adaptive_context": "module2-hard",
               "items": [{"text": "The committee ____ scheduled to meet.",
                          "choices": ["is", "are", "was", "were"]}]}
    (d / "practice-1.json").write_text(json.dumps(payload))
    items = PracticeTestsAdapter(export_dir=str(d)).fetch("2025-01-01", tmp_path)
    assert len(items) == 1
    assert items[0].meta["source_type"] == "practice"
    assert items[0].meta.get("domain") is None  # 无官方标签


def test_empty_export_dir_returns_nothing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert QuestionBankAdapter(export_dir=str(empty)).fetch("2025-01-01", tmp_path) == []
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_importers.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/collector/question_bank.py`：

```python
"""College Board Question Bank 导入器（P0 源，DESIGN_DECISIONS D-4）。

compliance_risk: ToS 禁止批量抓取 —— 本适配器只读取人工导出的本地文件，
不含任何网络请求/登录逻辑。导出文件不含答案键（D-5）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .base import RawQuestion


class QuestionBankAdapter:
    name = "question-bank"

    def __init__(self, export_dir: str | Path = "data/imports/question_bank"):
        self.export_dir = Path(export_dir)

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not self.export_dir.is_dir():
            return []
        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        for f in sorted(self.export_dir.glob("question-bank-*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            for it in data.get("items", []):
                out.append(RawQuestion(
                    source=self.name, source_url=f"file://{f}",
                    fetched_at=fetched_at, raw_text=it["text"],
                    raw_html_path=None, exam_date_hint=None,
                    section_hint=it["section"],
                    meta={"source_type": "official",
                          "domain": it.get("domain"),
                          "skill": it.get("skill"),
                          "difficulty": it.get("difficulty"),
                          "difficulty_source": "official",
                          "adaptive_context": it.get("adaptive_context", "unknown"),
                          "options": [str(c) for c in it.get("choices", [])]}))
        return out
```

`src/satpred/collector/practice_tests.py`：

```python
"""Bluebook 官方模考导入器（P1 源）。

compliance_risk: 无 —— 官方公开样题；无官方逐题标签，由标注流水线分类。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .base import RawQuestion


class PracticeTestsAdapter:
    name = "practice-tests"

    def __init__(self, export_dir: str | Path = "data/imports/practice_tests"):
        self.export_dir = Path(export_dir)

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not self.export_dir.is_dir():
            return []
        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        for f in sorted(self.export_dir.glob("practice-*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            for it in data.get("items", []):
                out.append(RawQuestion(
                    source=self.name, source_url=f"file://{f}",
                    fetched_at=fetched_at, raw_text=it["text"],
                    raw_html_path=None, exam_date_hint=data.get("exam_date"),
                    section_hint=data["section"],
                    meta={"source_type": "practice",
                          "adaptive_context": data.get("adaptive_context", "unknown"),
                          "options": [str(c) for c in it.get("choices", [])]}))
        return out
```

`src/satpred/collector/qas.py`：

```python
"""QAS 纸笔时代题集导入器（P2 源，一次性补历史）。

compliance_risk: 历史公开流传题集，来源合法性不一 —— 只导入用户自持文件；
标注 recall_quality 并保留来源 URL 供审计。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .base import RawQuestion


class QasAdapter:
    name = "qas"

    def __init__(self, export_dir: str | Path = "data/imports/qas"):
        self.export_dir = Path(export_dir)

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not self.export_dir.is_dir():
            return []
        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        for f in sorted(self.export_dir.glob("qas-*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            for it in data.get("items", []):
                out.append(RawQuestion(
                    source=self.name, source_url=data.get("source_url", f"file://{f}"),
                    fetched_at=fetched_at, raw_text=it["text"],
                    raw_html_path=None, exam_date_hint=data.get("exam_date"),
                    section_hint=data["section"],
                    meta={"source_type": "qas",
                          "recall_quality": it.get("recall_quality", "HIGH"),
                          "region": data.get("region", "US"),
                          "options": [str(c) for c in it.get("choices", [])]}))
        return out
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_importers.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/collector/question_bank.py src/satpred/collector/practice_tests.py src/satpred/collector/qas.py tests/test_importers.py
git commit -m "feat: 官方题库/模考/QAS 导入器"
```

### Task 9: collect 命令接线（全管道）

**Files:**
- Modify: `src/satpred/cli.py`（替换 collect 函数体）
- Test: `tests/test_cli.py`（追加）

**Interfaces:**
- Consumes: `load_config/init_db/seed_taxonomy/clean_raw/SourceError/SynthAdapter`（Task 1/3/4/6/7）
- Produces: `collect` 命令可用；不产生新模块级接口（标注统计打印由 Task 14 的 annotate_batch 增强）

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py` 追加：

```python
from satpred.cli import main
from satpred.db import init_db


def test_collect_synth_end_to_end(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "test.db"
    monkeypatch.chdir(root)
    cfg = _fake_cfg(db)
    monkeypatch.setattr("satpred.cli._cfg", lambda: cfg)
    result = CliRunner().invoke(main, ["collect", "--synth"])
    assert result.exit_code == 0
    conn = init_db(db)
    n = conn.execute("SELECT COUNT(*) n FROM questions").fetchone()[0]
    assert n >= 40


def _fake_cfg(db_path):
    from pathlib import Path
    from satpred.config import Config
    root = Path(__file__).resolve().parents[1]
    return Config(root=root,
                  data={"paths": {"raw_dir": "data/raw", "db_path": str(db_path),
                                   "features_dir": "data/features",
                                   "reports_dir": "reports"}},
                  sources=[], models=[])
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py::test_collect_synth_end_to_end -v`
Expected: FAIL（collect 仍是 `not implemented`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py` 替换 collect 函数体：

```python
def collect(source: str | None, since: str, synth: bool) -> None:
    """采集 → 清洗 → 入库 → 标注（全管道）。"""
    import json as _json

    cfg = _cfg()
    cfg.ensure_dirs()
    conn = init_db(cfg.db_path)
    from .taxonomy import seed_taxonomy
    seed_taxonomy(conn)
    from .collector.base import SourceError
    from .pipeline.clean import clean_raw

    adapters: list[tuple[str, object]] = []
    if synth:
        from .collector.synth import SynthAdapter
        adapters.append(("synth", SynthAdapter()))
    else:
        for s in cfg.sources:
            if source and s["name"] != source:
                continue
            if not source and not s.get("enabled", True):
                continue
            try:
                mod_name, cls_name = s["adapter"].rsplit(".", 1)
                mod = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name)
                init_vars = set(cls.__init__.__code__.co_varnames)
                kwargs = {k: v for k, v in s.items()
                          if k not in ("name", "enabled", "schedule", "adapter")
                          and k in init_vars}
                adapters.append((s["name"], cls(**kwargs)))
            except Exception as e:  # noqa: BLE001 —— 单源加载失败不阻断
                click.echo(f"⚠️ 源 {s['name']} 加载失败: {e}", err=True)

    total_new, total_dup = 0, 0
    for name, adapter in adapters:
        try:
            raw_items = adapter.fetch(since, cfg.raw_dir)
        except SourceError as e:
            click.echo(f"⚠️ 源 {name} 抓取失败（跳过，不影响其他源）: {e}", err=True)
            continue
        new, dup = 0, 0
        for rq in raw_items:
            row = clean_raw(rq)
            old = conn.execute(
                "SELECT source FROM questions WHERE qid=?", (row["qid"],)).fetchone()
            if old:
                srcs = _json.loads(old["source"] or "[]")
                if row["source"] not in srcs:
                    srcs.append(row["source"])
                    conn.execute("UPDATE questions SET source=? WHERE qid=?",
                                 (_json.dumps(srcs), row["qid"]))
                dup += 1
                continue
            cols = ["qid", "section", "exam_date", "date_precision", "region",
                    "source_type", "domain", "skill", "qtype", "template_id",
                    "difficulty", "difficulty_source", "adaptive_context",
                    "text_en", "options_json", "text_orig", "source",
                    "source_url", "recall_quality", "annotated_by", "collected_at"]
            conn.execute(
                f"INSERT INTO questions({','.join(cols)}) "
                f"VALUES({','.join('?' * len(cols))})",
                [row[c] for c in cols])
            new += 1
        conn.commit()
        total_new += new
        total_dup += dup
        click.echo(f"✅ {name}: 新增 {new} 题, 跳过重复 {dup} 题")

    click.echo(f"题库总计: {conn.execute('SELECT COUNT(*) n FROM questions').fetchone()['n']} 题"
               f"（本次新增 {total_new}, 重复 {total_dup}）")
```

并在 cli.py 顶部 import 区加入（若尚无）：

```python
from .config import load_config
from .db import init_db


def _cfg():
    from .config import load_config
    return load_config()
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
```

先手动冒烟再提交：

```bash
rm -rf data && python -m satpred.cli collect --synth 2>/dev/null || sat collect --synth
python -c "import sqlite3; c=sqlite3.connect('data/satpred.db'); print(c.execute('SELECT section, COUNT(*) FROM questions GROUP BY section').fetchall())"
```

Expected: 输出两行（math/rw 各 ≥30）。随后：

```bash
git commit -m "feat: collect 命令全管道接线"
```

### Task 10: annotate 命令接线（annotate_batch 于 Task 14 实现后自动生效）

**Files:**
- Modify: `src/satpred/cli.py`（annotate/quality 函数体）
- Test: `tests/test_cli.py`（追加 quality 冒烟）

**Interfaces:**
- Consumes: `annotate_batch`（Task 14 实现；本任务只写调用点，`sat annotate` 在 Task 14 完成前会 ImportError，属预期——本任务门禁只测 quality）、`quality_metrics`（Task 27 实现——本任务 quality 命令打印 `n_questions` 基础版，Task 30 换完整版）
- Produces: `annotate` / `quality` 命令基础可用

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py` 追加：

```python
def test_quality_smoke(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "q.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    result = CliRunner().invoke(main, ["quality"])
    assert result.exit_code == 0
    assert "n_questions" in result.output
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py::test_quality_smoke -v`
Expected: FAIL（quality 仍是 `not implemented`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py` 替换两个函数体：

```python
def annotate(section: str | None, use_l3: bool) -> None:
    """对未标注题目执行标注流水线（L1→L2→L3）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .pipeline.annotate import annotate_batch
    stats = annotate_batch(conn, section=section,
                           use_l3=use_l3,
                           cfg_llm=cfg.section("llm") if use_l3 else None)
    click.echo(f"标注完成: {stats}")


def quality() -> None:
    """数据质量报告（基础版；完整版 Task 27 增强）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    n = conn.execute("SELECT COUNT(*) n FROM questions").fetchone()["n"]
    by_source = {r["source_type"]: r["n"] for r in conn.execute(
        "SELECT source_type, COUNT(*) n FROM questions GROUP BY source_type")}
    click.echo(f"n_questions={n} by_source={by_source}")
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
git commit -m "feat: annotate/quality 命令基础版"
```

---

## Phase 2：标注

### Task 11: L1 规则标注 —— RW

**Files:**
- Create: `src/satpred/pipeline/annotate.py`（本任务只含 RW 规则 + 模块骨架）
- Test: `tests/test_annotate_rw.py`

**Interfaces:**
- Consumes: `RW_SKILLS/RW_QTYPES`（Task 3）
- Produces:
  - `l1_classify_rw(text: str) -> dict[str, str | None]`，键：`{"domain": str | None, "qtype": str | None}`；命中多规则取最长匹配
  - 模块级 `_RW_DOMAIN_RULES: list[tuple[str, re.Pattern]]`（键 = 域代码）、`_RW_QTYPE_RULES: list[tuple[str, re.Pattern]]`（键 = qtype slug）

- [ ] **Step 1: 写失败测试**

`tests/test_annotate_rw.py`：

```python
"""L1 RW 规则测试（TAXONOMY §1 关键词）。"""
from __future__ import annotations

from satpred.pipeline.annotate import l1_classify_rw


def test_l1_rw_grammar_boundaries():
    r = l1_classify_rw(
        "Which choice completes the text so that it conforms to the "
        "conventions of Standard English? The team practiced hard however "
        "they lost the final game.")
    assert r["domain"] == "SEC"
    assert r["qtype"] == "grammar-boundaries"


def test_l1_rw_vocab_in_context():
    r = l1_classify_rw(
        "As used in the text, the word 'novel' most nearly means which "
        "of the following?")
    assert r["domain"] == "CS"
    assert r["qtype"] == "vocab-in-context"


def test_l1_rw_inference_and_unmatched():
    r = l1_classify_rw(
        "It can most reasonably be inferred from the text that the author "
        "believes which of the following?")
    assert r["domain"] == "II"
    assert r["qtype"] == "inference"
    r2 = l1_classify_rw("hello world 123")
    assert r2["domain"] is None and r2["qtype"] is None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_annotate_rw.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/pipeline/annotate.py`（本任务版本；Task 12-14 追加，勿改已定义符号）：

```python
"""三级标注流水线（MODEL_MECHANISM §2.3 思路移植；SAT taxonomy 见 docs/TAXONOMY.md）。

L1 规则 → L2 统计（WordNB/CharNgramNB）→ L3 LLM（可选）。
逐级降级：L3 失败→L2；L2 未训练（<30 题）→L1；全不中→fallback。
官方标签行（annotated_by='official'）跳过标注。
"""
from __future__ import annotations

import re

# ---- L1 RW 域规则（TAXONOMY §1 关键词） ----
_RW_DOMAIN_RULES: list[tuple[str, re.Pattern]] = [
    ("II", re.compile(
        r"(main idea|central claim|best supported|according to the (text|graph|table|data)"
        r"|can most reasonably be (inferred|drawn)|evidence|which choice best supports"
        r"|most likely) ", re.I)),
    ("CS", re.compile(
        r"(as used in the text|most nearly means|main purpose|function of the underlined"
        r"|text structure|text 1 and text 2|both texts|responds to text|would (agree|disagree))", re.I)),
    ("EI", re.compile(
        r"(which (choice|transition) (best|most effectively)|rhetorical synthesis"
        r"|the student wants to|notes about|bullet|synthesize the (information|notes))", re.I)),
    ("SEC", re.compile(
        r"(conventions of standard english|standard english conventions"
        r"|subject-verb agreement|punctuation|parallelism|semicolon|comma splice"
        r"|grammatically) ", re.I)),
]

_RW_QTYPE_RULES: list[tuple[str, re.Pattern]] = [
    ("grammar-boundaries", re.compile(
        r"(punctuation|semicolon|comma splice|run-on|sentence fragment|colon)", re.I)),
    ("grammar-sense", re.compile(
        r"(subject-verb agreement|pronoun|parallel|tense|verb form|agreement)", re.I)),
    ("transition", re.compile(r"\btransition\b|however|therefore|moreover|meanwhile", re.I)),
    ("rhetorical-synthesis", re.compile(
        r"(rhetorical synthesis|the student wants to|notes about|bullet|synthesize the (information|notes))", re.I)),
    ("vocab-in-context", re.compile(
        r"(as used in the text|most nearly means)", re.I)),
    ("cross-text", re.compile(
        r"(text 1 and text 2|both texts|responds to text|would (agree|disagree))", re.I)),
    ("purpose", re.compile(r"(main purpose|function of the underlined)", re.I)),
    ("evidence", re.compile(
        r"(which choice best supports|evidence|according to the (graph|table|data))", re.I)),
    ("inference", re.compile(
        r"(can most reasonably be inferred|suggests|implies)", re.I)),
    ("main-idea", re.compile(r"(main idea|central claim|best describes)", re.I)),
]


def _longest_match(rules: list[tuple[str, re.Pattern]], text: str) -> str | None:
    best, best_len = None, 0
    for key, pat in rules:
        m = pat.search(text)
        if m and len(m.group(0)) > best_len:
            best, best_len = key, len(m.group(0))
    return best


def l1_classify_rw(text: str) -> dict[str, str | None]:
    """RW 双维规则标注：domain + qtype。未命中 → None。"""
    return {"domain": _longest_match(_RW_DOMAIN_RULES, text),
            "qtype": _longest_match(_RW_QTYPE_RULES, text)}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_annotate_rw.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/pipeline/annotate.py tests/test_annotate_rw.py
git commit -m "feat: L1 RW 双维规则标注"
```

### Task 12: L1 规则标注 —— Math

**Files:**
- Modify: `src/satpred/pipeline/annotate.py`（追加 math 规则）
- Test: `tests/test_annotate_math.py`

**Interfaces:**
- Consumes: `MATH_SKILLS/MATH_TEMPLATES`（Task 3）、`normalize_text`（Task 7）
- Produces:
  - `l1_classify_math(text: str) -> dict[str, str | None]`，键：`{"domain", "skill", "template_id"}`
  - `_MATH_DOMAIN_RULES`、`_MATH_SKILL_RULES`、`_MATH_TEMPLATE_RULES`（键 = slug；模板规则键含 `tpl:` 前缀）

- [ ] **Step 1: 写失败测试**

`tests/test_annotate_math.py`：

```python
"""L1 Math 规则测试（TAXONOMY §2/§3 关键词，预期一致率 80%+）。"""
from __future__ import annotations

from satpred.pipeline.annotate import l1_classify_math


def test_l1_math_linear_system():
    r = l1_classify_math("Solve the system of equations: 2x + y = 10 and x - y = 2.")
    assert r["domain"] == "ALG"
    assert r["skill"] == "alg:systems-linear"
    assert r["template_id"] == "tpl:linear-system-solution"


def test_l1_math_vertex_and_circle():
    r = l1_classify_math("What is the vertex of the parabola f(x) = 2(x - 3)^2 + 5?")
    assert r["domain"] == "ADV"
    assert r["template_id"] == "tpl:quadratic-vertex-form"
    r2 = l1_classify_math(
        "In the xy-plane, the graph of (x - 2)^2 + (y + 1)^2 = 16 is a circle. "
        "What is its radius?")
    assert r2["domain"] == "GEO"
    assert r2["template_id"] == "tpl:circle-equation-center"


def test_l1_math_percent_and_unmatched():
    r = l1_classify_math("After a 25 percent discount, the price is 30 dollars. What was the original price?")
    assert r["domain"] == "PSDA"
    assert r["skill"] == "psda:percentages"
    assert r["template_id"] == "tpl:percent-change"
    r2 = l1_classify_math("2 + 2")
    assert r2["domain"] is None and r2["skill"] is None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_annotate_math.py -v`
Expected: FAIL（`ImportError: cannot import name 'l1_classify_math'`）

- [ ] **Step 3: 写最小实现**

`src/satpred/pipeline/annotate.py` 末尾追加：

```python
# ---- L1 Math 规则（TAXONOMY §2/§3） ----
_MATH_DOMAIN_RULES: list[tuple[str, re.Pattern]] = [
    ("ALG", re.compile(r"(linear|slope|intercept|system of|inequalit)", re.I)),
    ("ADV", re.compile(
        r"(quadratic|parabola|vertex|zeros|polynomial|exponential|radical|sqrt|"
        r"equivalent expression|nonlinear|discriminant)", re.I)),
    ("PSDA", re.compile(
        r"(percent|ratio|proportion|probability|mean|median|standard deviation|"
        r"scatterplot|margin of error|sample|survey|data set|conditional)", re.I)),
    ("GEO", re.compile(
        r"(circle|triangle|angle|area|volume|radius|arc|sector|hypotenuse|"
        r"trigonometry|sin\(|cos\(|tan\(|parallel lines)", re.I)),
]

_MATH_SKILL_RULES: list[tuple[str, re.Pattern]] = [
    ("alg:systems-linear", re.compile(r"system of (equations|linear)", re.I)),
    ("alg:linear-functions", re.compile(r"(slope|y-intercept|x-intercept)", re.I)),
    ("alg:linear-inequalities", re.compile(r"(inequalit|>|<)", re.I)),
    ("alg:linear-eq-1var", re.compile(r"(value of x|solve for x)", re.I)),
    ("alg:linear-eq-2var", re.compile(r"(two variables|xy-plane.*line)", re.I)),
    ("adv:nonlinear-functions", re.compile(
        r"(vertex|parabola|zeros|maximum|minimum value|increasing|decreasing)", re.I)),
    ("adv:nonlinear-eq-1var", re.compile(r"(solve.*(quadratic|radical|sqrt)|roots of)", re.I)),
    ("adv:equivalent-expressions", re.compile(r"equivalent (expression|to)|factor|expand", re.I)),
    ("adv:systems-nonlinear", re.compile(r"(quadratic.*system|system.*quadratic)", re.I)),
    ("psda:percentages", re.compile(r"percent|discount|interest", re.I)),
    ("psda:ratios-proportions", re.compile(r"ratio|proportion|per hour|per gallon|units", re.I)),
    ("psda:one-var-data", re.compile(r"(mean|median|range|standard deviation|box ?plot|histogram)", re.I)),
    ("psda:two-var-data", re.compile(r"(scatterplot|line of best fit|correlation)", re.I)),
    ("psda:probability", re.compile(r"probability|flipped|randomly selected|chance", re.I)),
    ("psda:inference-margin-error", re.compile(r"margin of error|confidence interval|sample of", re.I)),
    ("psda:statistical-claims", re.compile(r"(observational study|experiment|causal|random assignment)", re.I)),
    ("geo:circles", re.compile(r"circle|radius|arc|sector|diameter", re.I)),
    ("geo:area-volume", re.compile(r"(area|volume|surface area)", re.I)),
    ("geo:right-triangle-trig", re.compile(r"(right triangle|hypotenuse|sin\(|cos\(|tan\()", re.I)),
    ("geo:lines-angles-triangles", re.compile(r"(triangle|angle|parallel lines|similar)", re.I)),
]

_MATH_TEMPLATE_RULES: list[tuple[str, re.Pattern]] = [
    ("tpl:linear-system-solution", re.compile(r"system of (equations|linear)", re.I)),
    ("tpl:linear-slope-intercept", re.compile(r"(slope|y ?= ?mx)", re.I)),
    ("tpl:linear-x-intercept", re.compile(r"x-intercept|crosses the x-axis", re.I)),
    ("tpl:quadratic-vertex-form", re.compile(r"vertex|\(x ?- ?h\)", re.I)),
    ("tpl:quadratic-factored-roots", re.compile(r"zeros|roots|x-intercepts.*quadratic", re.I)),
    ("tpl:quadratic-discriminant", re.compile(r"discriminant|how many (real )?solutions", re.I)),
    ("tpl:exp-growth-decay", re.compile(r"exponential|growth|decay|per year", re.I)),
    ("tpl:radical-eq-isolate", re.compile(r"sqrt|radical", re.I)),
    ("tpl:percent-change", re.compile(r"percent|discount", re.I)),
    ("tpl:ratio-proportion", re.compile(r"ratio|proportion", re.I)),
    ("tpl:mean-median", re.compile(r"mean|median", re.I)),
    ("tpl:probability-complement", re.compile(r"probability|flipped", re.I)),
    ("tpl:circle-equation-center", re.compile(r"circle.*(equation|center|radius)|\(x ?-|\^2 \+ \(y", re.I)),
    ("tpl:right-triangle-sohcahtoa", re.compile(r"right triangle|hypotenuse|sin\(|cos\(|tan\()", re.I)),
    ("tpl:area-volume-composite", re.compile(r"(area|volume)", re.I)),
]


def l1_classify_math(text: str) -> dict[str, str | None]:
    """Math 三维规则标注：domain + skill + template。未命中 → None。"""
    return {"domain": _longest_match(_MATH_DOMAIN_RULES, text),
            "skill": _longest_match(_MATH_SKILL_RULES, text),
            "template_id": _longest_match(_MATH_TEMPLATE_RULES, text)}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_annotate_math.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/pipeline/annotate.py tests/test_annotate_math.py
git commit -m "feat: L1 Math 三维规则标注"
```

### Task 13: L2 统计标注层

**Files:**
- Modify: `src/satpred/pipeline/annotate.py`（追加 WordNB / CharNgramNB）
- Test: `tests/test_l2.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `WordNB`：`fit(self, texts: list[str], labels: list[str]) -> "WordNB"`、`predict(self, text: str) -> str`（词袋朴素贝叶斯，Laplace 平滑；RW 用）
  - `CharNgramNB`：`__init__(self, n_range: tuple[int, int] = (3, 5), alpha: float = 1.0)`、`fit(self, texts: list[str], labels: list[str]) -> "CharNgramNB"`、`predict(self, text: str) -> str`（字符 n-gram 朴素贝叶斯；Math 用，DESIGN_DECISIONS D-11）
  - 两类的 `_tokens` 为 @staticmethod（词：`re.findall(r"[a-z']{2,}")`；字符 gram：窗口滑窗）

- [ ] **Step 1: 写失败测试**

`tests/test_l2.py`：

```python
"""L2 统计标注层测试。"""
from __future__ import annotations

from satpred.pipeline.annotate import CharNgramNB, WordNB


def test_wordnb_fit_predict():
    texts = [
        "the passage argues that education is key to growth",
        "education and schools improve society over time",
        "the economy grows when taxes are cut deeply",
        "taxes and government budgets shape the economy",
    ] * 8  # 32 条，保证每类样本充足
    labels = ["EDU", "EDU", "ECON", "ECON"] * 8
    nb = WordNB().fit(texts, labels)
    assert nb.predict("schools and education matter") == "EDU"
    assert nb.predict("tax cuts help the economy") == "ECON"


def test_charngramnb_distinguishes_formulas():
    texts = [
        "x^2 + 4x + 4 = 0 solve for the roots",
        "factor x^2 - 5x + 6 into two binomials",
        "vertex of f(x) = x^2 + 2x + 1",
        "sin(theta) = opposite / hypotenuse in a right triangle",
        "cos(30) equals sqrt(3) over 2",
        "tan(theta) = sin over cos identity",
    ] * 10  # 60 条
    labels = ["QUAD", "QUAD", "QUAD", "TRIG", "TRIG", "TRIG"] * 10
    nb = CharNgramNB().fit(texts, labels)
    assert nb.predict("x^2 - 7x + 12 = 0 find the zeros") == "QUAD"
    assert nb.predict("sin(45) in a right triangle") == "TRIG"


def test_charngram_unknown_text_returns_majority():
    nb = CharNgramNB().fit(["aaa bbb ccc", "aaa bbb ddd"], ["X", "Y"])
    assert nb.predict("zzz qqq") in ("X", "Y")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_l2.py -v`
Expected: FAIL（`ImportError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/pipeline/annotate.py` 末尾追加：

```python
# ---- L2 统计层 ----
class WordNB:
    """词袋朴素贝叶斯（RW 用）。训练集只含预测时点之前的数据（调用方保证，防泄漏）。"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.word_prob: dict[str, dict[str, float]] = {}

    def fit(self, texts: list[str], labels: list[str]) -> "WordNB":
        import math
        self.classes = sorted(set(labels))
        n = len(texts)
        self.prior = {c: (sum(1 for l in labels if l == c) + 0.1) / (n + 0.1 * len(self.classes))
                      for c in self.classes}
        counts: dict[str, dict[str, int]] = {c: {} for c in self.classes}
        vocab: set[str] = set()
        for text, label in zip(texts, labels):
            for w in set(self._tokens(text)):
                counts[label][w] = counts[label].get(w, 0) + 1
                vocab.add(w)
        v = max(len(vocab), 1)
        self.word_prob = {
            c: {w: (counts[c].get(w, 0) + self.alpha) / (sum(counts[c].values()) + self.alpha * v)
                for w in vocab}
            for c in self.classes}
        return self

    def predict(self, text: str) -> str:
        import math
        best, best_score = None, -math.inf
        for c in self.classes:
            s = math.log(self.prior[c])
            for w in set(self._tokens(text)):
                p = self.word_prob[c].get(w)
                if p is None:
                    p = self.alpha / (self.alpha * (len(self.word_prob[c]) + 1) + self.alpha)
                s += math.log(max(p, 1e-12))
            if s > best_score:
                best, best_score = c, s
        return best or self.classes[0]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z']{2,}", text.lower())


class CharNgramNB:
    """字符 n-gram 朴素贝叶斯（Math 用；公式无空格分词，DESIGN_DECISIONS D-11）。"""

    def __init__(self, n_range: tuple[int, int] = (3, 5), alpha: float = 1.0):
        self.n_range = n_range
        self.alpha = alpha
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.gram_prob: dict[str, dict[str, float]] = {}

    def fit(self, texts: list[str], labels: list[str]) -> "CharNgramNB":
        import math
        self.classes = sorted(set(labels))
        n = len(texts)
        self.prior = {c: (sum(1 for l in labels if l == c) + 0.1) / (n + 0.1 * len(self.classes))
                      for c in self.classes}
        counts: dict[str, dict[str, int]] = {c: {} for c in self.classes}
        vocab: set[str] = set()
        for text, label in zip(texts, labels):
            for g in set(self._tokens(text)):
                counts[label][g] = counts[label].get(g, 0) + 1
                vocab.add(g)
        v = max(len(vocab), 1)
        self.gram_prob = {
            c: {g: (counts[c].get(g, 0) + self.alpha) / (sum(counts[c].values()) + self.alpha * v)
                for g in vocab}
            for c in self.classes}
        return self

    def predict(self, text: str) -> str:
        import math
        best, best_score = None, -math.inf
        for c in self.classes:
            s = math.log(self.prior[c])
            for g in set(self._tokens(text)):
                p = self.gram_prob[c].get(g)
                if p is None:
                    p = self.alpha / (self.alpha * (len(self.gram_prob[c]) + 1) + self.alpha)
                s += math.log(max(p, 1e-12))
            if s > best_score:
                best, best_score = c, s
        return best or self.classes[0]

    def _tokens(self, text: str) -> list[str]:
        t = text.lower()
        grams: list[str] = []
        for k in range(self.n_range[0], self.n_range[1] + 1):
            grams += [t[i:i + k] for i in range(max(len(t) - k + 1, 1))]
        return grams
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_l2.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/pipeline/annotate.py tests/test_l2.py
git commit -m "feat: L2 统计标注层（WordNB + CharNgramNB）"
```

### Task 14: L3 LLM 标注 + annotate 编排

**Files:**
- Create: `src/satpred/report/__init__.py`
- Create: `src/satpred/report/llm.py`（本任务只含 l3_classify + LLM 客户端）
- Modify: `src/satpred/pipeline/annotate.py`（追加 annotate_batch）
- Test: `tests/test_annotate_batch.py`

**Interfaces:**
- Consumes: `l1_classify_rw/l1_classify_math/WordNB/CharNgramNB`（Task 11-13）、`init_db`（Task 4）、`seed_taxonomy`（Task 3）
- Produces:
  - `report/llm.py`：`llm_chat(cfg_llm: dict, messages: list[dict]) -> str | None`（httpx POST，无 key/无 provider → None）、`l3_classify(text: str, section: str, cfg_llm: dict) -> dict | None`（温度 0 + JSON 解析 + schema 校验；RW 校验键 domain/qtype、Math 校验 domain/skill/template_id；失败重试 2 次 → None）
  - `annotate_batch(conn: sqlite3.Connection, section: str | None = None, use_l3: bool = False, cfg_llm: dict | None = None) -> dict`，返回 `{"l1": n, "l2": n, "l3": n, "fallback": n, "skipped_official": n}`；规则：annotated_by='official' 行跳过；L2 训练集 = 已标注行（≥30 才启用）；按 section 分派 RW/Math 规则

- [ ] **Step 1: 写失败测试**

`tests/test_annotate_batch.py`：

```python
"""annotate_batch 编排测试：官方行跳过、L1 兜底、L2 补位。"""
from __future__ import annotations

import sqlite3

from satpred.db import init_db
from satpred.pipeline.annotate import annotate_batch
from satpred.taxonomy import seed_taxonomy


def _seed(conn, rows):
    seed_taxonomy(conn)
    for r in rows:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, qtype, template_id, difficulty, difficulty_source, "
            "adaptive_context, text_en, text_orig, source, annotated_by, "
            "collected_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["qid"], r["section"], r["exam_date"], r["source_type"],
             r.get("domain"), r.get("skill"), r.get("qtype"), r.get("template_id"),
             r.get("difficulty"), r.get("difficulty_source"),
             r.get("adaptive_context", "unknown"), r["text_en"], r["text_en"],
             r["source"], r.get("annotated_by"), r["collected_at"]))
    conn.commit()


def test_official_rows_skipped(tmp_path):
    db = tmp_path / "a.db"
    conn = init_db(db)
    _seed(conn, [{
        "qid": "q1", "section": "math", "exam_date": "2026-03-14",
        "source_type": "official", "domain": "ALG",
        "skill": "alg:linear-eq-1var", "difficulty": "easy",
        "difficulty_source": "official", "text_en": "If 2x + 1 = 7, what is x?",
        "source": "qb", "annotated_by": "official", "collected_at": "2026-08-25",
    }])
    stats = annotate_batch(conn)
    assert stats["skipped_official"] == 1
    row = conn.execute("SELECT annotated_by FROM questions WHERE qid='q1'").fetchone()
    assert row["annotated_by"] == "official"


def test_l1_fills_unannotated_rows(tmp_path):
    db = tmp_path / "b.db"
    conn = init_db(db)
    _seed(conn, [{
        "qid": "q2", "section": "math", "exam_date": "2026-03-14",
        "source_type": "practice", "text_en": "Solve the system of equations: 2x + y = 10 and x - y = 2.",
        "source": "pt", "annotated_by": None, "collected_at": "2026-08-25",
    }])
    stats = annotate_batch(conn, section="math")
    assert stats["l1"] >= 1
    row = conn.execute("SELECT domain, skill FROM questions WHERE qid='q2'").fetchone()
    assert row["domain"] == "ALG" and row["skill"] == "alg:systems-linear"
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_annotate_batch.py -v`
Expected: FAIL（`ImportError: cannot import name 'annotate_batch'`）

- [ ] **Step 3: 写最小实现**

`src/satpred/report/__init__.py`：空文件。

`src/satpred/report/llm.py`（本任务版本）：

```python
"""LLM 辅助层：L3 标注 + 报告叙述 + 防幻觉数字校验（A7 资产零改动移植）。

数字纪律：一切数字由代码计算，LLM 只做叙述；生成后正则抽取数字与源 JSON 比对。
"""
from __future__ import annotations

import json
import re

_PROVIDER_URLS = {
    "deepseek": "https://api.deepseek.com/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "glm": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
}


def llm_chat(cfg_llm: dict, messages: list[dict]) -> str | None:
    """LLM 调用（httpx）。无 provider/无 key/网络失败 → None（调用方降级）。"""
    import os

    import httpx

    provider = cfg_llm.get("provider", "")
    if not provider:
        return None
    key_env = {"deepseek": "DEEPSEEK_API_KEY", "glm": "GLM_API_KEY",
               "openai": "OPENAI_API_KEY"}.get(provider, "")
    key = os.environ.get(key_env) or None
    if not key:
        return None
    url = cfg_llm.get("base_url") or _PROVIDER_URLS.get(provider, "")
    if not url:
        return None
    payload = {"model": cfg_llm.get("model", "") or "default",
               "messages": messages, "temperature": 0}
    try:
        resp = httpx.post(url, json=payload,
                          headers={"Authorization": f"Bearer {key}"}, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def l3_classify(text: str, section: str, cfg_llm: dict) -> dict | None:
    """L3 标注：temperature 0 + JSON schema 校验 + 重试 2 次 → None。"""
    schema_keys = ("domain", "qtype") if section == "rw" \
        else ("domain", "skill", "template_id")
    prompt = (f"Classify this SAT {'Reading-Writing' if section == 'rw' else 'Math'} "
              f"question. Output JSON only with keys {list(schema_keys)}."
              f"\nQuestion: {text}")
    for _ in range(2):
        raw = llm_chat(cfg_llm, [{"role": "user", "content": prompt}])
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if all(k in obj and isinstance(obj[k], str) for k in schema_keys):
            return {k: obj[k] for k in schema_keys}
    return None
```

`src/satpred/pipeline/annotate.py` 末尾追加：

```python
# ---- 标注编排 ----
def annotate_batch(conn, section: str | None = None, use_l3: bool = False,
                   cfg_llm: dict | None = None) -> dict:
    """对 questions 未标注行执行标注流水线。返回统计。

    规则：annotated_by='official' 跳过；L2 训练集 = 已标注行（≥30 才启用）；
    L3 失败回退 L2/L1；全不中 → fallback（domain 置 NULL 保持待标）。
    """
    stats = {"l1": 0, "l2": 0, "l3": 0, "fallback": 0, "skipped_official": 0}
    where = "annotated_by IS NULL"
    args: tuple = ()
    if section:
        where += " AND section=?"
        args = (section,)
    rows = conn.execute(
        f"SELECT qid, section, text_en, domain, skill FROM questions WHERE {where}",
        args).fetchall()

    # 官方行计数（无论 section 过滤与否）
    stats["skipped_official"] = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE annotated_by='official'").fetchone()["n"]

    labeled = conn.execute(
        "SELECT text_en, section, domain FROM questions "
        "WHERE annotated_by IS NOT NULL AND domain IS NOT NULL").fetchall()

    def _build_l2(sec: str):
        rows_sec = [r for r in labeled if r["section"] == sec]
        if len(rows_sec) < 30:
            return None
        if sec == "rw":
            return WordNB().fit([r["text_en"] for r in rows_sec],
                                [r["domain"] for r in rows_sec])
        return CharNgramNB().fit([r["text_en"] for r in rows_sec],
                                 [r["domain"] for r in rows_sec])

    nb_rw, nb_math = None, None
    for r in rows:
        sec = r["section"]
        if sec == "rw":
            res = l1_classify_rw(r["text_en"])
            domain, qtype, skill, tpl = res["domain"], res["qtype"], None, None
        else:
            res = l1_classify_math(r["text_en"])
            domain, qtype, skill, tpl = (res["domain"], None,
                                         res["skill"], res["template_id"])
        method = "rule"
        if domain is None:
            if sec == "rw":
                if nb_rw is None:
                    nb_rw = _build_l2("rw")
                if nb_rw:
                    domain = nb_rw.predict(r["text_en"])
                    method = "nb"
            else:
                if nb_math is None:
                    nb_math = _build_l2("math")
                if nb_math:
                    domain = nb_math.predict(r["text_en"])
                    method = "nb"
        if domain is None:
            stats["fallback"] += 1
            continue  # 保持未标注，等 L3 人工批次
        if use_l3 and cfg_llm:
            from ..report.llm import l3_classify
            try:
                out = l3_classify(r["text_en"], sec, cfg_llm)
                if out and out.get("domain"):
                    domain = out["domain"]
                    if sec == "rw":
                        qtype = out.get("qtype") or qtype
                    else:
                        skill = out.get("skill") or skill
                        tpl = out.get("template_id") or tpl
                    method = "llm"
            except Exception:
                pass
        conn.execute(
            "UPDATE questions SET domain=?, qtype=?, skill=?, template_id=?, "
            "annotated_by=? WHERE qid=?",
            (domain, qtype, skill, tpl, method, r["qid"]))
        stats["l1" if method == "rule" else ("l2" if method == "nb" else "l3")] += 1
    conn.commit()
    return stats
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_annotate_batch.py -v`
Expected: PASS（2 passed）

再跑标注全套回归：`python -m pytest tests/test_annotate_rw.py tests/test_annotate_math.py tests/test_l2.py tests/test_annotate_batch.py -v` → 11 passed

- [ ] **Step 5: 提交**

```bash
git add src/satpred/pipeline/annotate.py src/satpred/report/__init__.py src/satpred/report/llm.py tests/test_annotate_batch.py
git commit -m "feat: L3 LLM 标注与标注编排"
```

---

## Phase 3：MVP-A 确定性分析

### Task 15: 技能频率统计

**Files:**
- Create: `src/satpred/audit/__init__.py`
- Create: `src/satpred/audit/freq.py`
- Test: `tests/test_freq.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `skill_freq_table(conn, section: str) -> pd.DataFrame`，列 `[domain, skill, n, freq]`；freq = n / 该域内总题数；只含 domain 与 skill 均非 NULL 的行
  - `domain_freq_table(conn, section: str) -> pd.DataFrame`，列 `[domain, n, freq]`；freq = n / 板块总题数

- [ ] **Step 1: 写失败测试**

`tests/test_freq.py`：

```python
"""freq.py 测试：技能/域频率表。"""
from __future__ import annotations

import sqlite3

from satpred.audit.freq import domain_freq_table, skill_freq_table


def _conn_with_data():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    rows = [
        ("m1", "math", "ALG", "alg:linear-eq-1var"),
        ("m2", "math", "ALG", "alg:linear-eq-1var"),
        ("m3", "math", "ALG", "alg:linear-functions"),
        ("m4", "math", "GEO", "geo:circles"),
        ("m5", "math", "GEO", "geo:circles"),
        ("m6", "math", "GEO", "geo:circles"),
    ]
    for qid, sec, dom, skill in rows:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, sec, "2026-03-14", "practice", dom, skill,
             f"text of {qid}", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_skill_freq_within_domain():
    df = skill_freq_table(_conn_with_data(), "math")
    assert list(df.columns) == ["domain", "skill", "n", "freq"]
    alg = df[df["domain"] == "ALG"]
    assert abs(alg["freq"].sum() - 1.0) < 1e-9
    row = alg[alg["skill"] == "alg:linear-eq-1var"].iloc[0]
    assert row["n"] == 2 and abs(row["freq"] - 2 / 3) < 1e-9


def test_domain_freq_overall():
    df = domain_freq_table(_conn_with_data(), "math")
    assert abs(df["freq"].sum() - 1.0) < 1e-9
    geo = df[df["domain"] == "GEO"].iloc[0]
    assert geo["n"] == 3 and abs(geo["freq"] - 0.5) < 1e-9
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_freq.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/audit/__init__.py`：空文件。

`src/satpred/audit/freq.py`：

```python
"""技能/域频率统计（MVP-A 基础，ARCHITECTURE §6.3）。"""
from __future__ import annotations

import sqlite3

import pandas as pd


def skill_freq_table(conn: sqlite3.Connection, section: str) -> pd.DataFrame:
    """域内技能频率。只含 domain 与 skill 均非 NULL 的行。"""
    df = pd.read_sql_query(
        "SELECT domain, skill, COUNT(*) n FROM questions "
        "WHERE section=? AND domain IS NOT NULL AND skill IS NOT NULL "
        "GROUP BY domain, skill", conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["domain", "skill", "n", "freq"])
    df["freq"] = df.groupby("domain")["n"].transform(lambda s: s / s.sum())
    return df[["domain", "skill", "n", "freq"]].sort_values(
        ["domain", "n"], ascending=[True, False]).reset_index(drop=True)


def domain_freq_table(conn: sqlite3.Connection, section: str) -> pd.DataFrame:
    """板块级域频率（与官方 spec 对照的基础）。"""
    df = pd.read_sql_query(
        "SELECT domain, COUNT(*) n FROM questions "
        "WHERE section=? AND domain IS NOT NULL GROUP BY domain",
        conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["domain", "n", "freq"])
    df["freq"] = df["n"] / df["n"].sum()
    return df[["domain", "n", "freq"]].sort_values("n", ascending=False).reset_index(drop=True)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_freq.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/audit/__init__.py src/satpred/audit/freq.py tests/test_freq.py
git commit -m "feat: 技能/域频率统计"
```

### Task 16: spec 偏差审计

**Files:**
- Create: `src/satpred/audit/spec_deviation.py`
- Test: `tests/test_spec_deviation.py`

**Interfaces:**
- Consumes: `spec_for`（Task 2）、`domain_freq_table`（Task 15）、`active_skills`（Task 3）
- Produces:
  - `spec_deviation(conn, section: str, cfg: dict) -> dict`：
    ```python
    {"n": N, "as_of": str, "alpha": float, "z_threshold": float,
     "domain_rows": [{"domain": str, "n": int, "freq": float, "spec": float,
                      "z": float, "flag": bool}],
     "skill_rows": [{"domain": str, "skill": str, "n": int, "freq": float,
                     "expected": float, "z": float, "flag": bool}],
     "assumption": "技能级期望=域内均匀分配（官方不公布 per-skill 比例）"}
    ```
  - 公式：域级 `z_k = (freq_k - spec_k) / sqrt(spec_k * (1 - spec_k) / N)`；技能级 `expected = spec[domain] / n_skills(domain)`、`z = (freq - expected) / sqrt(expected * (1 - expected) / N)`；`flag = |z| >= z_threshold`

- [ ] **Step 1: 写失败测试**

`tests/test_spec_deviation.py`：

```python
"""spec_deviation 测试：域级 z 检验与技能级均匀期望。"""
from __future__ import annotations

import sqlite3

from satpred.audit.spec_deviation import spec_deviation
from satpred.taxonomy import seed_taxonomy


def _conn_all_geo(n_geo: int = 90, n_alg: int = 10):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE taxonomy (
        term TEXT PRIMARY KEY, parent TEXT, kind TEXT, status TEXT,
        added_at TEXT, added_by TEXT)""")
    seed_taxonomy(conn)
    i = 0
    for _ in range(n_geo):
        i += 1
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"g{i}", "math", "2026-03-14", "practice", "GEO", "geo:circles",
             "circle radius", "pt", "2026-08-25"))
    for _ in range(n_alg):
        i += 1
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, "
            "domain, skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"a{i}", "math", "2026-03-14", "practice", "ALG",
             "alg:linear-eq-1var", "linear", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_domain_flag_detected():
    out = spec_deviation(_conn_all_geo(), "math",
                         {"audit": {"z_threshold": 2.0, "alpha": 0.05,
                                    "min_n_per_domain": 10}})
    geo = next(r for r in out["domain_rows"] if r["domain"] == "GEO")
    assert geo["flag"] is True
    assert abs(geo["freq"] - 0.9) < 1e-9 and abs(geo["spec"] - 0.15) < 1e-9
    assert geo["z"] > out["z_threshold"]


def test_skill_expected_equal_split():
    out = spec_deviation(_conn_all_geo(), "math",
                         {"audit": {"z_threshold": 2.0, "alpha": 0.05,
                                    "min_n_per_domain": 10}})
    geo_rows = [r for r in out["skill_rows"] if r["domain"] == "GEO"]
    # GEO 4 个技能 → expected = 0.15 / 4
    for r in geo_rows:
        assert abs(r["expected"] - 0.15 / 4) < 1e-9
    assert out["assumption"]  # 假设必须随结果声明
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_spec_deviation.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/audit/spec_deviation.py`：

```python
"""spec 偏差审计（MVP-A 核心）：域级 vs 官方 spec 常数；技能级 vs 域内均匀期望。

假设声明（DESIGN_DECISIONS D-3）：官方不公布 per-skill 比例，
技能级期望 = spec[domain] / n_skills(domain)，报告必须随结果声明此假设。
"""
from __future__ import annotations

import math
import sqlite3

from ..spec import SPEC_AS_OF, spec_for
from ..taxonomy import active_skills
from .freq import domain_freq_table, skill_freq_table


def spec_deviation(conn: sqlite3.Connection, section: str, cfg: dict) -> dict:
    audit_cfg = cfg.get("audit", {})
    z_thr = float(audit_cfg.get("z_threshold", 2.0))
    alpha = float(audit_cfg.get("alpha", 0.05))
    min_n = int(audit_cfg.get("min_n_per_domain", 30))
    spec = spec_for(section)

    ddf = domain_freq_table(conn, section)
    n_total = int(ddf["n"].sum())
    domain_rows: list[dict] = []
    for row in ddf.itertuples():
        s = spec.get(row.domain, 0.0)
        n_k = int(row.n)
        freq = float(row.freq)
        if n_k < min_n:
            z = float("nan")
            flag = False
        else:
            denom = math.sqrt(s * (1 - s) / n_total) if n_total else 0.0
            z = (freq - s) / denom if denom > 0 else float("nan")
            flag = abs(z) >= z_thr
        domain_rows.append({"domain": row.domain, "n": n_k, "freq": round(freq, 4),
                            "spec": s, "z": None if math.isnan(z) else round(z, 3),
                            "flag": flag})

    skills_by_domain = active_skills(conn, section)
    sdf = skill_freq_table(conn, section)
    skill_rows: list[dict] = []
    for row in sdf.itertuples():
        n_skills = len(skills_by_domain.get(row.domain, [])) or 1
        expected = spec.get(row.domain, 0.0) / n_skills
        denom = math.sqrt(expected * (1 - expected) / n_total) if n_total else 0.0
        z = (float(row.freq) - expected) / denom if denom > 0 else float("nan")
        skill_rows.append({
            "domain": row.domain, "skill": row.skill, "n": int(row.n),
            "freq": round(float(row.freq), 4), "expected": round(expected, 4),
            "z": None if math.isnan(z) else round(z, 3),
            "flag": abs(z) >= z_thr})

    return {"n": n_total, "as_of": SPEC_AS_OF, "alpha": alpha,
            "z_threshold": z_thr, "domain_rows": domain_rows,
            "skill_rows": skill_rows,
            "assumption": "技能级期望=域内均匀分配（官方不公布 per-skill 比例）"}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_spec_deviation.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/audit/spec_deviation.py tests/test_spec_deviation.py
git commit -m "feat: spec 偏差审计（z 检验）"
```

### Task 17: 难度分布 + 覆盖缺口

**Files:**
- Create: `src/satpred/audit/difficulty.py`
- Create: `src/satpred/audit/coverage.py`
- Test: `tests/test_difficulty_coverage.py`

**Interfaces:**
- Consumes: `active_skills`（Task 3）、`skill_freq_table`（Task 15）
- Produces:
  - `difficulty_stats(conn, section: str) -> dict`：`{"by_difficulty": {easy: n, medium: n, hard: n, unknown: n}, "by_domain_difficulty": {domain: {diff: n}}, "official_n": int, "inferred_n": int}`
  - `coverage_gaps(conn, section: str, cfg: dict) -> dict`：`{"uncovered_skills": [slug], "low_freq_skills": [{"skill": slug, "n": int, "freq": float}], "practice_missing": [slug]}`

- [ ] **Step 1: 写失败测试**

`tests/test_difficulty_coverage.py`：

```python
"""difficulty/coverage 测试。"""
from __future__ import annotations

import sqlite3

from satpred.audit.coverage import coverage_gaps
from satpred.audit.difficulty import difficulty_stats
from satpred.taxonomy import seed_taxonomy


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE taxonomy (
        term TEXT PRIMARY KEY, parent TEXT, kind TEXT, status TEXT,
        added_at TEXT, added_by TEXT)""")
    seed_taxonomy(conn)
    data = [
        ("m1", "math", "ALG", "alg:linear-eq-1var", "easy", "official", "practice"),
        ("m2", "math", "ALG", "alg:linear-eq-1var", "medium", "official", "practice"),
        ("m3", "math", "ALG", "alg:linear-functions", "hard", "inferred", "recall"),
        ("m4", "math", "GEO", "geo:circles", "medium", "official", "practice"),
        ("m5", "math", "GEO", "geo:circles", None, "inferred", "recall"),
    ]
    for qid, sec, dom, skill, diff, dsrc, stype in data:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, difficulty, difficulty_source, text_en, source, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (qid, sec, "2026-03-14", stype, dom, skill, diff, dsrc,
             f"text {qid}", "pt", "2026-08-25"))
    conn.commit()
    return conn


def test_difficulty_stats_counts():
    s = difficulty_stats(_conn(), "math")
    assert s["by_difficulty"] == {"easy": 1, "medium": 2, "hard": 1, "unknown": 1}
    assert s["official_n"] == 3 and s["inferred_n"] == 2
    assert s["by_domain_difficulty"]["ALG"]["hard"] == 1


def test_coverage_gaps_finds_uncovered_and_low():
    out = coverage_gaps(_conn(), "math",
                        {"audit": {"low_freq_threshold": 0.3}})
    assert "alg:systems-linear" in out["uncovered_skills"]  # 词表有、题库无
    assert "alg:linear-eq-1var" not in out["uncovered_skills"]
    # m3 是 recall 源 → practice 源缺 alg:linear-functions
    assert "alg:linear-functions" in out["practice_missing"]
    assert "geo:circles" not in out["practice_missing"]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_difficulty_coverage.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/audit/difficulty.py`：

```python
"""难度分布统计（MVP-A）。difficulty_source 官方/推断分列（回忆题难度有系统偏差）。"""
from __future__ import annotations

import sqlite3


def difficulty_stats(conn: sqlite3.Connection, section: str) -> dict:
    rows = conn.execute(
        "SELECT domain, difficulty, difficulty_source FROM questions "
        "WHERE section=?").fetchall()
    by_diff: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0, "unknown": 0}
    by_dom: dict[str, dict[str, int]] = {}
    official_n = inferred_n = 0
    for r in rows:
        d = r["difficulty"] or "unknown"
        by_diff[d] = by_diff.get(d, 0) + 1
        by_dom.setdefault(r["domain"] or "NULL", {}).setdefault(d, 0)
        by_dom[r["domain"] or "NULL"][d] += 1
        if r["difficulty_source"] == "official":
            official_n += 1
        elif r["difficulty_source"] == "inferred":
            inferred_n += 1
    return {"by_difficulty": by_diff, "by_domain_difficulty": by_dom,
            "official_n": official_n, "inferred_n": inferred_n}
```

`src/satpred/audit/coverage.py`：

```python
"""备考覆盖缺口审计（MVP-A）：词表有而题库无、低频技能、practice 缺位。"""
from __future__ import annotations

import sqlite3

from ..taxonomy import active_skills
from .freq import skill_freq_table


def coverage_gaps(conn: sqlite3.Connection, section: str, cfg: dict) -> dict:
    thr = float(cfg.get("audit", {}).get("low_freq_threshold", 0.03))
    skills_by_domain = active_skills(conn, section)
    all_skills = [s for v in skills_by_domain.values() for s in v]
    sdf = skill_freq_table(conn, section)
    observed = set(sdf["skill"]) if not sdf.empty else set()
    uncovered = [s for s in all_skills if s not in observed]
    low_freq = [{"skill": r.skill, "n": int(r.n), "freq": round(float(r.freq), 4)}
                for r in sdf.itertuples() if float(r.freq) < thr]
    practice_rows = conn.execute(
        "SELECT DISTINCT skill FROM questions WHERE section=? "
        "AND source_type='practice' AND skill IS NOT NULL", (section,)).fetchall()
    practice_seen = {r["skill"] for r in practice_rows}
    practice_missing = [s for s in all_skills if s in observed and s not in practice_seen]
    return {"uncovered_skills": sorted(uncovered),
            "low_freq_skills": sorted(low_freq, key=lambda d: d["freq"]),
            "practice_missing": sorted(practice_missing)}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_difficulty_coverage.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/audit/difficulty.py src/satpred/audit/coverage.py tests/test_difficulty_coverage.py
git commit -m "feat: 难度分布与覆盖缺口审计"
```

### Task 18: embedding 缓存层（含数学符号化复用）

**Files:**
- Create: `src/satpred/features/__init__.py`
- Create: `src/satpred/features/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: `normalize_text`（Task 7）
- Produces:
  - `math_symbolize(text: str) -> str`（= normalize_text(text, "math"）；独立别名供模板聚类调用）
  - `EmbeddingUnavailableError(Exception)`
  - `embed_texts(texts: list[str], model_name: str, cache_path: Path | None = None) -> np.ndarray`：sentence-transformers 懒加载；不可用 → 抛 EmbeddingUnavailableError（调用方降级，不静默）；cache_path 存在时按 sha1 命中复用、缺失增量计算并写 parquet（列 `[text_hash, dim_0..dim_{d-1}]`）

- [ ] **Step 1: 写失败测试**

`tests/test_embed.py`：

```python
"""embed.py 测试：符号化别名与缓存复用。"""
from __future__ import annotations

import numpy as np

from satpred.features import embed as em


def test_math_symbolize_alias():
    t = em.math_symbolize("If 3x + 5 = 20, what is x?")
    assert "3" not in t and "NUM" in t


def test_embed_cache_reuse(tmp_path, monkeypatch):
    cache = tmp_path / "emb.parquet"
    model_name = "fake-model"

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[float(ord(t[0]) % 7) / 7.0] * 4 for t in texts])

    monkeypatch.setattr(em, "_load_model", lambda name: FakeModel())
    texts = ["alpha beta", "gamma delta"]
    v1 = em.embed_texts(texts, model_name, cache_path=cache)
    assert v1.shape == (2, 4)
    calls = {"n": 0}

    def counting(name):
        calls["n"] += 1
        return FakeModel()

    monkeypatch.setattr(em, "_load_model", counting)
    v2 = em.embed_texts(texts, model_name, cache_path=cache)
    assert calls["n"] == 0  # 全部缓存命中，不再加载模型
    assert np.allclose(v1, v2)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_embed.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/features/__init__.py`：空文件。

`src/satpred/features/embed.py`：

```python
"""embedding 计算 + parquet 缓存（缺失时抛错由调用方降级，不静默）。

缓存键 = sha1(文本)；模型升级（model_name 变）→ 缓存文件变 → 全量重算。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..pipeline.clean import normalize_text


def math_symbolize(text: str) -> str:
    """数学符号化（= normalize_text(..., 'math')），模板聚类前调用。"""
    return normalize_text(text, "math")


class EmbeddingUnavailableError(Exception):
    """sentence-transformers 不可用（未安装/加载失败）。"""


def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise EmbeddingUnavailableError(
            "sentence-transformers not installed (pip install 'satpred[embed]')") from e
    return SentenceTransformer(model_name)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def embed_texts(texts: list[str], model_name: str,
                cache_path: Path | None = None) -> np.ndarray:
    import pandas as pd

    by_hash: dict[str, str] = {_hash(t): t for t in texts}
    cached: dict[str, np.ndarray] = {}
    if cache_path and cache_path.exists():
        df = pd.read_parquet(cache_path)
        for r in df.itertuples():
            if r.text_hash in by_hash:
                dims = [c for c in df.columns if c.startswith("dim_")]
                cached[r.text_hash] = np.array([getattr(r, c) for c in dims], dtype=float)
    missing = [t for h, t in by_hash.items() if h not in cached]
    if missing:
        model = _load_model(model_name)
        vecs = np.asarray(model.encode(missing, normalize_embeddings=True), dtype=float)
        if cache_path:
            dim_cols = [f"dim_{i}" for i in range(vecs.shape[1])]
            new_df = pd.DataFrame(
                {**{"text_hash": [_hash(t) for t in missing]},
                 **{c: vecs[:, i] for i, c in enumerate(dim_cols)}})
            if cache_path.exists():
                old = pd.read_parquet(cache_path)
                new_df = pd.concat([old, new_df], ignore_index=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            new_df.to_parquet(cache_path, index=False)
        for h, v in zip([_hash(t) for t in missing], vecs):
            cached[h] = v
    return np.stack([cached[_hash(t)] for t in texts])
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_embed.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/features/__init__.py src/satpred/features/embed.py tests/test_embed.py
git commit -m "feat: embedding 计算与 parquet 缓存"
```

### Task 19: 模板聚类 + 词典

**Files:**
- Create: `src/satpred/audit/templates.py`
- Modify: `src/satpred/cli.py`（templates_build 函数体）
- Test: `tests/test_templates.py`

**Interfaces:**
- Consumes: `embed_texts/EmbeddingUnavailableError/math_symbolize`（Task 18）、`templates` 表 DDL（Task 4）
- Produces:
  - `_name_cluster(texts: list[str], max_terms: int = 3) -> str`：top 字符 4-gram 按频拼接
  - `build_template_clusters(conn, cfg: dict) -> dict`：数学题 → embed → HDBSCAN(min_cluster_size) → 命名 → 写 templates 表（status=active）+ 回填 questions.template_id；embedding 不可用 → `{"fallback": True}`；hdbscan 不可用 → 余弦贪心回退；题库数学题 < min_samples_for_cluster → `{"fallback": True, "reason": ...}`
  - 返回 `{"n_clusters": int, "n_noise": int, "named": {cluster_id: name}, "fallback": bool}`
  - `template_freq_table(conn) -> pd.DataFrame`，列 `[template_id, domain, n, freq]`

- [ ] **Step 1: 写失败测试**

`tests/test_templates.py`：

```python
"""templates 测试：簇命名与余弦回退路径。"""
from __future__ import annotations

import numpy as np

from satpred.audit import templates as tp
from satpred.audit.templates import build_template_clusters, template_freq_table
from satpred.db import init_db
from satpred.taxonomy import seed_taxonomy


def test_name_cluster_top_ngrams():
    name = tp._name_cluster(["quadratic vertex form", "quadratic vertex",
                             "vertex of parabola"], max_terms=2)
    assert name and len(name.split("-")) == 2


def test_build_fallback_assigns_two_groups(tmp_path, monkeypatch):
    db = tmp_path / "c.db"
    conn = init_db(db)
    seed_taxonomy(conn)
    for i in range(6):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, annotated_by, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (f"q{i}", "math", "2026-03-14", "practice", "ADV",
             "alg:linear-eq-1var", f"x^2 + {i}x + 4 = 0 find roots",
             "pt", "rule", "2026-08-25"))
    for i in range(6):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, annotated_by, collected_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", "math", "2026-03-14", "practice", "GEO",
             "alg:linear-eq-1var", f"circle radius {i} center equation",
             "pt", "rule", "2026-08-25"))
    conn.commit()

    # 让 hdbscan 不可用 → 走余弦贪心回退；embed_texts 被 monkeypatch 掉
    monkeypatch.setattr("builtins.__import__", _no_hdbscan_import)

    def fake_embed(texts, model_name, cache_path=None):
        # 符号化后 q 组含 x^2、s 组含 circle，给正交向量
        return np.array([[1.0, 0.0] if "x^2" in t else [0.0, 1.0]
                         for t in texts])

    monkeypatch.setattr(tp, "embed_texts", fake_embed)
    out = build_template_clusters(conn, {"templates": {
        "min_cluster_size": 5, "new_template_cos_threshold": 0.75,
        "embedding_model": "fake", "min_samples_for_cluster": 1}})
    assert out["n_clusters"] == 2 and out["fallback"] is False
    fdf = template_freq_table(conn)
    assert set(fdf["template_id"]) == set(out["named"].values())
    n_tpl = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE template_id IS NOT NULL").fetchone()["n"]
    assert n_tpl == 12


def _no_hdbscan_import(name, *args, **kwargs):
    if name == "hdbscan":
        raise ImportError("hdbscan disabled in test")
    import builtins
    return builtins.__import__(name, *args, **kwargs)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_templates.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/audit/templates.py`：

```python
"""数学模板聚类 + 词典（MVP-A；模板 = 有限题面结构空间，TAXONOMY §3）。

主路径：符号化文本 → embedding → HDBSCAN → 簇命名（n-gram）。
降级路径（ARCHITECTURE §8）：embedding 不可用 → 跳过聚类只报 reason；
hdbscan 不可用 → 余弦贪心分配（与现有模板质心最近，低于阈值建新模板）。
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from ..features.embed import EmbeddingUnavailableError, embed_texts, math_symbolize

_STOP_GRAMS = {"tion", "the ", " of ", " and ", "what", "which", "that", "for "}


def _name_cluster(texts: list[str], max_terms: int = 3) -> str:
    grams: Counter = Counter()
    for t in texts:
        s = re.sub(r"[^a-z0-9 ]", "", t.lower())
        grams.update({s[i:i + 4] for i in range(max(len(s) - 3, 1))
                      if s[i:i + 4] not in _STOP_GRAMS and not s[i:i + 4].isdigit()})
    top = [g for g, _ in grams.most_common(max_terms) if len(g) >= 3]
    return "-".join(top[:max_terms]) or "cluster"


def template_freq_table(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT q.template_id, q.domain, COUNT(*) n FROM questions q "
        "WHERE q.template_id IS NOT NULL GROUP BY q.template_id, q.domain", conn)
    if df.empty:
        return pd.DataFrame(columns=["template_id", "domain", "n", "freq"])
    df["freq"] = df["n"] / df["n"].sum()
    return df[["template_id", "domain", "n", "freq"]].sort_values(
        "n", ascending=False).reset_index(drop=True)


def build_template_clusters(conn: sqlite3.Connection, cfg: dict) -> dict:
    tcfg = cfg.get("templates", {})
    min_size = int(tcfg.get("min_cluster_size", 5))
    model_name = tcfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    min_samples = int(tcfg.get("min_samples_for_cluster", 200))
    cos_thr = float(tcfg.get("new_template_cos_threshold", 0.75))

    rows = conn.execute(
        "SELECT qid, text_en, domain FROM questions "
        "WHERE section='math' AND text_en IS NOT NULL").fetchall()
    if len(rows) < min_samples:
        return {"n_clusters": 0, "n_noise": 0, "named": {}, "fallback": True,
                "reason": f"math questions {len(rows)} < min_samples_for_cluster {min_samples}"}
    qids = [r["qid"] for r in rows]
    texts = [math_symbolize(r["text_en"]) for r in rows]
    try:
        vecs = embed_texts(texts, model_name)
    except EmbeddingUnavailableError:
        return {"n_clusters": 0, "n_noise": 0, "named": {}, "fallback": True,
                "reason": "embedding unavailable"}
    try:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size).fit(vecs)
        labels = np.asarray(clusterer.labels_)
    except ImportError:
        labels = _greedy_cosine_assign(vecs, cos_thr)
    named: dict[int, str] = {}
    now = datetime.now().isoformat(timespec="seconds")
    for i, qid in enumerate(qids):
        lab = int(labels[i])
        if lab < 0:
            continue
        if lab not in named:
            idx = [j for j, l in enumerate(labels) if int(l) == lab]
            name = f"tpl:auto-{_name_cluster([texts[j] for j in idx])}"
            domain = rows[i]["domain"] or "ADV"
            conn.execute(
                "INSERT OR IGNORE INTO templates(template_id, section, domain, "
                "name, canonical_pattern, seed_exemplars, status, added_at, added_by) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (name, "math", domain, name, None, None, "active", now, "cluster"))
            named[lab] = name
        conn.execute("UPDATE questions SET template_id=? WHERE qid=?",
                     (named[lab], qid))
    conn.commit()
    return {"n_clusters": len(named), "n_noise": int((labels < 0).sum()),
            "named": {str(k): v for k, v in named.items()}, "fallback": False}


def _greedy_cosine_assign(vecs: np.ndarray, cos_thr: float) -> np.ndarray:
    """余弦贪心回退：与现有簇质心最近；低于阈值建新簇。"""
    norms = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
    labels = np.full(len(vecs), -1, dtype=int)
    next_lab = 0
    centroids: dict[int, np.ndarray] = {}
    for i in range(len(vecs)):
        best, best_sim = -1, -1.0
        for lab, c in centroids.items():
            sim = float(norms[i] @ (c / (np.linalg.norm(c) + 1e-12)))
            if sim > best_sim:
                best, best_sim = lab, sim
        if best >= 0 and best_sim >= cos_thr:
            labels[i] = best
        else:
            labels[i] = next_lab
            centroids[next_lab] = vecs[i]
            next_lab += 1
    return labels
```

`src/satpred/cli.py` 替换 templates_build 函数体：

```python
def templates_build(section: str, min_cluster_size: int) -> None:
    """数学题符号化 → embedding → 聚类 → 模板词典。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .audit.templates import build_template_clusters, template_freq_table
    tcfg = dict(cfg.section("templates"))
    tcfg["min_cluster_size"] = min_cluster_size
    out = build_template_clusters(conn, {"templates": tcfg})
    if out.get("fallback"):
        click.echo(f"⚠️ 模板聚类降级: {out.get('reason', 'unknown')}")
        return
    click.echo(f"✅ 模板聚类: {out['n_clusters']} 簇, 噪声 {out['n_noise']} 题")
    fdf = template_freq_table(conn)
    click.echo(fdf.to_string(index=False))
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_templates.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/audit/templates.py src/satpred/cli.py tests/test_templates.py
git commit -m "feat: 模板聚类与词典"
```

### Task 19b: audit 命令接线

**Files:**
- Modify: `src/satpred/cli.py`（audit 函数体）
- Test: `tests/test_cli.py`（追加 audit 冒烟）

**Interfaces:**
- Consumes: `spec_deviation/difficulty_stats/coverage_gaps`（Task 16/17）、`audits` 表（Task 4）
- Produces: `audit` 命令可用；`--format json` 输出 JSON 到 stdout；结果写 audits 表

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py` 追加：

```python
def test_audit_smoke(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "audit.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    CliRunner().invoke(main, ["collect", "--synth"])
    result = CliRunner().invoke(main, ["audit", "--section", "math", "--format", "json"])
    assert result.exit_code == 0
    import json
    payload = json.loads(result.output)
    assert "spec_deviation" in payload and "coverage" in payload
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py::test_audit_smoke -v`
Expected: FAIL（audit 仍是 `not implemented`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py` 替换 audit 函数体：

```python
def audit(section: str, fmt: str) -> None:
    """MVP-A 确定性分析面板：spec 偏差 / 难度分布 / 覆盖缺口。"""
    import json as _json
    from datetime import datetime

    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .audit.coverage import coverage_gaps
    from .audit.difficulty import difficulty_stats
    from .audit.spec_deviation import spec_deviation

    sections = ["rw", "math"] if section == "all" else [section]
    out = {}
    for sec in sections:
        payload = {
            "spec_deviation": spec_deviation(conn, sec, cfg.data),
            "difficulty": difficulty_stats(conn, sec),
            "coverage": coverage_gaps(conn, sec, cfg.data),
        }
        out[sec] = payload
        conn.execute(
            "INSERT INTO audits(audit_type, section, computed_at, params_json, "
            "payload_json) VALUES(?,?,?,?,?)",
            ("panel", sec, datetime.now().isoformat(timespec="seconds"),
             _json.dumps({"z_threshold": cfg.data["audit"]["z_threshold"]}),
             _json.dumps(payload)))
    conn.commit()
    if fmt == "json":
        click.echo(_json.dumps(out, ensure_ascii=False, indent=2))
        return
    for sec, payload in out.items():
        click.echo(f"\n## {sec.upper()} spec 偏差（域级）")
        for r in payload["spec_deviation"]["domain_rows"]:
            mark = "⚠️" if r["flag"] else "  "
            click.echo(f"{mark} {r['domain']}: 观测 {r['freq']:.1%} vs spec "
                       f"{r['spec']:.1%} (z={r['z']})")
        click.echo(f"覆盖缺口: 未覆盖 {len(payload['coverage']['uncovered_skills'])} 技能, "
                   f"practice 缺位 {len(payload['coverage']['practice_missing'])} 技能")
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（4 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
git commit -m "feat: audit 命令接线"
```

---

## Phase 4：回测与 kill 裁决

### Task 20: 场次枚举 + 基线 B1-B5

**Files:**
- Create: `src/satpred/eval/__init__.py`
- Create: `src/satpred/eval/baselines.py`
- Test: `tests/test_baselines.py`

**Interfaces:**
- Consumes: `spec_for/domains_for`（Task 2）、`active_skills`（Task 3）
- Produces（所有 dist 键 = 活动技能 slug，值 = 概率，和为 1）：
  - `eval_sessions(conn, start: str, end: str) -> list[str]`：sessions 表 + questions(source_type='recall') 中 exam_date ∈ [start, end] 的去重升序列表（排除空串）
  - `uniform_skill_dist(conn, section) -> dict[str, float]`（B1）
  - `b5_skill_dist(conn, section) -> dict[str, float]`（B5-skill = spec[domain] / n_skills(domain)，DESIGN_DECISIONS D-3）
  - `longrun_skill_marginal(conn, section, as_of: str) -> dict[str, float]`（B2，recall 源历史提及占比，as_of 前；零样本 → uniform）
  - `persistence_skill_dist(conn, section, prev_session: str) -> dict[str, float]`（B3，上一场次实际；无数据 → uniform）
  - `actual_skill_dist(conn, session: str, section: str) -> dict[str, float]`（该场次 recall 源技能实际分布；零样本 → {}）

- [ ] **Step 1: 写失败测试**

`tests/test_baselines.py`：

```python
"""baselines 测试：场次枚举与 B1/B5/B3。"""
from __future__ import annotations

import sqlite3

from satpred.eval.baselines import (actual_skill_dist, b5_skill_dist,
                                    eval_sessions, persistence_skill_dist,
                                    uniform_skill_dist)
from satpred.taxonomy import seed_taxonomy


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE taxonomy (
        term TEXT PRIMARY KEY, parent TEXT, kind TEXT, status TEXT,
        added_at TEXT, added_by TEXT)""")
    conn.execute("""CREATE TABLE sessions (
        exam_date TEXT PRIMARY KEY, region TEXT, exam_type TEXT,
        n_questions INTEGER DEFAULT 0, n_recalls INTEGER DEFAULT 0,
        perceived_difficulty REAL, perceived_difficulty_votes INTEGER DEFAULT 0,
        updated_at TEXT)""")
    seed_taxonomy(conn)
    data = [
        ("r1", "math", "2026-03-14", "recall", "ALG", "alg:linear-eq-1var"),
        ("r2", "math", "2026-03-14", "recall", "ALG", "alg:linear-eq-1var"),
        ("r3", "math", "2026-03-14", "recall", "GEO", "geo:circles"),
        ("r4", "math", "2026-04-11", "recall", "ALG", "alg:linear-eq-1var"),
        ("r5", "math", "2026-04-11", "recall", "GEO", "geo:circles"),
        ("r6", "math", "2026-04-11", "recall", "GEO", "geo:circles"),
    ]
    for qid, sec, d, st, dom, sk in data:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, sec, d, st, dom, sk, "text", "reddit", "2026-08-25"))
    conn.commit()
    return conn


def test_eval_sessions_sorted_unique():
    conn = _conn()
    assert eval_sessions(conn, "2026-01-01", "2026-12-31") == \
        ["2026-03-14", "2026-04-11"]


def test_b5_skill_split_matches_spec():
    conn = _conn()
    d = b5_skill_dist(conn, "math")
    assert abs(sum(d.values()) - 1.0) < 1e-9
    # ALG 5 技能 → 每技能 0.35/5 = 0.07
    assert abs(d["alg:linear-eq-1var"] - 0.35 / 5) < 1e-9


def test_persistence_uses_prev_actual():
    conn = _conn()
    d = persistence_skill_dist(conn, "math", "2026-03-14")
    assert abs(d["alg:linear-eq-1var"] - 2 / 3) < 1e-9
    assert abs(d["geo:circles"] - 1 / 3) < 1e-9
    empty = actual_skill_dist(conn, "2026-09-12", "math")
    assert empty == {}
    u = uniform_skill_dist(conn, "math")
    assert abs(sum(u.values()) - 1.0) < 1e-9
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_baselines.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/eval/__init__.py`：空文件。

`src/satpred/eval/baselines.py`：

```python
"""场次枚举 + 基线 B1-B5（B5 = 官方 spec 下推到技能级，DESIGN_DECISIONS D-3）。

所有 dist 键 = 活动技能 slug。域级分布永不作为预测输出（D-12），
B5 只作技能级基线（域内均匀分配下推）。
"""
from __future__ import annotations

import sqlite3

from ..spec import spec_for
from ..taxonomy import active_skills


def eval_sessions(conn: sqlite3.Connection, start: str, end: str) -> list[str]:
    sessions: set[str] = set()
    for r in conn.execute(
            "SELECT exam_date FROM sessions WHERE exam_date BETWEEN ? AND ?",
            (start, end)).fetchall():
        if r["exam_date"]:
            sessions.add(r["exam_date"])
    for r in conn.execute(
            "SELECT exam_date FROM questions WHERE source_type='recall' "
            "AND exam_date BETWEEN ? AND ?", (start, end)).fetchall():
        if r["exam_date"]:
            sessions.add(r["exam_date"])
    return sorted(sessions)


def _all_skills(conn: sqlite3.Connection, section: str) -> list[str]:
    return [s for v in active_skills(conn, section).values() for s in v]


def uniform_skill_dist(conn: sqlite3.Connection, section: str) -> dict[str, float]:
    skills = _all_skills(conn, section)
    return {s: 1.0 / len(skills) for s in skills}


def b5_skill_dist(conn: sqlite3.Connection, section: str) -> dict[str, float]:
    spec = spec_for(section)
    out: dict[str, float] = {}
    for domain, skills in active_skills(conn, section).items():
        share = spec.get(domain, 0.0) / max(len(skills), 1)
        for s in skills:
            out[s] = share
    total = sum(out.values()) or 1.0
    return {s: v / total for s, v in out.items()}


def actual_skill_dist(conn: sqlite3.Connection, session: str,
                      section: str) -> dict[str, float]:
    rows = conn.execute(
        "SELECT skill, COUNT(*) n FROM questions WHERE section=? "
        "AND source_type='recall' AND exam_date=? AND skill IS NOT NULL "
        "GROUP BY skill", (section, session)).fetchall()
    total = sum(r["n"] for r in rows)
    if total == 0:
        return {}
    return {r["skill"]: r["n"] / total for r in rows}


def longrun_skill_marginal(conn: sqlite3.Connection, section: str,
                           as_of: str) -> dict[str, float]:
    rows = conn.execute(
        "SELECT skill, COUNT(*) n FROM questions WHERE section=? "
        "AND source_type='recall' AND exam_date < ? AND skill IS NOT NULL "
        "GROUP BY skill", (section, as_of)).fetchall()
    total = sum(r["n"] for r in rows)
    if total == 0:
        return uniform_skill_dist(conn, section)
    return {r["skill"]: r["n"] / total for r in rows}


def persistence_skill_dist(conn: sqlite3.Connection, section: str,
                           prev_session: str) -> dict[str, float]:
    d = actual_skill_dist(conn, prev_session, section)
    return d if d else uniform_skill_dist(conn, section)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_baselines.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/eval/__init__.py src/satpred/eval/baselines.py tests/test_baselines.py
git commit -m "feat: 场次枚举与基线 B1-B5"
```

### Task 21: walk-forward 回测 + 指标

**Files:**
- Create: `src/satpred/eval/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: `eval_sessions/actual_skill_dist/persistence_skill_dist`（Task 20）、`Prediction/RisingItem`（Task 24 定义——本任务用本地 FakeModel，字段契约与 Task 24 一致：`pred.dist: dict[str, float]`、`pred.rising: list`、`pred.meta: dict`）
- Produces:
  - `metrics_for(pred_dist: dict[str, float], actual_dist: dict[str, float]) -> dict`（top1/top3/kl/brier/ece；actual 空 → 全 0）
  - `rising_metrics(pred_rising: list, actual_rising: list) -> dict`（p_at5/r_at5；按 .key 集合比较）
  - `run_backtest(conn, model, sessions: list[str], section: str) -> dict`：`{"by_session": [{session, metrics...}], "aggregate": {metric: mean}}`；fit 只用场次前数据（防泄漏：`SELECT ... WHERE exam_date < ? AND source_type='recall'`）

- [ ] **Step 1: 写失败测试**

`tests/test_backtest.py`：

```python
"""backtest 测试：指标与 walk-forward 主循环。"""
from __future__ import annotations

import sqlite3

from satpred.eval.backtest import metrics_for, rising_metrics, run_backtest
from satpred.eval.baselines import eval_sessions
from satpred.taxonomy import seed_taxonomy


class FakeModel:
    name = "fake"

    def __init__(self):
        self.fit_calls = 0
        self.last_fit_n = 0

    def fit(self, questions, signals=None):
        self.fit_calls += 1
        self.last_fit_n = len(questions)

    def predict(self, session):
        return type("P", (), {
            "dist": {"alg:linear-eq-1var": 1.0},
            "rising": [],
            "meta": {"model": "fake"},
        })()


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE taxonomy (
        term TEXT PRIMARY KEY, parent TEXT, kind TEXT, status TEXT,
        added_at TEXT, added_by TEXT)""")
    seed_taxonomy(conn)
    for i in range(3):
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (f"r{i}", "math", "2026-03-14", "recall", "ALG",
             "alg:linear-eq-1var", "t", "reddit", "2026-08-25"))
    conn.commit()
    return conn


def test_metrics_for_basics():
    m = metrics_for({"a": 1.0, "b": 0.0}, {"a": 0.6, "b": 0.4})
    assert m["top1"] == 1.0
    assert 0.0 < m["kl"] < 1.0
    assert 0.0 <= m["brier"] <= 1.0
    empty = metrics_for({"a": 1.0, "b": 0.0}, {})
    assert empty["top1"] == 0.0


def test_run_backtest_walk_forward_no_leak():
    conn = _conn()
    sessions = eval_sessions(conn, "2026-01-01", "2026-12-31")
    model = FakeModel()
    out = run_backtest(conn, model, sessions, "math")
    assert out["aggregate"]["top1"] == 1.0  # fake 预测恒中
    # 防泄漏：fit 数据必须不含评估场次自身（exam_date < session）
    assert model.last_fit_n == 0
    assert model.fit_calls == 1


def test_rising_metrics_set_overlap():
    class R:
        def __init__(self, key):
            self.key = key
    m = rising_metrics([R("a"), R("b"), R("c"), R("d"), R("e")],
                       [R("c"), R("d"), R("e"), R("f"), R("g")])
    assert m["p_at5"] == 3 / 5 and m["r_at5"] == 3 / 5
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_backtest.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/eval/backtest.py`：

```python
"""Walk-forward 回测（场次粒度）+ 指标（IELTS MODEL_MECHANISM §5/§6 移植）。

防泄漏硬约束：fit 只用场次之前的数据；信号只用已存档快照；
实际分布 = 题库最终版 recall 数据。
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .baselines import actual_skill_dist


def metrics_for(pred_dist: dict[str, float],
                actual_dist: dict[str, float]) -> dict[str, float]:
    if not actual_dist:
        return {"top1": 0.0, "top3": 0.0, "kl": 0.0, "brier": 0.0, "ece": 0.0}
    keys = sorted(actual_dist)
    p = np.array([pred_dist.get(k, 0.0) for k in keys], dtype=float)
    a = np.array([actual_dist[k] for k in keys], dtype=float)
    p = np.clip(p, 1e-12, 1)
    p = p / p.sum()
    a = a / a.sum()
    top1 = float(np.argmax(p) == np.argmax(a))
    top3 = float(np.argmax(a) in np.argsort(p)[-3:])
    kl = float((a * np.log(a / p)).sum())
    brier = float(np.mean((p - a) ** 2))
    ece = 0.0
    for lo in np.linspace(0, 1, 11)[:-1]:
        hi = lo + 0.1
        idx = (p >= lo) & (p < hi)
        if idx.any():
            ece += idx.sum() * abs(a[idx].mean() - p[idx].mean())
    ece = ece / len(a) if len(a) else 0.0
    return {"top1": top1, "top3": top3, "kl": round(kl, 4),
            "brier": round(brier, 4), "ece": round(ece, 4)}


def rising_metrics(pred_rising: list, actual_rising: list) -> dict[str, float]:
    p5 = {r.key for r in pred_rising[:5]}
    a5 = {r.key for r in actual_rising[:5]}
    if not a5:
        return {"p_at5": 0.0, "r_at5": 0.0}
    inter = p5 & a5
    return {"p_at5": len(inter) / 5, "r_at5": len(inter) / len(a5)}


def run_backtest(conn: sqlite3.Connection, model, sessions: list[str],
                 section: str) -> dict:
    by_session: list[dict] = []
    for s in sessions:
        df = pd.read_sql_query(
            "SELECT * FROM questions WHERE source_type='recall' "
            "AND section=? AND exam_date < ?", conn, params=(section, s))
        model.fit(df)
        pred = model.predict(s)
        actual = actual_skill_dist(conn, s, section)
        m = metrics_for(pred.dist, actual)
        by_session.append({"session": s, **m})
    agg: dict[str, float] = {}
    if by_session:
        for k in ("top1", "top3", "kl", "brier", "ece"):
            agg[k] = round(float(np.mean([r[k] for r in by_session])), 4)
    else:
        agg = {"top1": 0.0, "top3": 0.0, "kl": 0.0, "brier": 0.0, "ece": 0.0}
    return {"by_session": by_session, "aggregate": agg}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_backtest.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/eval/backtest.py tests/test_backtest.py
git commit -m "feat: walk-forward 回测与指标"
```

### Task 22: kill-criteria 裁决器 + backtest 命令接线

**Files:**
- Create: `src/satpred/eval/kill.py`
- Modify: `src/satpred/cli.py`（backtest 函数体 + 追加 `_load_model` 辅助函数 + 顶部 `import numpy as np`）
- Test: `tests/test_kill.py`

**Interfaces:**
- Consumes: 无（纯函数）；`run_backtest/rising_metrics`（Task 21，cli 层使用）
- Produces:
  - `decide_mode(model_agg: dict, baseline_agg: dict[str, dict], n_eval_sessions: int, cfg: dict) -> tuple[str, dict]`
    - model_agg 需含键 `top1`（可选 `p_at5`）；baseline_agg = {"b1": {top1: ...}, ...}
    - 规则（DESIGN_DECISIONS D-3，阈值从 cfg["kill"] 读）：
      - K3：n_eval_sessions < min_eval_sessions → ("descriptive", {"reasons": ["K3 样本不足"]})
      - K1：top1_gain = model.top1 − max(baseline top1)；p_gain = model.p_at5 − max(baseline p_at5)；若 top1_gain < top1_gain_pp 且 p_gain < p_at5_gain_pp → descriptive；否则 predictive
      - 返回 `(mode, {"reasons": [...], "top1_gain_pp": float, "p_at5_gain_pp": float, "best_baseline_top1": float})`

- [ ] **Step 1: 写失败测试**

`tests/test_kill.py`：

```python
"""kill.py 测试：K1/K3 全分支。"""
from __future__ import annotations

from satpred.eval.kill import decide_mode

CFG = {"kill": {"min_eval_sessions": 10, "top1_gain_pp": 3.0,
                "p_at5_gain_pp": 5.0}}


def test_k3_insufficient_sessions():
    mode, rep = decide_mode({"top1": 0.9}, {"b5": {"top1": 0.1}}, 9, CFG)
    assert mode == "descriptive"
    assert "K3" in " ".join(rep["reasons"])


def test_k1_fail_downgrades_to_descriptive():
    mode, rep = decide_mode({"top1": 0.50, "p_at5": 0.20},
                            {"b5": {"top1": 0.49, "p_at5": 0.18}}, 12, CFG)
    assert mode == "descriptive"
    assert rep["top1_gain_pp"] < 3.0 and rep["p_at5_gain_pp"] < 5.0


def test_k1_pass_by_top1_margin():
    mode, rep = decide_mode({"top1": 0.60, "p_at5": 0.0},
                            {"b5": {"top1": 0.55, "p_at5": 0.0}}, 12, CFG)
    assert mode == "predictive"
    assert rep["top1_gain_pp"] >= 3.0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_kill.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/eval/kill.py`：

```python
"""kill-criteria 裁决器（DESIGN_DECISIONS D-3；ARCHITECTURE §7）。

唯一裁决入口：radar 命令与报告都必须消费 decide_mode 的结果。
K1: 模型 top-1 超最强基线 < +3pp 且 P@5 增益 < +5pp → descriptive。
K3: 评估场次 < min_eval_sessions → 不跑回测/强制 descriptive。
（K2 数据管道检查在 signals/reddit 与 cli radar 实现。）
"""
from __future__ import annotations


def decide_mode(model_agg: dict, baseline_agg: dict[str, dict],
                n_eval_sessions: int, cfg: dict) -> tuple[str, dict]:
    kcfg = cfg.get("kill", {})
    min_sessions = int(kcfg.get("min_eval_sessions", 10))
    top1_pp = float(kcfg.get("top1_gain_pp", 3.0))
    p_pp = float(kcfg.get("p_at5_gain_pp", 5.0))

    if n_eval_sessions < min_sessions:
        return "descriptive", {
            "reasons": [f"K3 评估场次不足: {n_eval_sessions} < {min_sessions}"],
            "top1_gain_pp": 0.0, "p_at5_gain_pp": 0.0, "best_baseline_top1": 0.0}

    best_top1 = max((b.get("top1", 0.0) for b in baseline_agg.values()), default=0.0)
    best_p = max((b.get("p_at5", 0.0) for b in baseline_agg.values()), default=0.0)
    top1_gain = float(model_agg.get("top1", 0.0)) - best_top1
    p_gain = float(model_agg.get("p_at5", 0.0)) - best_p
    reasons: list[str] = []
    if top1_gain < top1_pp:
        reasons.append(f"K1 top-1 增益不足: {top1_gain:.2f}pp < {top1_pp}pp")
    if p_gain < p_pp:
        reasons.append(f"K1 P@5 增益不足: {p_gain:.2f}pp < {p_pp}pp")
    if reasons:
        return "descriptive", {"reasons": reasons,
                              "top1_gain_pp": round(top1_gain, 2),
                              "p_at5_gain_pp": round(p_gain, 2),
                              "best_baseline_top1": round(best_top1, 4)}
    return "predictive", {"reasons": ["K1 通过"],
                          "top1_gain_pp": round(top1_gain, 2),
                          "p_at5_gain_pp": round(p_gain, 2),
                          "best_baseline_top1": round(best_top1, 4)}
```

`src/satpred/cli.py` 替换 backtest 函数体：

```python
def backtest(route: str, from_: str | None, to: str | None, show: bool) -> None:
    """Walk-forward 回测 + 基线 B1-B5 对照 + kill 裁决。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    bt = cfg.section("backtest")
    from_ = from_ or bt.get("eval_start", "2025-03-01")
    to = to or bt.get("eval_end", "2026-06-30")

    from .eval.backtest import metrics_for, rising_metrics, run_backtest
    from .eval.baselines import (b5_skill_dist, eval_sessions, longrun_skill_marginal,
                                 persistence_skill_dist, uniform_skill_dist,
                                 actual_skill_dist)
    from .eval.kill import decide_mode

    sessions = eval_sessions(conn, from_, to)
    if not sessions:
        click.echo("❌ 评估区间内无场次数据（先 sat collect）")
        sys.exit(1)
    click.echo(f"评估场次 {len(sessions)}: {sessions[0]} .. {sessions[-1]}")

    # 对每个场次用各基线预测 → 与模型同口径聚合
    baseline_agg: dict[str, dict] = {}
    for name, fn in [("b1_uniform", uniform_skill_dist),
                     ("b5_spec", b5_skill_dist)]:
        metrics = []
        for s in sessions:
            dist = fn(conn, "math")
            metrics.append(metrics_for(dist, actual_skill_dist(conn, s, "math")))
        baseline_agg[name] = {k: float(np.mean([m[k] for m in metrics]))
                              for k in ("top1", "top3", "kl", "brier", "ece")}

    model = _load_model(route)
    if model is None:
        click.echo(f"❌ 模型 {route} 未注册", err=True)
        sys.exit(1)
    result = run_backtest(conn, model, sessions, "math")
    agg = result["aggregate"]
    click.echo(f"模型 {route}: " + " | ".join(f"{k}={v:.4f}" for k, v in agg.items()))
    for name, vals in baseline_agg.items():
        click.echo(f"  {name}: " + " | ".join(f"{k}={v:.4f}" for k, v in vals.items()))

    mode, rep = decide_mode(agg, baseline_agg, len(sessions), cfg.data)
    click.echo(f"kill 裁决: {mode}（{'；'.join(rep['reasons'])}）")
    if show:
        for row in result["by_session"]:
            click.echo(f"  {row['session']}: top1={row['top1']:.3f} kl={row['kl']:.3f}")
```

并在 cli.py 顶部补充 import（若尚无）：

```python
import numpy as np
```

并在 cli.py 末尾（`if __name__` 之前）追加模型加载辅助（Task 24 的 RadarModel 将经由它加载；models.yaml 注册制）：

```python
def _load_model(route: str):
    """从 models.yaml 注册表加载模型实例。"""
    cfg = _cfg()
    entry = next((m for m in cfg.models
                  if m["name"] == route and m.get("enabled", True)), None)
    if entry is None:
        return None
    mod_name, cls_name = entry["class"].rsplit(".", 1)
    mod = __import__(mod_name, fromlist=[cls_name])
    cls = getattr(mod, cls_name)
    params = cfg.section(route)
    return cls(**{k: v for k, v in params.items()
                  if k in cls.__init__.__code__.co_varnames})
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_kill.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/eval/kill.py src/satpred/cli.py tests/test_kill.py
git commit -m "feat: kill-criteria 裁决器与 backtest 接线"
```

---

## Phase 5：MVP-B 雷达

### Task 23: 场次计数特征

**Files:**
- Create: `src/satpred/features/session_counts.py`
- Test: `tests/test_session_counts.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `session_skill_counts(conn, section: str = "rw") -> pd.DataFrame`，列 `[exam_date, skill, n]`（source_type='recall' 行，按场次×技能聚合，skill 非 NULL）
  - `session_difficulty_series(conn) -> pd.DataFrame`，列 `[exam_date, perceived_difficulty, votes]`（sessions 表，votes > 0）
  - `to_matrix(df: pd.DataFrame, skills: list[str]) -> pd.DataFrame`（场次×技能计数矩阵，缺失填 0）

- [ ] **Step 1: 写失败测试**

`tests/test_session_counts.py`：

```python
"""session_counts 测试：场次×技能聚合。"""
from __future__ import annotations

import sqlite3

from satpred.features.session_counts import (session_difficulty_series,
                                             session_skill_counts, to_matrix)


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE questions (
        qid TEXT PRIMARY KEY, section TEXT, exam_date TEXT, source_type TEXT,
        domain TEXT, skill TEXT, qtype TEXT, template_id TEXT, difficulty TEXT,
        difficulty_source TEXT, adaptive_context TEXT, text_en TEXT,
        options_json TEXT, text_orig TEXT, source TEXT, source_url TEXT,
        recall_quality TEXT, annotated_by TEXT, collected_at TEXT)""")
    conn.execute("""CREATE TABLE sessions (
        exam_date TEXT PRIMARY KEY, region TEXT, exam_type TEXT,
        n_questions INTEGER DEFAULT 0, n_recalls INTEGER DEFAULT 0,
        perceived_difficulty REAL, perceived_difficulty_votes INTEGER DEFAULT 0,
        updated_at TEXT)""")
    for qid, d, sk in [("r1", "2026-03-14", "alg:linear-eq-1var"),
                       ("r2", "2026-03-14", "alg:linear-eq-1var"),
                       ("r3", "2026-04-11", "geo:circles")]:
        conn.execute(
            "INSERT INTO questions(qid, section, exam_date, source_type, domain, "
            "skill, text_en, source, collected_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (qid, "math", d, "recall", "ALG", sk, "t", "reddit", "2026-08-25"))
    conn.execute(
        "INSERT INTO sessions(exam_date, region, perceived_difficulty, "
        "perceived_difficulty_votes) VALUES('2026-03-14','US',0.7,42)")
    conn.commit()
    return conn


def test_session_skill_counts():
    df = session_skill_counts(_conn(), "math")
    assert list(df.columns) == ["exam_date", "skill", "n"]
    row = df[(df["exam_date"] == "2026-03-14") &
             (df["skill"] == "alg:linear-eq-1var")].iloc[0]
    assert row["n"] == 2


def test_to_matrix_fills_zeros():
    df = session_skill_counts(_conn(), "math")
    m = to_matrix(df, ["alg:linear-eq-1var", "geo:circles"])
    assert m.loc["2026-03-14", "geo:circles"] == 0
    assert m.loc["2026-04-11", "alg:linear-eq-1var"] == 0
    assert m.loc["2026-04-11", "geo:circles"] == 1


def test_session_difficulty_series():
    d = session_difficulty_series(_conn())
    assert list(d.columns) == ["exam_date", "perceived_difficulty", "votes"]
    assert d.iloc[0]["votes"] == 42
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_session_counts.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/features/session_counts.py`：

```python
"""场次粒度计数特征（MVP-B；时间轴从雅思「月」换成「场次」）。"""
from __future__ import annotations

import sqlite3

import pandas as pd


def session_skill_counts(conn: sqlite3.Connection,
                         section: str = "rw") -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT exam_date, skill, COUNT(*) n FROM questions "
        "WHERE source_type='recall' AND section=? AND skill IS NOT NULL "
        "AND exam_date != '' GROUP BY exam_date, skill",
        conn, params=(section,))
    if df.empty:
        return pd.DataFrame(columns=["exam_date", "skill", "n"])
    return df[["exam_date", "skill", "n"]].sort_values("exam_date").reset_index(drop=True)


def session_difficulty_series(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT exam_date, perceived_difficulty, perceived_difficulty_votes AS votes "
        "FROM sessions WHERE perceived_difficulty IS NOT NULL "
        "AND perceived_difficulty_votes > 0 ORDER BY exam_date", conn)
    if df.empty:
        return pd.DataFrame(columns=["exam_date", "perceived_difficulty", "votes"])
    return df


def to_matrix(df: pd.DataFrame, skills: list[str]) -> pd.DataFrame:
    """场次×技能计数矩阵（缺失填 0）。"""
    if df.empty:
        return pd.DataFrame(columns=skills)
    m = df.pivot_table(index="exam_date", columns="skill", values="n",
                       aggfunc="sum", fill_value=0)
    for s in skills:
        if s not in m.columns:
            m[s] = 0
    return m[skills]
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_session_counts.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/features/session_counts.py tests/test_session_counts.py
git commit -m "feat: 场次计数特征"
```

### Task 24: RadarModel（R1 场次版）

**Files:**
- Create: `src/satpred/models/__init__.py`
- Create: `src/satpred/models/base.py`
- Create: `src/satpred/models/radar.py`
- Test: `tests/test_radar.py`

**Interfaces:**
- Consumes: `session_skill_counts`（Task 23）、`uniform_skill_dist/active_skills`（Task 20/3）、`_load_model`（Task 22 已定义，本任务不改）
- Produces:
  - `models/base.py`：`Prediction` dataclass（`dist: dict[str, float]`、`rising: list[RisingItem]`、`ci: dict[str, tuple[float, float]]`、`mode: str = "descriptive"`、`meta: dict`）、`RisingItem` dataclass（`key/score/recent_count/trend_t/evidence`）、`RouteModel(Protocol)`
  - `RadarModel`：`name = "radar"`、`__init__(self, ewma_halflife=6, trend_window=14, topk=5, min_recent_count=3, w_z=0.4, w_tau=0.4, w_mk=0.2, dirichlet_alpha=2.0, n_bootstrap=200, seed=42)`、`fit(self, questions: pd.DataFrame, signals=None)`、`predict(self, session: str) -> Prediction`、`_poisson_z/_trend_t/_mann_kendall`（签名同 Task 26 消费处）

- [ ] **Step 1: 写失败测试**

`tests/test_radar.py`：

```python
"""RadarModel 测试：Poisson z、门槛、排序。"""
from __future__ import annotations

import pandas as pd

from satpred.models.radar import RadarModel


def _df():
    rows = []
    sessions = [f"2026-{m:02d}-01" for m in range(1, 13)]
    for i, s in enumerate(sessions):
        # alg:linear-eq-1var 每场 2 条（平稳）；geo:circles 后三场爆发
        rows.append({"exam_date": s, "skill": "alg:linear-eq-1var", "n": 2})
        if i >= 9:
            rows.append({"exam_date": s, "skill": "geo:circles", "n": 5})
    return pd.DataFrame(rows)


def test_poisson_z_values():
    m = RadarModel(ewma_halflife=6)
    counts = {"2026-01-01": 2, "2026-02-01": 2, "2026-03-01": 10}
    z = m._poisson_z(counts, sorted(counts))
    assert z > 2.0  # 突发显著
    flat = m._poisson_z({"2026-01-01": 2, "2026-02-01": 2, "2026-03-01": 2},
                        ["2026-01-01", "2026-02-01", "2026-03-01"])
    assert abs(flat) < 1.0


def test_min_recent_count_gate():
    df = _df()
    m = RadarModel(min_recent_count=7)
    m.fit(df)
    pred = m.predict("2026-12-15")
    keys = [r.key for r in pred.rising]
    assert "geo:circles" in keys      # 近三场 15 条 ≥ 7
    assert "alg:linear-eq-1var" not in keys  # 近三场 6 条 < 7，被门槛过滤


def test_rising_order_and_dist_sums():
    df = _df()
    m = RadarModel()
    m.fit(df)
    pred = m.predict("2026-12-15")
    scores = [r.score for r in pred.rising]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(pred.dist.values()) - 1.0) < 1e-9
    assert pred.mode == "descriptive"  # 模型默认不宣称预测，kill 裁决决定
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_radar.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/models/__init__.py`：空文件。

`src/satpred/models/base.py`：

```python
"""模型协议与输出契约（雅思 models/base.py 直接移植 + mode 字段）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass
class RisingItem:
    key: str
    score: float
    recent_count: int
    trend_t: float
    evidence: dict = field(default_factory=dict)


@dataclass
class Prediction:
    dist: dict[str, float]
    rising: list[RisingItem]
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    mode: str = "descriptive"  # predictive | descriptive（默认不宣称预测）
    meta: dict = field(default_factory=dict)


class RouteModel(Protocol):
    name: str

    def fit(self, questions: pd.DataFrame,
            signals: pd.DataFrame | None = None) -> None: ...

    def predict(self, session: str) -> Prediction: ...
```

`src/satpred/models/radar.py`：

```python
"""R1 场次版趋势雷达（IELTS r1.py 直接移植，时间轴月→场次）。

升温分 r_i = 0.4·z_i(Poisson 突发) + 0.4·τ_i(趋势 t) + 0.2·MK_i(Mann-Kendall)。
dist = Dirichlet 平滑技能提及分布（α=2，先验均匀）。
mode 默认 'descriptive'：模型不宣称预测，由 eval/kill.py 裁决。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

from .base import Prediction, RisingItem


class RadarModel:
    name = "radar"

    def __init__(self, ewma_halflife: int = 6, trend_window: int = 14,
                 topk: int = 5, min_recent_count: int = 3,
                 w_z: float = 0.4, w_tau: float = 0.4, w_mk: float = 0.2,
                 dirichlet_alpha: float = 2.0, n_bootstrap: int = 200,
                 seed: int = 42):
        self.ewma_halflife = ewma_halflife
        self.trend_window = trend_window
        self.topk = topk
        self.min_recent_count = min_recent_count
        self.w_z, self.w_tau, self.w_mk = w_z, w_tau, w_mk
        self.dirichlet_alpha = dirichlet_alpha
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self._questions: pd.DataFrame | None = None

    def fit(self, questions: pd.DataFrame, signals=None) -> None:
        self._questions = questions.copy()

    def predict(self, session: str) -> Prediction:
        q = self._questions
        assert q is not None, "fit() first"
        sessions = sorted(q["exam_date"].unique())
        skills = sorted(q["skill"].unique())

        # 1) 技能序列
        series: dict[str, dict[str, int]] = {}
        for r in q.itertuples():
            series.setdefault(r.skill, {})
            series[r.skill][r.exam_date] = series[r.skill].get(r.exam_date, 0) + 1

        # 2) 升温榜
        rising: list[RisingItem] = []
        for skill, counts in series.items():
            recent3 = sum(counts.get(s, 0) for s in sessions[-3:])
            if recent3 < self.min_recent_count:
                continue
            z = self._poisson_z(counts, sessions)
            tau = self._trend_t(counts, sessions)
            mk = self._mann_kendall(counts, sessions)
            z = 0.0 if np.isnan(z) else z
            tau = 0.0 if np.isnan(tau) else tau
            mk = 0.0 if np.isnan(mk) else mk
            r_i = self.w_z * z + self.w_tau * tau + self.w_mk * mk
            rising.append(RisingItem(
                key=skill, score=float(r_i), recent_count=int(recent3),
                trend_t=float(tau),
                evidence={"z": float(z), "mk": float(mk),
                          "counts": {s: counts.get(s, 0) for s in sessions[-6:]}}))
        rising.sort(key=lambda x: x.score, reverse=True)
        rising = rising[: self.topk]

        # 3) 技能提及分布（Dirichlet 平滑，先验均匀）
        totals = {sk: sum(series.get(sk, {}).values()) for sk in skills}
        n_total = sum(totals.values()) or 1
        alpha = self.dirichlet_alpha
        dist = {sk: (totals[sk] + alpha / len(skills)) / (n_total + alpha)
                for sk in skills}

        # 4) bootstrap CI（禁裸点估计）
        ci: dict[str, tuple[float, float]] = {}
        rng = np.random.default_rng(self.seed)
        all_obs = np.concatenate([[sk] * totals[sk] for sk in skills]) if totals else \
            np.array([])
        if len(all_obs) >= 5 and self.n_bootstrap > 0:
            draws = rng.choice(all_obs, size=(self.n_bootstrap, len(all_obs)),
                               replace=True)
            for i, sk in enumerate(skills):
                fracs = (draws == sk).mean(axis=1)
                lo, hi = np.percentile(fracs, [5, 95])
                ci[sk] = (round(float(lo), 4), round(float(hi), 4))

        meta = {"model": self.name, "train_n": int(len(q)),
                "n_skills": len(skills), "data_end": sessions[-1] if sessions else None}
        return Prediction(dist=dist, rising=rising, ci=ci, mode="descriptive", meta=meta)

    def _poisson_z(self, counts: dict[str, int], sessions: list[str]) -> float:
        decay = 0.5 ** (1 / self.ewma_halflife)
        mu: float | None = None
        for s in sessions:
            n = counts.get(s, 0)
            mu = n if mu is None else decay * mu + (1 - decay) * n
        if mu is None or mu <= 0:
            return 0.0
        last = counts.get(sessions[-1], 0) if sessions else 0
        return (last - mu) / np.sqrt(mu + 1)

    def _trend_t(self, counts: dict[str, int], sessions: list[str]) -> float:
        win = sessions[-self.trend_window:]
        if len(win) < 6:
            return 0.0
        y = np.array([counts.get(s, 0) for s in win], dtype=float)
        x = np.arange(len(y))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            slope = sps.theilslopes(y, x)[0]
        tau, p = sps.kendalltau(x, y)
        if p is None or p <= 0 or slope == 0:
            return 0.0
        return float(sps.norm.ppf(1 - p / 2) * np.sign(tau))

    def _mann_kendall(self, counts: dict[str, int], sessions: list[str]) -> float:
        win = sessions[-self.trend_window:]
        if len(win) < 6:
            return 0.0
        y = np.array([counts.get(s, 0) for s in win], dtype=float)
        n = len(y)
        s = sum(np.sign(y[j] - y[i]) for i in range(n) for j in range(i + 1, n))
        var = n * (n - 1) * (2 * n + 5) / 18
        if var == 0:
            return 0.0
        return float((s - 1) / np.sqrt(var) if s > 0 else
                     (s + 1) / np.sqrt(var) if s < 0 else 0.0)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_radar.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/models/__init__.py src/satpred/models/base.py src/satpred/models/radar.py src/satpred/cli.py tests/test_radar.py
git commit -m "feat: RadarModel 场次趋势雷达"
```

### Task 25: Reddit 信号适配器

**Files:**
- Create: `src/satpred/signals/__init__.py`
- Create: `src/satpred/signals/reddit.py`
- Test: `tests/test_reddit.py`

**Interfaces:**
- Consumes: `SourceAdapter/RawQuestion/SourceError`（Task 6）、`l1_classify_math/l1_classify_rw`（Task 11/12）
- Produces:
  - `RedditAdapter`：`name = "reddit"`、`__init__(self, subreddit="SAT", max_comments=2000, client_id=None, client_secret=None, user_agent="satpred/0.1")`、`fetch(self, since, raw_dir) -> list[RawQuestion]`；docstring 含 `compliance_risk` 行；OAuth 失败/无凭证 → 抛 SourceError；raw 快照只存结构化摘要（提取的提及行），不存评论原文
  - `_get_json(url: str, headers: dict, params: dict | None = None) -> dict`（httpx 薄封装，测试可 monkeypatch）
  - `commit_signals(conn, raw_items: list[RawQuestion], pulled_at: str, snapshot_id: str | None = None) -> int`：聚合 skill_mention 计数写 signals 表 + 更新 sessions 表（perceived_difficulty 由 meta 携带）；返回写入 signal 行数

- [ ] **Step 1: 写失败测试**

`tests/test_reddit.py`：

```python
"""reddit.py 测试：OAuth 失败降级与信号落库（无真实网络）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from satpred.collector.base import RawQuestion, SourceError
from satpred.db import init_db
from satpred.signals import reddit as rd


def test_fetch_raises_source_error_without_credentials(monkeypatch, tmp_path):
    a = rd.RedditAdapter(client_id=None, client_secret=None)
    with pytest.raises(SourceError):
        a.fetch("2026-01-01", tmp_path)


def test_fetch_mocked_ok(monkeypatch, tmp_path):
    def fake_get_json(url, headers, params=None):
        if "access_token" in url:
            return {"access_token": "tok123"}
        return {"data": {"children": [
            {"data": {"selftext": "that circle radius question was brutal",
                      "created_utc": 1760000000, "id": "c1"}},
            {"data": {"selftext": "the quadratic vertex one got me",
                      "created_utc": 1760000100, "id": "c2"}},
        ]}}

    monkeypatch.setattr(rd, "_get_json", fake_get_json)
    a = rd.RedditAdapter(client_id="id", client_secret="secret")
    items = a.fetch("2026-01-01", tmp_path)
    assert len(items) == 2
    assert all(r.source == "reddit" and r.meta["source_type"] == "recall"
               for r in items)
    assert all("brutal" not in r.raw_text or r.meta["recall_quality"] == "LOW"
               for r in items)


def test_commit_signals_writes_rows(tmp_path):
    db = tmp_path / "s.db"
    conn = init_db(db)
    items = [
        RawQuestion(source="reddit", source_url="u1",
                    fetched_at="2026-08-25T10:00:00",
                    raw_text="circle radius question", raw_html_path=None,
                    exam_date_hint="2026-03-14", section_hint="math",
                    meta={"source_type": "recall", "recall_quality": "LOW",
                          "perceived_difficulty": 0.8, "votes": 3}),
        RawQuestion(source="reddit", source_url="u2",
                    fetched_at="2026-08-25T10:00:00",
                    raw_text="circle radius again", raw_html_path=None,
                    exam_date_hint="2026-03-14", section_hint="math",
                    meta={"source_type": "recall", "recall_quality": "LOW"}),
    ]
    n = rd.commit_signals(conn, items, "2026-08-25T10:05:00", snapshot_id="snap1")
    assert n >= 1
    row = conn.execute(
        "SELECT key, value FROM signals WHERE snapshot_id='snap1' "
        "AND signal_type='perceived_difficulty'").fetchone()
    assert row and row["value"] == 0.8
    sess = conn.execute(
        "SELECT perceived_difficulty, perceived_difficulty_votes FROM sessions "
        "WHERE exam_date='2026-03-14'").fetchone()
    assert sess["perceived_difficulty_votes"] == 3
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_reddit.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/signals/__init__.py`：空文件。

`src/satpred/signals/reddit.py`：

```python
"""r/SAT 场后讨论流适配器（P3 源，DESIGN_DECISIONS D-4）。

compliance_risk: 仅 OAuth 官方 API；遵守速率限制；raw 快照只存结构化摘要
（技能提及行），不存档用户评论原文。匿名 JSON 接口 403 已实测。
"""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from ..collector.base import RawQuestion, SourceError
from ..pipeline.annotate import l1_classify_math, l1_classify_rw


def _get_json(url: str, headers: dict, params: dict | None = None) -> dict:
    import httpx
    resp = httpx.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


class RedditAdapter:
    name = "reddit"

    def __init__(self, subreddit: str = "SAT", max_comments: int = 2000,
                 client_id: str | None = None, client_secret: str | None = None,
                 user_agent: str = "satpred/0.1"):
        self.subreddit = subreddit
        self.max_comments = max_comments
        self.client_id = client_id or os.environ.get("REDDIT_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("REDDIT_CLIENT_SECRET")
        self.user_agent = user_agent

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not (self.client_id and self.client_secret):
            raise SourceError("Reddit OAuth 凭证缺失（REDDIT_CLIENT_ID/SECRET）")
        try:
            token = self._auth_token()
            posts = _get_json(
                f"https://oauth.reddit.com/r/{self.subreddit}/new",
                headers={"Authorization": f"bearer {token}",
                         "User-Agent": self.user_agent},
                params={"limit": 25}).get("data", {}).get("children", [])
        except Exception as e:  # noqa: BLE001 —— 单源失败隔离
            raise SourceError(f"Reddit 拉取失败: {e}") from e

        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        n = 0
        for p in posts:
            data = p.get("data", {})
            selftext = data.get("selftext", "") or ""
            if not selftext:
                continue
            exam_hint = _guess_session(data.get("created_utc"), since)
            skill = _first_skill(selftext)
            if skill is None:
                continue
            out.append(RawQuestion(
                source=self.name, source_url=f"reddit://{data.get('id', '')}",
                fetched_at=fetched_at, raw_text=selftext[:500], raw_html_path=None,
                exam_date_hint=exam_hint, section_hint="math",
                meta={"source_type": "recall", "recall_quality": "LOW",
                      "region": "GLOBAL", "difficulty_source": "inferred"}))
            n += 1
            if n >= self.max_comments:
                break
        return out

    def _auth_token(self) -> str:
        resp = _get_json(
            "https://www.reddit.com/api/v1/access_token",
            headers={"User-Agent": self.user_agent},
            params={"grant_type": "client_credentials"})
        token = resp.get("access_token")
        if not token:
            raise SourceError("Reddit OAuth token 缺失")
        return token


def _guess_session(created_utc: float | None, since: str) -> str | None:
    if not created_utc:
        return None
    dt = datetime.fromtimestamp(created_utc)
    return dt.strftime("%Y-%m-%d") if dt.strftime("%Y-%m-%d") >= since else None


def _first_skill(text: str) -> str | None:
    r = l1_classify_math(text)
    return r.get("skill")


def commit_signals(conn: sqlite3.Connection, raw_items: list[RawQuestion],
                   pulled_at: str, snapshot_id: str | None = None) -> int:
    """聚合提及计数 → signals 表 + sessions 表（存档快照纪律：防回溯修订）。"""
    snap = snapshot_id or f"{pulled_at[:10]}-{int(time.time())}"
    n = 0
    mentions: dict[tuple[str, str], int] = {}
    diff_votes: dict[str, list[float]] = {}
    for r in raw_items:
        if not r.exam_date_hint:
            continue
        skill = _first_skill(r.raw_text)
        if skill:
            key = (r.exam_date_hint, skill)
            mentions[key] = mentions.get(key, 0) + 1
        pd_ = r.meta.get("perceived_difficulty")
        if pd_ is not None:
            diff_votes.setdefault(r.exam_date_hint, []).append(float(pd_))
    for (exam, skill), cnt in mentions.items():
        conn.execute(
            "INSERT OR IGNORE INTO signals(exam_date, signal_type, key, value, "
            "pulled_at, snapshot_id) VALUES(?,?,?,?,?,?)",
            (exam, "skill_mention", skill, float(cnt), pulled_at, snap))
        n += 1
    for exam, vals in diff_votes.items():
        mean_diff = round(sum(vals) / len(vals), 3)
        conn.execute(
            "INSERT INTO sessions(exam_date, region, perceived_difficulty, "
            "perceived_difficulty_votes, updated_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(exam_date) DO UPDATE SET "
            "perceived_difficulty=excluded.perceived_difficulty, "
            "perceived_difficulty_votes=excluded.perceived_difficulty_votes, "
            "updated_at=excluded.updated_at",
            (exam, "GLOBAL", mean_diff, len(vals), pulled_at))
        conn.execute(
            "INSERT OR IGNORE INTO signals(exam_date, signal_type, key, value, "
            "pulled_at, snapshot_id) VALUES(?,?,?,?,?,?)",
            (exam, "perceived_difficulty", "__difficulty__", mean_diff,
             pulled_at, snap))
        n += 1
    conn.commit()
    return n
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_reddit.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/signals/__init__.py src/satpred/signals/reddit.py tests/test_reddit.py
git commit -m "feat: Reddit OAuth 信号适配器与快照落库"
```

### Task 26: radar 命令接线 + K2 数据检查

**Files:**
- Modify: `src/satpred/cli.py`（radar 函数体）
- Test: `tests/test_cli.py`（追加）

**Interfaces:**
- Consumes: `RadarModel`（Task 24）、`session_skill_counts/session_difficulty_series`（Task 23）、`decide_mode`（Task 22）、`run_backtest`（Task 21）、K2 阈值（config kill.min_sessions_per_2_months / min_mentions）
- Produces: `radar` 命令可用；空库 → 友好提示；有数据 → 打印 mode 声明 + 升温榜（含 CI 纪律）

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py` 追加：

```python
def test_radar_empty_db_descriptive(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "radar.db"
    monkeypatch.chdir(root)
    monkeypatch.setattr("satpred.cli._cfg", lambda: _fake_cfg(db))
    result = CliRunner().invoke(main, ["radar", "--no-llm"])
    assert result.exit_code == 0
    assert "descriptive" in result.output or "无" in result.output
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py::test_radar_empty_db_descriptive -v`
Expected: FAIL（radar 仍是 `not implemented`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py` 替换 radar 函数体：

```python
def radar(session: str | None, no_llm: bool) -> None:
    """MVP-B 场次趋势雷达（kill 裁决决定 predictive/descriptive）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .features.session_counts import (session_difficulty_series,
                                          session_skill_counts)
    from .models.radar import RadarModel

    df = session_skill_counts(conn, "math")
    if df.empty:
        click.echo("⚠️ 无回忆数据（先 sat collect --synth 或 reddit 源），"
                   "雷达未产出——审计面板不受影响")
        return
    sessions = sorted(df["exam_date"].unique())
    target = session or sessions[-1]
    diff = session_difficulty_series(conn)

    # K2 数据管道检查：近 2 个月 ≥1 场次、每场次 ≥min_mentions 条
    kcfg = cfg.data.get("kill", {})
    min_mentions = int(kcfg.get("min_mentions", 3))
    recent = [s for s in sessions
              if s >= (pd.Timestamp(target) - pd.DateOffset(months=2)).strftime("%Y-%m-%d")]
    ok_recent = sum(1 for s in recent
                    if int(df[df["exam_date"] == s]["n"].sum()) >= min_mentions)
    if ok_recent < int(kcfg.get("min_sessions_per_2_months", 1)):
        click.echo("⚠️ K2 触发：近 2 个月回忆信号不足，雷达停止产出")
        return

    model = _load_model("radar") or RadarModel()
    model.fit(df)
    pred = model.predict(target)
    click.echo(f"# SAT Math 场次雷达 · {target}")
    click.echo(f"mode: {pred.mode}（模型默认 descriptive，回测 kill 裁决决定）")
    click.echo("\n## 技能提及分布（Dirichlet 平滑，90% CI）")
    for k, p in sorted(pred.dist.items(), key=lambda kv: -kv[1]):
        lo, hi = pred.ci.get(k, (0.0, 0.0))
        click.echo(f"  {k}: {p*100:.1f}% [{lo*100:.1f}%–{hi*100:.1f}%]")
    click.echo("\n## 技能升温榜")
    if pred.rising:
        for i, r in enumerate(pred.rising, 1):
            click.echo(f"  {i}. {r.key}: r={r.score:.3f} "
                       f"(近3场 {r.recent_count}, t={r.trend_t:.2f})")
    else:
        click.echo("  _近期无技能达到准入门槛（数据稀疏）_")
    if not diff.empty:
        click.echo("\n## 感知难度时序（末 5 场）")
        for r in diff.tail(5).itertuples():
            click.echo(f"  {r.exam_date}: {r.perceived_difficulty:.2f} "
                       f"(votes={r.votes})")
```

并在 cli.py 顶部 import 区补充：

```python
import pandas as pd
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（5 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
git commit -m "feat: radar 命令接线与 K2 检查"
```

---

## Phase 6：报告

### Task 27: 报告渲染（审计面板 + 雷达区）

**Files:**
- Create: `src/satpred/report/render.py`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `spec_deviation/difficulty_stats/coverage_gaps/template_freq_table`（Task 16/17/19）、`Prediction`（Task 24）
- Produces:
  - `render_audit_panel(conn, cfg: dict) -> str`（markdown：spec 偏差表 + 难度分布 + 覆盖缺口 + 模板频率 + 假设声明）
  - `render_radar_section(pred: Prediction, mode: str, reasons: list[str]) -> str`（mode 措辞区分：predictive / descriptive / 未产出）
  - `quality_metrics(cfg, conn) -> dict`（n_questions、by_source_type、标注覆盖率、多源互证率、数据截止日）
  - `render_report(conn, cfg, month: str) -> Path`：组装完整季度报告写 reports/，含免责声明（config report.disclaimer）

- [ ] **Step 1: 写失败测试**

`tests/test_render.py`：

```python
"""render 测试：面板标题与免责声明。"""
from __future__ import annotations

from satpred.collector.synth import SynthAdapter
from satpred.db import init_db
from satpred.pipeline.annotate import annotate_batch
from satpred.pipeline.clean import clean_raw
from satpred.report.render import render_audit_panel, render_report
from satpred.taxonomy import seed_taxonomy


def _populated(tmp_path):
    db = tmp_path / "r.db"
    conn = init_db(db)
    seed_taxonomy(conn)
    for rq in SynthAdapter(n_per_section=12, seed=3).fetch("2025-01-01", tmp_path):
        row = clean_raw(rq)
        cols = ["qid", "section", "exam_date", "date_precision", "region",
                "source_type", "domain", "skill", "qtype", "template_id",
                "difficulty", "difficulty_source", "adaptive_context",
                "text_en", "options_json", "text_orig", "source",
                "source_url", "recall_quality", "annotated_by", "collected_at"]
        conn.execute(
            f"INSERT OR IGNORE INTO questions({','.join(cols)}) "
            f"VALUES({','.join('?' * len(cols))})", [row[c] for c in cols])
    conn.commit()
    annotate_batch(conn)
    return conn, db


def test_audit_panel_headers(tmp_path):
    conn, _ = _populated(tmp_path)
    md = render_audit_panel(conn, {"audit": {"low_freq_threshold": 0.03,
                                           "z_threshold": 2.0, "alpha": 0.05,
                                           "min_n_per_domain": 10}})
    for h in ("spec 偏差", "难度分布", "覆盖缺口", "假设"):
        assert h in md


def test_report_contains_disclaimer(tmp_path):
    conn, db = _populated(tmp_path)
    cfg_data = {
        "paths": {"raw_dir": str(tmp_path), "db_path": str(db),
                  "features_dir": str(tmp_path), "reports_dir": str(tmp_path)},
        "report": {"disclaimer": "仅供备考范围规划参考，不构成任何形式的考试内容承诺或押题。"},
        "audit": {"low_freq_threshold": 0.03, "z_threshold": 2.0,
                  "alpha": 0.05, "min_n_per_domain": 10},
        "templates": {"min_cluster_size": 5, "embedding_model": "fake",
                      "new_template_cos_threshold": 0.75,
                      "min_samples_for_cluster": 200},
    }
    cfg = type("Cfg", (), {"data": cfg_data, "reports_dir": tmp_path})()
    path = render_report(conn, cfg, "2026-08")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "押题" in text and "不构成任何形式的考试内容承诺" in text
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_render.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/report/render.py`：

```python
"""报告渲染：审计面板 + 雷达区 + 质量声明 + 免责声明（jinja2 无依赖 markdown 版）。

纪律：所有点估计附 CI/排名区间；假设随结果声明；LLM 叙述失败回退纯模板。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from ..audit.coverage import coverage_gaps
from ..audit.difficulty import difficulty_stats
from ..audit.spec_deviation import spec_deviation
from ..audit.templates import template_freq_table
from ..models.base import Prediction


def render_audit_panel(conn: sqlite3.Connection, cfg: dict) -> str:
    lines = ["# 审计面板（MVP-A 确定性分析）", ""]
    for sec in ("math", "rw"):
        dev = spec_deviation(conn, sec, cfg)
        diff = difficulty_stats(conn, sec)
        cov = coverage_gaps(conn, sec, cfg)
        lines += [f"## {sec.upper()} · spec 偏差（域频率 vs 官方，z 检验，α={dev['alpha']}）",
                  "", "| 域 | 观测 | spec | z | 标记 |", "|-----|-----:|-----:|----:|:----:|"]
        for r in dev["domain_rows"]:
            zs = "—" if r["z"] is None else f"{r['z']}"
            lines.append(f"| {r['domain']} | {r['freq']:.1%} | {r['spec']:.1%} "
                         f"| {zs} | {'⚠️' if r['flag'] else ''} |")
        lines += ["", f"**假设声明**：{dev['assumption']}（n={dev['n']}）", "",
                  f"## {sec.upper()} · 难度分布（official/inferred 分列）", "",
                  f"- {diff['by_difficulty']}",
                  f"- 官方标签 {diff['official_n']} 题 / 推断标签 {diff['inferred_n']} 题", "",
                  f"## {sec.upper()} · 备考覆盖缺口", "",
                  f"- 词表有而题库无（{len(cov['uncovered_skills'])}）: "
                  f"{', '.join(cov['uncovered_skills'][:8]) or '无'}",
                  f"- practice 缺位（{len(cov['practice_missing'])}）: "
                  f"{', '.join(cov['practice_missing'][:8]) or '无'}", ""]
    fdf = template_freq_table(conn)
    lines += ["## 数学模板频率（top 10）", ""]
    if fdf.empty:
        lines.append("_模板聚类未执行或数据不足_")
    else:
        lines += ["| 模板 | 域 | n | freq |", "|------|---|--:|-----:|"]
        for r in fdf.head(10).itertuples():
            lines.append(f"| {r.template_id} | {r.domain} | {r.n} | {r.freq:.1%} |")
    return "\n".join(lines) + "\n"


def render_radar_section(pred: Prediction, mode: str, reasons: list[str]) -> str:
    wording = {
        "predictive": "雷达为预测性输出（kill K1 通过）",
        "descriptive": "雷达为描述性趋势展示，无预测声明",
        "off": "雷达未产出",
    }.get(mode, mode)
    lines = ["# 雷达区（MVP-B）", "", f"**mode: {mode}** —— {wording}"]
    if reasons:
        lines.append(f"裁决理由：{'；'.join(reasons)}")
    if mode == "off":
        return "\n".join(lines) + "\n"
    lines += ["", "## 技能提及分布（90% CI）", ""]
    for k, p in sorted(pred.dist.items(), key=lambda kv: -kv[1])[:10]:
        lo, hi = pred.ci.get(k, (0.0, 0.0))
        lines.append(f"- {k}: {p*100:.1f}% [{lo*100:.1f}%–{hi*100:.1f}%]")
    lines += ["", "## 技能升温榜", ""]
    if pred.rising:
        for i, r in enumerate(pred.rising, 1):
            lines.append(f"{i}. {r.key}: r={r.score:.3f}（近3场 {r.recent_count}）")
    else:
        lines.append("_近期无技能达到准入门槛_")
    return "\n".join(lines) + "\n"


def quality_metrics(cfg, conn: sqlite3.Connection) -> dict:
    n = conn.execute("SELECT COUNT(*) n FROM questions").fetchone()["n"]
    by_source = {r["source_type"]: r["n"] for r in conn.execute(
        "SELECT source_type, COUNT(*) n FROM questions GROUP BY source_type")}
    n_ann = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE annotated_by IS NOT NULL").fetchone()["n"]
    multi = conn.execute(
        "SELECT COUNT(*) n FROM questions WHERE source LIKE '%,%' "
        "OR source LIKE '[%' ").fetchone()["n"]
    end = conn.execute(
        "SELECT MAX(exam_date) d FROM questions WHERE exam_date != ''").fetchone()["d"]
    return {"n_questions": n, "by_source_type": by_source,
            "annotated_ratio": round(n_ann / n, 4) if n else 0.0,
            "multi_source_ratio": round(multi / n, 4) if n else 0.0,
            "data_end": end or "unknown"}


def render_report(conn: sqlite3.Connection, cfg, month: str) -> Path:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    q = quality_metrics(cfg, conn)
    parts = [
        f"# SAT-pred 季度报告 · {month}",
        f"\n> 生成：{datetime.now().isoformat(timespec='minutes')} ｜ "
        f"数据截至 {q['data_end']} ｜ 样本 {q['n_questions']} 题",
        "\n", render_audit_panel(conn, cfg.data),
        "\n# 数据质量声明\n\n- " +
        "\n- ".join(f"{k}: {v}" for k, v in q.items()), "\n",
        "# 合规与免责声明\n\n" +
        cfg.data.get("report", {}).get("disclaimer", "") + "\n",
        "\n*本报告由代码生成；LLM 叙述（如有）仅基于上列结构化数字，"
        "经防幻觉校验。域占比引用 College Board 官方规格。*\n",
    ]
    path = cfg.reports_dir / f"report-{month[:7]}.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_render.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/report/render.py tests/test_render.py
git commit -m "feat: 报告渲染（审计面板+雷达区+免责）"
```

### Task 28: LLM 叙述防幻觉校验

**Files:**
- Modify: `src/satpred/report/llm.py`（追加 narrate/verify_numbers）
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `llm_chat`（Task 14）
- Produces:
  - `verify_numbers(text: str, data: dict) -> list[str]`：正则抽取 text 中全部数字（含小数/百分比），凡不在 data 递归字符串化结果中的数字 → 加入返回列表；浮点 ±0.02 容差
  - `narrate_with_guard(cfg_llm: dict, data: dict, max_retries: int = 3) -> str | None`：llm_chat 生成 → verify_numbers 校验 → 失败重生成 ≤3 次 → 仍失败返回 None（调用方回退纯模板）

- [ ] **Step 1: 写失败测试**

`tests/test_llm.py`：

```python
"""llm.py 防幻觉测试（A7 资产，数字必须来自输入 JSON）。"""
from __future__ import annotations

from satpred.report.llm import narrate_with_guard, verify_numbers


def test_verify_numbers_catches_fabricated():
    data = {"dist": {"alg:linear-eq-1var": 0.62, "geo:circles": 0.38}, "n": 100}
    bad = "ALG 占 62.0%，GEO 占 38%，另有 45% 属于其他类别，样本 100 题。"
    hits = verify_numbers(bad, data)
    assert any("45" in h or "0.45" in h for h in hits)


def test_verify_numbers_passes_valid():
    data = {"p": 0.62, "n": 100}
    ok_text = "概率为 62%，样本 100 题。"
    assert verify_numbers(ok_text, data) == []


def test_narrate_falls_back_without_provider():
    cfg = {"provider": ""}
    assert narrate_with_guard(cfg, {"n": 10}) is None


def test_narrate_retries_then_falls_back(monkeypatch):
    calls = {"n": 0}

    def fake_chat(cfg_llm, messages):
        calls["n"] += 1
        return "幻觉数字 99%"

    monkeypatch.setattr("satpred.report.llm.llm_chat", fake_chat)
    out = narrate_with_guard({"provider": "deepseek"}, {"n": 10}, max_retries=3)
    assert out is None and calls["n"] == 3
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_llm.py -v`
Expected: FAIL（`ImportError`）

- [ ] **Step 3: 写最小实现**

`src/satpred/report/llm.py` 末尾追加：

```python
def _flatten_numbers(data) -> set[str]:
    """递归提取输入数据中的全部数字（字符串化）。"""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        else:
            out.add(str(x))

    walk(data)
    return out


def verify_numbers(text: str, data: dict) -> list[str]:
    """报告文本中每个数字必须在输入 data 中出现（浮点 ±0.02 容差）。

    返回违规数字列表；空列表 = 通过。
    """
    allowed = _flatten_numbers(data)
    allowed_floats = []
    for s in allowed:
        try:
            allowed_floats.append(float(s))
        except (TypeError, ValueError):
            pass
    hits: list[str] = []
    for m in re.finditer(r"\d+(?:\.\d+)?", text):
        num_str = m.group(0)
        try:
            val = float(num_str)
        except ValueError:
            continue
        if num_str in allowed:
            continue
        # 百分比/小数三种尺度：val、val×100、val÷100 任一匹配即通过
        ok = any(abs(val - a) <= 0.02 or abs(val - a * 100) <= 2.0
                 or abs(val - a / 100) <= 0.02 for a in allowed_floats)
        if not ok:
            hits.append(num_str)
    return hits


def narrate_with_guard(cfg_llm: dict, data: dict, max_retries: int = 3) -> str | None:
    """LLM 叙述 + 数字校验；失败重生成 ≤max_retries 次 → None（回退纯模板）。"""
    if not cfg_llm.get("provider"):
        return None
    payload = json.dumps(data, ensure_ascii=False, default=str)
    prompt = ("以下是结构化数据 JSON。请写一段 3-5 句的中文叙述解读，"
              "只使用 JSON 中出现的数字，禁止编造数字。\nJSON:\n" + payload)
    for _ in range(max_retries):
        txt = llm_chat(cfg_llm, [{"role": "user", "content": prompt}])
        if not txt:
            return None
        if not verify_numbers(txt, data):
            return txt
    return None
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_llm.py -v`
Expected: PASS（4 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/report/llm.py tests/test_llm.py
git commit -m "feat: LLM 叙述防幻觉数字校验"
```

### Task 29: report 命令接线

**Files:**
- Modify: `src/satpred/cli.py`（report 函数体；sessions_ls 函数体）
- Test: `tests/test_cli.py`（追加 report 冒烟）

**Interfaces:**
- Consumes: `render_report/quality_metrics`（Task 27）
- Produces: `report` 命令可用（写 reports/ 文件并打印路径）；`sessions ls` 可用

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py` 追加：

```python
def test_report_writes_file(tmp_path, monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "data" / "rep.db"
    monkeypatch.chdir(root)
    cfg = _fake_cfg(db)
    monkeypatch.setattr("satpred.cli._cfg", lambda: cfg)
    CliRunner().invoke(main, ["collect", "--synth"])
    result = CliRunner().invoke(main, ["report", "--period", "quarterly",
                                       "--month", "2026-08"])
    assert result.exit_code == 0
    out = cfg.reports_dir / "report-2026-08.md"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "审计面板" in text and "免责声明" in text
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_cli.py::test_report_writes_file -v`
Expected: FAIL（report 仍是 `not implemented`）

- [ ] **Step 3: 写最小实现**

`src/satpred/cli.py` 替换两个函数体：

```python
def report(period: str, month: str | None) -> None:
    """生成报告：审计面板 + 雷达区 + 质量声明 + 免责声明。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    if month is None:
        month = pd.Timestamp.now().strftime("%Y-%m")
    from .report.render import render_report
    path = render_report(conn, cfg, month)
    click.echo(f"✅ 报告已生成: {path}")


def sessions_ls(region: str | None) -> None:
    """场次清单（日期、地区、回忆量、感知难度）。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    sql = ("SELECT exam_date, region, n_recalls, perceived_difficulty, "
           "perceived_difficulty_votes FROM sessions")
    args: tuple = ()
    if region:
        sql += " WHERE region=?"
        args = (region,)
    rows = conn.execute(sql + " ORDER BY exam_date", args).fetchall()
    if not rows:
        click.echo("（无场次记录）")
        return
    for r in rows:
        click.echo(f"{r['exam_date']}  {r['region']}  recalls={r['n_recalls']}  "
                   f"难度={r['perceived_difficulty']} (votes={r['perceived_difficulty_votes']})")
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS（6 passed）

- [ ] **Step 5: 提交**

```bash
git add src/satpred/cli.py tests/test_cli.py
git commit -m "feat: report 命令与 sessions ls 接线"
```

---

## Phase 7：测试收尾与交付

### Task 30: 测试清单核对 + quality 命令增强

**Files:**
- Modify: `src/satpred/cli.py`（quality 函数体改用 quality_metrics）
- Test: 无新增（核对任务）

**Interfaces:**
- Consumes: `quality_metrics`（Task 27）
- Produces: quality 命令输出完整质量指标

- [ ] **Step 1: 替换 quality 函数体**

`src/satpred/cli.py`：

```python
def quality() -> None:
    """数据质量报告。"""
    cfg = _cfg()
    conn = init_db(cfg.db_path)
    from .report.render import quality_metrics
    q = quality_metrics(cfg, conn)
    for k, v in q.items():
        click.echo(f"  {k}: {v}")
```

- [ ] **Step 2: 核对测试总数 ≥20**

Run: `python -m pytest --collect-only -q | tail -3`
Expected: 测试总数 ≥ 50（设计清单：test_config 3 + test_spec 3 + test_taxonomy 3 + test_db 3 + test_collector 2 + test_clean 3 + test_importers 3 + test_annotate_rw 3 + test_annotate_math 3 + test_l2 3 + test_annotate_batch 2 + test_freq 2 + test_spec_deviation 2 + test_difficulty_coverage 2 + test_embed 2 + test_templates 2 + test_baselines 3 + test_backtest 3 + test_kill 3 + test_session_counts 3 + test_radar 3 + test_reddit 3 + test_render 2 + test_llm 4 + test_cli 6 = 69）。若 <20 → 停止并排查缺失测试文件

- [ ] **Step 3: 全量测试**

Run: `python -m pytest -v`
Expected: 全绿（允许 hdbscan 相关测试按 Task 19 的 monkeypatch 设计在无 hdbscan 环境通过）

- [ ] **Step 4: 提交**

```bash
git add src/satpred/cli.py
git commit -m "feat: quality 命令完整指标"
```

### Task 31: 端到端演示 + 文档同步 + 收尾

**Files:**
- Create: `README.md`（快速开始 + 产品定位 + 合规声明）
- Create: `CHANGELOG.md`
- Create: `docs/EVALUATION_COMPLIANCE.md`（架构对评估结论的逐条落实清单）
- Test: 无新增

**Interfaces:**
- Consumes: 全部已实现命令
- Produces: 交付文档三件

- [ ] **Step 1: 端到端演示（真实命令序列，输出留档）**

```bash
rm -rf data reports
export PATH="$HOME/.venv/bin:$PATH" 2>/dev/null || true
sat collect --synth
sat annotate
sat audit --section math
sat audit --section rw --format json | head -20
sat templates build
sat radar --no-llm
sat backtest --route radar --from 2026-01-01 --to 2026-06-30
sat report --period quarterly --month 2026-08
sat quality
sat sessions ls
```

Expected: 每条命令退出码 0；radar/backtest 输出含 `descriptive` 或 kill 裁决行；report 生成 `reports/report-2026-08.md`。

- [ ] **Step 2: 写 README.md（骨架）**

```markdown
# SAT-pred

SAT 考试分析系统 v0.1.0：技能/模板分析 + 备考覆盖审计 + 趋势雷达。

## 定位（重要）

本工具不押题、不承诺原题命中、不做题库逆向工程。域占比引用 College Board
官方规格（设计常数，无预测价值）。输出仅供备考范围规划参考。

## 快速开始

```bash
pip install -e ".[dev]"
sat collect --synth    # 合成数据演示全链路
sat annotate
sat audit --section math
sat radar --no-llm
sat report
```

## 架构与设计

见 docs/：ARCHITECTURE.md（架构与 DDL）、DESIGN_DECISIONS.md（取舍）、
TAXONOMY.md（标注体系）、EVALUATION.md（迁移评估）、PLAN.md（实施计划）。

## 合规边界

不存答案键；Question Bank 仅人工导出导入；Reddit 仅 OAuth 官方 API。
```

- [ ] **Step 3: 写 CHANGELOG.md 与 docs/EVALUATION_COMPLIANCE.md**

CHANGELOG.md：

```markdown
# Changelog

## 0.1.0 (2026-08-25)

- MVP-A：spec 偏差审计、难度分布、覆盖缺口、数学模板聚类与词典
- MVP-B：场次粒度趋势雷达（Poisson z + Theil-Sen + MK），kill-criteria 自动降级
- 工程骨架：SourceAdapter 协议、三级标注、walk-forward 回测、B1-B5 基线、
  LLM 防幻觉数字校验、失败降级矩阵
```

docs/EVALUATION_COMPLIANCE.md（逐条落实清单）：

```markdown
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
```

- [ ] **Step 4: 最终门禁**

Run: `python -m pytest -v` 和 `sat --help`
Expected: 全绿 + 九命令可见

- [ ] **Step 5: 提交**

```bash
git add README.md CHANGELOG.md docs/EVALUATION_COMPLIANCE.md
```

先确认 docs/ 下已有四份设计文档并 `git add docs/`，然后：

```bash
git commit -m "docs: 交付文档与端到端收尾"
```

## 收尾清单（全部完成后核对）

- [ ] `python -m pytest -v` 全绿（≥50 tests）
- [ ] 端到端演示命令序列全过（留档输出）
- [ ] 交付文档五件齐：ARCHITECTURE / PLAN / DESIGN_DECISIONS / TAXONOMY / EVALUATION_COMPLIANCE
- [ ] config.yaml 无 API key；`git grep -i "sk-\|api[_-]key"` 无泄露
- [ ] 无 hdbscan/sentence-transformers 环境下降级路径干跑过一次（`sat templates build` 输出降级提示）
- [ ] 每个任务均有 commit（`git log --oneline | head -40` 可核对）
