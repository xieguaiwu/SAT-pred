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
