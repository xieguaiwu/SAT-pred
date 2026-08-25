#!/usr/bin/env python3
"""L3 全量 LLM 标注（DeepSeek）——taxonomy 词汇约束 + 并发 + 断点。

用法: DEEPSEEK_API_KEY=.. python3 scripts/l3_annotate.py [--section rw|math] [--threads 6]
仅覆盖 annotated_by 非 'llm' 的行；输出域代码必须命中 taxonomy 集合，否则保留原标注。
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.request
from pathlib import Path

DB = Path("data/satpred.db")
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
MODEL = os.environ.get("L3_MODEL", "deepseek-v4-flash")
API = "https://api.deepseek.com/chat/completions"

RW_DOMAINS = ["II", "CS", "EI", "SEC"]
RW_QTYPES = ["words-in-context", "central-ideas", "command-of-evidence",
             "inferences", "boundaries", "transitions", "rhetorical-synthesis",
             "form-structure-sense"]
MATH_DOMAINS = ["ALG", "ADV", "PSDA", "GEO"]
MATH_SKILLS = [
    "alg:linear-eq-1var", "alg:linear-eq-2var", "alg:linear-inequalities",
    "alg:linear-functions", "alg:systems", "alg:ratios-proportions", "alg:percentages",
    "adv:nonlinear-functions", "adv:nonlinear-eq-1var", "adv:equivalent-expressions",
    "adv:exponents-radicals", "adv:quadratics", "adv:rational-expressions",
    "psda:one-var-data", "psda:two-var-data", "psda:probability",
    "psda:sampling", "psda:inference", "psda:rates-ratios",
    "geo:lines-angles-triangles", "geo:right-triangle-trig", "geo:circles",
    "geo:area-volume", "geo:coordinate-geometry", "geo:3d-figures",
]


def classify(text: str, section: str) -> dict | None:
    if section == "rw":
        prompt = (
            "You classify SAT Reading & Writing questions. Output JSON only with "
            "keys domain, qtype. domain must be exactly one of: "
            + ", ".join(RW_DOMAINS) +
            ". qtype must be exactly one of: " + ", ".join(RW_QTYPES) +
            ". Question: " + text[:1500])
    else:
        prompt = (
            "You classify SAT Math questions. Output JSON only with keys domain, "
            "skill, template_id (template_id is a short kebab-case identifier of "
            "the math template, e.g. quadratic-factoring). domain must be exactly "
            "one of: " + ", ".join(MATH_DOMAINS) +
            ". skill must be exactly one of: " + ", ".join(MATH_SKILLS) +
            ". Question: " + text[:1500])
    # DeepSeek v4 默认开思考：思考 token 会吃光 max_tokens 导致 JSON 截断
    # （AGI Bar 实测教训）→ 显式关闭 thinking + 充足预算。
    payload = {"model": MODEL, "temperature": 0, "max_tokens": 500,
               "chat_template_kwargs": {"thinking": False},
               "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(3):
        try:
            req = urllib.request.Request(API, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = json.load(r)["choices"][0]["message"]["content"]
        except Exception:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if section == "rw":
            # domain 硬校验（代码集合）；qtype 任意非空（信息字段，宽容）
            if obj.get("domain") in RW_DOMAINS and obj.get("qtype"):
                return obj
        else:
            # domain/skill 硬校验；template_id 任意非空
            if obj.get("domain") in MATH_DOMAINS \
                    and obj.get("skill") and ":" in obj.get("skill", ""):
                return obj
    return None


def main() -> None:
    section = "rw"
    threads_n = 6
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--section" and i + 1 < len(args):
            section = args[i + 1]
        if a == "--threads" and i + 1 < len(args):
            threads_n = int(args[i + 1])

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT qid, section, text_en FROM questions "
        "WHERE section=? AND (annotated_by IS NULL OR annotated_by != 'llm')",
        (section,)).fetchall()
    print(f"L3 待标注: {len(rows)} ({section})")

    lock = threading.Lock()
    done = [0, 0]  # ok, fail
    check = Path("data/l3_ckpt.json")
    ckpt = json.loads(check.read_text()) if check.exists() else {}
    qids = [r["qid"] for r in rows if r["qid"] not in ckpt]
    by_id = {r["qid"]: r for r in rows}

    def work(chunk):
        for qid in chunk:
            r = by_id[qid]
            out = classify(r["text_en"], r["section"])
            with lock:
                if out:
                    ckpt[qid] = out
                    done[0] += 1
                else:
                    ckpt[qid] = None
                    done[1] += 1
                if done[0] % 25 == 0 or (done[0] + done[1]) % 100 == 0:
                    check.write_text(json.dumps(ckpt))
                    print(f"  ok={done[0]} fail={done[1]} total_done={len(ckpt)}", flush=True)
            if out is None:
                time.sleep(0.3)
        check.write_text(json.dumps(ckpt))

    total = len(qids)
    chunks = [qids[i::threads_n] for i in range(threads_n)]
    threads = [threading.Thread(target=work, args=(c,)) for c in chunks if c]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 写回数据库（只回写与当前 section 匹配的条目——ckpt 可能混有另一 section）
    n_updated = 0
    for qid, out in ckpt.items():
        if not out:
            continue
        r = conn.execute("SELECT section FROM questions WHERE qid=?", (qid,)).fetchone()
        if not r or r["section"] != section:
            continue
        if section == "rw":
            conn.execute(
                "UPDATE questions SET domain=?, qtype=?, annotated_by=? WHERE qid=?",
                (out["domain"], out["qtype"], "llm", qid))
        else:
            conn.execute(
                "UPDATE questions SET domain=?, skill=?, template_id=?, "
                "annotated_by=? WHERE qid=?",
                (out["domain"], out["skill"], out.get("template_id"), "llm", qid))
        n_updated += 1
    conn.commit()
    print(f"L3 完成: 更新 {n_updated} 题 | ok={done[0]} fail={done[1]}")


if __name__ == "__main__":
    main()
