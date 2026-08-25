#!/usr/bin/env python3
"""figure_out.json → questions 表（practice 源，figure_dependent 标记）。

复用 clean_raw/qid 去重逻辑；图题文本来自 vision 转录。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "src")

from satpred.collector.base import RawQuestion  # noqa: E402
from satpred.db import init_db  # noqa: E402
from satpred.pipeline.clean import clean_raw  # noqa: E402
from satpred.taxonomy import seed_taxonomy  # noqa: E402

# figure_out 文件名 {test}-{page}-{qnum}.png → (test, section, module)
def parse_name(name: str) -> tuple[str, int, int]:
    # t10-digital-50-22.png → test=t10-digital, page=50, qnum=22
    parts = name[:-4].rsplit("-", 2)
    return parts[0], int(parts[1]), int(parts[2])


def main() -> None:
    cfg_root = Path(".")
    from satpred.config import load_config
    cfg = load_config(cfg_root)
    cfg.ensure_dirs()
    conn = init_db(cfg.db_path)
    seed_taxonomy(conn)

    out = json.load(open("data/figures/figure_out.json"))
    jobs = json.load(open("data/figures/jobs.json"))
    job_by_file = {j["file"]: j for j in jobs}

    total_new = 0
    for fname, v in out.items():
        if not v.get("question") or v.get("error"):
            continue
        opts = v.get("options") or []
        if len(opts) not in (0, 4):
            continue
        j = job_by_file.get(fname)
        if not j:
            continue
        text = v["question"]
        if v.get("figure") and v["figure"] != "none":
            text = text + "\n\n[FIGURE: " + v["figure"] + "]"
        rq = RawQuestion(
            source="practice-figure",
            source_url=f"file://data/figures/crops/{fname}",
            fetched_at=datetime.now().isoformat(timespec="seconds"),
            raw_text=text,
            raw_html_path=None,
            exam_date_hint=None,
            section_hint="rw" if j["section"] == "rw" else "math",
            meta={
                "source_type": "practice",
                "figure_dependent": True,
                "adaptive_context": f"module{j['module']}",
                "options": opts,
            },
        )
        row = clean_raw(rq)
        old = conn.execute("SELECT qid FROM questions WHERE qid=?", (row["qid"],)).fetchone()
        if old:
            continue
        cols = ["qid", "section", "exam_date", "date_precision", "region",
                "source_type", "domain", "skill", "qtype", "template_id",
                "difficulty", "difficulty_source", "adaptive_context",
                "text_en", "options_json", "text_orig", "source",
                "source_url", "recall_quality", "annotated_by", "collected_at"]
        conn.execute(
            f"INSERT INTO questions({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
            [row[c] for c in cols])
        conn.execute("UPDATE questions SET source=? WHERE qid=?",
                     (json.dumps([row["source"]]), row["qid"]))
        total_new += 1
    conn.commit()
    print(f"figure 题入库: {total_new}")


if __name__ == "__main__":
    main()
