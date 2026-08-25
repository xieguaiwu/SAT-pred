#!/usr/bin/env python3
"""官方卷 figure 依赖题区域裁剪（本地）→ crops/{test}-{qnum}.png + jobs.json。

服务器 vision 转录后回传；jobs.json 供 figure_worker.py 使用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

from satpred.collector import pdf_parse as pp  # noqa: E402


def region_rect(q: pp.Question, col_x: float) -> tuple[float, float, float, float]:
    lines = [ln for ln in q.lines if ln.page == q.anchor.page]
    if not lines:
        x0 = q.anchor.x - 10
        x1 = q.anchor.x + 300
        y0 = q.anchor.y - 30
        y1 = q.anchor.y + 200
        return x0, y0, x1, y1
    x0 = min(ln.x0 for ln in lines) - 12
    x1 = max(ln.x1 for ln in lines) + 12
    y0 = min(q.anchor.y, min(ln.y0 for ln in lines)) - 12
    y1 = max(ln.y1 for ln in lines) + 8
    if q.anchor.column == "L":
        x1 = min(x1, col_x)
    elif q.anchor.column == "R":
        x0 = max(x0, col_x)
    return x0, y0, x1, y1


def main() -> None:
    raw = Path("data/raw/practice_tests")
    out = Path("data/figures/crops")
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for pdf in sorted(raw.glob("sat-practice-test-*-digital.pdf")):
        test = pdf.stem.replace("sat-practice-test-", "t")
        res = pp.parse_test_pdf(pdf)
        for q in res.questions:
            if q.skipped != "figure":
                continue
            doc = pp.fitz.open(pdf)
            page = doc[q.anchor.page]
            x0, y0, x1, y1 = region_rect(q, pp.COL_X)
            # 高 DPI 渲染裁剪区（2x 上采样保证 vision 可读）
            clip = pp.fitz.Rect(x0, y0, x1, y1)
            mat = pp.fitz.Matrix(3, 3)
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            name = f"{test}-{q.anchor.page}-{q.anchor.n}.png"
            pix.save(out / name)
            jobs.append({
                "test": test, "page": q.anchor.page, "qnum": q.anchor.n,
                "section": q.section, "module": q.module,
                "file": name, "w": pix.width, "h": pix.height,
            })
            doc.close()
    with open("data/figures/jobs.json", "w") as f:
        json.dump(jobs, f, indent=1)
    print(f"crops: {len(jobs)} -> data/figures/crops/ | jobs -> data/figures/jobs.json")


if __name__ == "__main__":
    main()
