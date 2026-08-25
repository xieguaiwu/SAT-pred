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
