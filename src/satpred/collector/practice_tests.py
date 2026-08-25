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
