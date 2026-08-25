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
