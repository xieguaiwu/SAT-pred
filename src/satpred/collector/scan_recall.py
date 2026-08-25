"""扫描版真题转录导入器（scan-recall 源）。

消费 exam_worker.py（服务器 deepseek-vision 转录）产出的 raw_{book}.json，
经 transcript_parse 解析 → RawQuestion(source_type="recall")。

数据目录：data/raw/scan_recall/raw_{book}.json
书目→场次映射内置 BOOK_DATES；未收录书目的日期为 None（诚实标注）。
合规红线：不导入答案键页（COUNT=0 或含 ANSWER KEY 的页跳过）。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from ..pipeline.transcript_parse import dedup_questions, parse_raw_book
from .base import RawQuestion, SourceError

# 书名 → (exam_date, date_precision)
BOOK_DATES = {
    "s2023-03": ("2023-03", "month"),
    "s2023-05": ("2023-05", "month"),
    "s2023-06set1": ("2023-06", "month"),
    "s2023-06set2": ("2023-06", "month"),
    "s2023-06set3": ("2023-06", "month"),
    "s2023-12": ("2023-12", "month"),
    "s2024-08nac": ("2024-08", "month"),
    "s2025-05": ("2025-05", "month"),
    "s2025-06a": ("2025-06", "month"),
    "s2025-06b": ("2025-06", "month"),
    # najun-set3 年份不明（"6月第3套北美"），诚实置空待考证
}

_ANSWER_PAGE_HINT = re.compile(r"ANSWER\s*KEY|answer\s*explanation", re.I)
_WATERMARK_RE = re.compile(r"SAT\\AP\\ALEVEL\\IGCSE\\DSE\\IB[^\n]*加微信[^\n]*|加微信[:：]?[^\n]*", re.I)
_MODULE_RE = re.compile(r"Module\s+(One|Two|1|2)", re.I)
_SECTION_RE = re.compile(r"(Reading\s*&?\s*and\s*Writing|Reading and Writing)", re.I)


def _clean_header(header: str) -> str | None:
    """从转录页眉提取有用信息：去水印，保留模块/板块。"""
    if not header:
        return None
    h = _WATERMARK_RE.sub("", header).strip()
    mod = _MODULE_RE.search(h)
    sec = _SECTION_RE.search(h)
    parts = []
    if mod:
        m = mod.group(1).lower()
        parts.append("Module " + ("1" if m == "one" else "2" if m == "two" else m))
    if sec:
        parts.append(sec.group(1))
    return " | ".join(parts) if parts else (h or None)


class ScanRecallAdapter:
    name = "scan-recall"

    def __init__(self, raw_dir: str = "data/raw/scan_recall",
                 import_dir: str = "data/imports/scan_recall"):
        self.raw_dir = Path(raw_dir)
        self.import_dir = Path(import_dir)

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        if not self.raw_dir.is_dir():
            return []
        out: list[RawQuestion] = []
        fetched_at = datetime.now().isoformat(timespec="seconds")
        for f in sorted(self.raw_dir.glob("raw_*.json")):
            book = f.stem.replace("raw_", "", 1)
            try:
                raw = json.load(open(f, encoding="utf-8"))
            except Exception as e:  # noqa: BLE001 —— 单文件失败不阻断
                continue
            qs = dedup_questions(parse_raw_book(raw))
            date, precision = BOOK_DATES.get(book, (None, None))
            for q in qs:
                if not q.options and not q.stem:
                    continue
                if len(q.options) != 4:
                    # 选项残缺的题宁缺毋滥
                    continue
                text = q.stem
                if q.passage:
                    text = q.passage + "\n\n" + q.stem
                module = _clean_header(q.module or "")
                if _ANSWER_PAGE_HINT.search(q.footer or ""):
                    continue
                meta = {
                    "source_type": "recall",
                    "recall_quality": "ocr-transcribed",
                    "date_precision": precision or "unknown",
                    "qtype": None,
                    "adaptive_context": module,
                }
                if q.table:
                    meta["table_md"] = q.table
                out.append(RawQuestion(
                    source=self.name,
                    source_url=f"file://{f}#p{q.page}",
                    fetched_at=fetched_at,
                    raw_text=text,
                    raw_html_path=None,
                    exam_date_hint=date,
                    section_hint="rw",
                    meta=meta))
        if not out:
            raise SourceError("scan-recall: 无可导入题目（先在服务器跑 exam_worker.py）")
        return out
