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
