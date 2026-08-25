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
