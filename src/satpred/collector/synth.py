"""合成数据源（A10 资产移植）：按 taxonomy 采样生成题面，离线端到端验证用。

不标 domain/skill —— 让标注流水线分类，合成源专门用于测试全链路。
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

from .base import RawQuestion

_MATH_STEMS: dict[str, list[str]] = {
    "ALG": [
        "If 3x + 5 = 20, what is the value of x?",
        "The line y = 2x - 4 crosses the x-axis at (k, 0). What is k?",
        "Solve the system: 2x + y = 10 and x - y = 2. What is x?",
        "Which of the following is equivalent to 4x - 2 > 10?",
    ],
    "ADV": [
        "What is the vertex of f(x) = 2(x - 3)^2 + 5?",
        "For f(x) = x^2 - 5x + 6, what are the zeros?",
        "The function f(x) = 100 * 1.05^x models growth. What is the growth rate?",
        "Solve sqrt(2x + 3) = 5 for x.",
    ],
    "PSDA": [
        "A shirt costs 40 dollars. After a 25 percent discount, what is the price?",
        "If the ratio of boys to girls is 3 to 5 and there are 24 boys, how many girls?",
        "What is the mean of the data set 4, 7, 9, 12, 18?",
        "A fair coin is flipped twice. What is the probability of two heads?",
    ],
    "GEO": [
        "What is the area of a circle with radius 6?",
        "In a right triangle, the legs are 3 and 4. What is the hypotenuse?",
        "What is the volume of a cube with side length 5?",
        "Two parallel lines are cut by a transversal. One angle is 70 degrees. What is its alternate interior angle?",
    ],
}

_RW_STEMS: dict[str, list[str]] = {
    "II": [
        "The passage suggests that the author's main claim is most directly supported by which evidence?",
        "According to the data in the graph, which conclusion can most reasonably be drawn?",
        "Which statement is best supported by the text?",
        "It can most reasonably be inferred from the text that the researchers believed which of the following?",
    ],
    "CS": [
        "As used in the text, the word 'novel' most nearly means which of the following?",
        "What is the main purpose of the underlined sentence?",
        "Text 1 and Text 2 both discuss X, but Text 2 responds to Text 1 by arguing that...",
    ],
    "EI": [
        "Which transition best completes the sentence? The team trained hard; ____ they won the final.",
        "The student wants to synthesize the notes about a historical figure. Which choice most effectively uses the information?",
    ],
    "SEC": [
        "The committee of experts ____ scheduled to meet next week. Which choice completes the text?",
        "Which choice completes the text so that it conforms to the conventions of Standard English?",
    ],
}

_DOMAIN_BY_SECTION = {"math": ["ALG", "ADV", "PSDA", "GEO"],
                      "rw": ["II", "CS", "EI", "SEC"]}


def _qcode(i: int) -> str:
    """题号 → 两位以上字母码（AA, AB, ...）：数学归一化只统一单字母变量，
    多位字母码可幸存，保证每条合成题 qid 唯一（数字编号会被 NUM 遮蔽）。"""
    n = i + 27  # 从 "AA" 起，避免单字母被归一化成 x
    out = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        out = chr(ord("A") + r) + out
    return out


class SynthAdapter:
    name = "synth"

    def __init__(self, n_per_section: int = 30, seed: int = 42,
                 start: str = "2025-03-01", recall_ratio: float = 0.4):
        self.n_per_section = n_per_section
        self.seed = seed
        self.start = start
        self.recall_ratio = recall_ratio

    def fetch(self, since: str, raw_dir: Path) -> list[RawQuestion]:
        rng = random.Random(self.seed)
        out: list[RawQuestion] = []
        start_dt = datetime.fromisoformat(self.start)
        i = 0
        for section, domains in _DOMAIN_BY_SECTION.items():
            stems = _MATH_STEMS if section == "math" else _RW_STEMS
            for _ in range(self.n_per_section):
                domain = rng.choice(domains)
                exam_dt = start_dt + timedelta(days=28 * (i % 14))
                source_type = ("recall" if rng.random() < self.recall_ratio
                               else "practice")
                out.append(RawQuestion(
                    source="synth",
                    source_url=f"synth://{section}/{i}",
                    fetched_at=datetime.now().isoformat(timespec="seconds"),
                    raw_text=f"{rng.choice(stems[domain])} [{_qcode(i)}]",
                    raw_html_path=None,
                    exam_date_hint=exam_dt.strftime("%Y-%m-%d"),
                    section_hint=section,
                    meta={"source_type": source_type,
                          "region": rng.choice(["US", "INTL"]),
                          "recall_quality": ("MED" if source_type == "recall"
                                             else None),
                          "date_precision": "day"},
                ))
                i += 1
        return out
