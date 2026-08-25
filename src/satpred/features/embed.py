"""embedding 计算 + parquet 缓存（缺失时抛错由调用方降级，不静默）。

缓存键 = sha1(文本)；模型升级（model_name 变）→ 缓存文件变 → 全量重算。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..pipeline.clean import normalize_text


def math_symbolize(text: str) -> str:
    """数学符号化（= normalize_text(..., 'math')），模板聚类前调用。"""
    return normalize_text(text, "math")


class EmbeddingUnavailableError(Exception):
    """sentence-transformers 不可用（未安装/加载失败）。"""


def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise EmbeddingUnavailableError(
            "sentence-transformers not installed (pip install 'satpred[embed]')") from e
    return SentenceTransformer(model_name)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def embed_texts(texts: list[str], model_name: str,
                cache_path: Path | None = None) -> np.ndarray:
    import pandas as pd

    by_hash: dict[str, str] = {_hash(t): t for t in texts}
    cached: dict[str, np.ndarray] = {}
    if cache_path and cache_path.exists():
        df = pd.read_parquet(cache_path)
        for r in df.itertuples():
            if r.text_hash in by_hash:
                dims = [c for c in df.columns if c.startswith("dim_")]
                cached[r.text_hash] = np.array([getattr(r, c) for c in dims], dtype=float)
    missing = [t for h, t in by_hash.items() if h not in cached]
    if missing:
        model = _load_model(model_name)
        vecs = np.asarray(model.encode(missing, normalize_embeddings=True), dtype=float)
        if cache_path:
            dim_cols = [f"dim_{i}" for i in range(vecs.shape[1])]
            new_df = pd.DataFrame(
                {**{"text_hash": [_hash(t) for t in missing]},
                 **{c: vecs[:, i] for i, c in enumerate(dim_cols)}})
            if cache_path.exists():
                old = pd.read_parquet(cache_path)
                new_df = pd.concat([old, new_df], ignore_index=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            new_df.to_parquet(cache_path, index=False)
        for h, v in zip([_hash(t) for t in missing], vecs):
            cached[h] = v
    return np.stack([cached[_hash(t)] for t in texts])
