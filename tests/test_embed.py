"""embed.py 测试：符号化别名与缓存复用。"""
from __future__ import annotations

import numpy as np

from satpred.features import embed as em


def test_math_symbolize_alias():
    t = em.math_symbolize("If 3x + 5 = 20, what is x?")
    assert "3" not in t and "NUM" in t


def test_embed_cache_reuse(tmp_path, monkeypatch):
    cache = tmp_path / "emb.parquet"
    model_name = "fake-model"

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[float(ord(t[0]) % 7) / 7.0] * 4 for t in texts])

    monkeypatch.setattr(em, "_load_model", lambda name: FakeModel())
    texts = ["alpha beta", "gamma delta"]
    v1 = em.embed_texts(texts, model_name, cache_path=cache)
    assert v1.shape == (2, 4)
    calls = {"n": 0}

    def counting(name):
        calls["n"] += 1
        return FakeModel()

    monkeypatch.setattr(em, "_load_model", counting)
    v2 = em.embed_texts(texts, model_name, cache_path=cache)
    assert calls["n"] == 0  # 全部缓存命中，不再加载模型
    assert np.allclose(v1, v2)
