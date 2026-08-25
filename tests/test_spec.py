"""spec.py 测试：官方比例常数完整性。"""
from __future__ import annotations

import pytest

from satpred.spec import (MATH_DOMAINS, MATH_SPEC, RW_DOMAINS, RW_SPEC,
                          domains_for, spec_for)


def test_spec_sums_to_one():
    assert abs(sum(RW_SPEC.values()) - 1.0) < 1e-9
    assert abs(sum(MATH_SPEC.values()) - 1.0) < 1e-9


def test_domains_and_keys_align():
    assert set(RW_SPEC) == set(RW_DOMAINS)
    assert set(MATH_SPEC) == set(MATH_DOMAINS)


def test_domains_for_and_immutability():
    assert domains_for("rw") == RW_DOMAINS
    assert domains_for("math") == MATH_DOMAINS
    d = spec_for("math")
    d["ALG"] = 0.99  # 修改副本不得影响常数
    assert MATH_SPEC["ALG"] == 0.35
    with pytest.raises(ValueError):
        domains_for("verbal")
