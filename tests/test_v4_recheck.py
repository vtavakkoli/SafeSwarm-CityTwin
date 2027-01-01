import numpy as np
import pytest

pytest.importorskip("scipy")
from scripts.v4_recheck import exact_p
from src.v4.report import sign_flip


def test_two_half_sign_counts():
    rng = np.random.default_rng(42)
    for x in (np.zeros(20), np.ones(20), np.arange(-8, 12), rng.normal(size=20)):
        assert exact_p(x) == sign_flip(x)
    assert exact_p(np.ones(20)) == 2 / 2**20
    with pytest.raises(ValueError):
        exact_p(np.zeros(19))
