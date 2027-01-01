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


def test_integer_energy_audit():
    import pandas as pd

    from scripts.v4_recheck import energy_sensitivity

    base = dict(panel="iid03", patch=0, zone="NE", seed=1, team=8, ticks=160)
    frame = pd.DataFrame(
        [
            dict(base, city=i, method=method, energy=value)
            for i in range(20)
            for method, value in (("info_d", 661.005), ("ears_safe", 661.0))
        ]
    )
    assert energy_sensitivity(frame)["raw_p_integer_quanta"] == 2 / 2**20
    frame.loc[0, "energy"] += 0.001
    with pytest.raises(ValueError, match="granularity"):
        energy_sensitivity(frame)
