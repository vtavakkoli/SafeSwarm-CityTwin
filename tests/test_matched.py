"""Integrity checks for the matched Info-E experiment."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from scripts.matched import ENDPOINTS, GROUPS, METHODS, PANELS, TRAIN, force_return
from scripts.matched_report import KEY, adjust, city_table, expected_jobs, read_shard


def test_crossed_matrix():
    all_keys = set()
    for group in GROUPS:
        keys = expected_jobs(group)
        assert len(keys) == 615 and not (all_keys & keys)
        all_keys.update(keys)
    assert len(all_keys) == 24600
    assert len({k[:4] for k in all_keys}) == 600
    for m in ["ippo", "mappo", "qmix"]:
        assert {k[5] for k in all_keys if k[4] == m} == set(TRAIN)
    assert sum(k[-1] == "both" for k in all_keys) == 600


def test_bad_partition_rejected():
    expected = expected_jobs("graz-NE")
    lines = [json.dumps(dict(zip(KEY, key, strict=True))) for key in expected]
    assert len(read_shard(lines, expected)) == 615
    for bad in [lines[:-1], lines + [lines[0]], lines[1:] + [lines[-1]]]:
        with pytest.raises(ValueError):
            read_shard(bad, expected)


def test_pooled_zero_yield():
    from scripts.matched_report import METRICS

    rows = [dict.fromkeys(METRICS, 0) | dict(city="graz", method="ant", weight=w, energy=2) for w in [0, 1]]
    assert city_table(pd.DataFrame(rows)).cost_per_weight.item() == 4
    with pytest.raises(ValueError):
        city_table(pd.DataFrame(rows[:1]))


def test_joint_holm_and_direction():
    rows = [
        dict(panel=p, competitor=m, metric=k, p=0.001, delta=1)
        for p, m, k in product(PANELS, METHODS, ENDPOINTS)
    ]
    assert (adjust(rows).winner == "inconclusive").all()
    for r in rows:
        r["p"] = 1e-6
    adjusted = adjust(rows)
    assert (adjusted.winner == "info_e").sum() == 48
    with pytest.raises(ValueError):
        adjust(rows[:-1])


def test_common_trigger_is_sticky_and_uses_legal_edges():
    o = SimpleNamespace(
        home=np.array([2, 1, 0]),
        pos=0,
        move_bound=0.57,
        horizon=160,
        t=1,
        battery=100,
        geom=SimpleNamespace(moves=np.array([[0, 1, 2]])),
        valid=np.array([True, True, False]),
    )
    requested = [False]
    for battery, expected in [(100, 0), (21, 1), (24, 1)]:
        o.battery = battery
        actions, intents = [0], [(2, 5)]
        force_return([o], actions, intents, requested)
        assert actions == [expected]
        assert intents == ([(-1, -1)] if expected else [(2, 5)])


def test_energy_quantization_preserves_exact_ties():
    from scripts.matched_report import energy_units
    from src.v4.report import sign_flip

    raw = np.array([1 / 30000 + 1e-13, -1 / 30000, 0.07])
    ticks = energy_units(raw)
    assert ticks.tolist() == [1, -1, 2100]
    assert sign_flip(ticks) == 0.75
    with pytest.raises(ValueError):
        energy_units(np.array([0.5 / 30000]))
