"""Small regression, local-observation and energy accounting checks for Info-E."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("scipy")
from src.info_e.bundle import provision
from src.info_e.controller import EnergyTeam, Settings
from src.info_e.maps import roster
from src.info_e.report import verify
from src.info_e.run import dock, episode
from src.info_e.study import PRIMARY, jobs
from src.v4.trials import Trial, execute
from src.v4.world import Packet, World


def fixture():
    free = np.ones((20, 20), bool)
    free[3:12, 7] = False
    priority = np.zeros_like(free, float)
    priority[19, 1] = 1.0
    return World(free, priority, team=2, side_m=400, horizon=160, seed=12)


def test_local_sleep_limited_and_charged():
    w = fixture()
    team = EnergyTeam()
    for t in range(4):
        obs = w.observe()
        b = obs[1].belief
        b.seen[:] = True
        b.peers[0] = Packet(0, t, obs[1].pos, obs[1].pos, t + 2, (), 24)
        actions, intents = team.act(obs)
        assert all(o.valid[a] for o, a in zip(obs, actions, strict=True))
        if t < 3:
            assert actions[1] == 0 and intents[1] == (-1, -1)
        else:
            assert actions[1] != 0
        w.step(obs, actions, intents)
        if t < 3:
            assert w.energy[1].sum() == pytest.approx(0.12 * (t + 1))
    assert team.stats["wakes"] == 1


@pytest.mark.parametrize("mode", ["stale", "disabled", "return", "uncovered"])
def test_sleep_overrides(mode):
    w = fixture()
    team = EnergyTeam(replace(Settings(), standby=mode != "disabled"))
    obs = w.observe()
    o = obs[1]
    if mode != "uncovered":
        o.belief.seen[:] = True
    o.belief.peers[0] = Packet(0, -10 if mode == "stale" else 0, o.pos, o.pos, 5, (), 24)
    if mode == "return":
        obs[1] = replace(o, battery=19.0)
    team.act(obs)
    assert team.actors[1].sleep_ticks == 0


def test_base_only_dock_keeps_energy_and_charges_future_ticks():
    w = fixture()
    w.pos[0] = w.bases[0]
    w.pos[1] = np.flatnonzero((w.home > 1) & w.geom.free)[0]
    before = w.battery.copy()
    assert dock(w, [True, True]) == 1
    assert w.parked.tolist() == [True, False]
    assert np.array_equal(before, w.battery)
    w.step(w.observe(), [0, 0])
    assert w.energy[0].sum() == pytest.approx(0.005)
    with pytest.raises(ValueError):
        dock(w, [True])


def test_private_targets_cannot_change_actions_without_observations():
    a, b = fixture(), fixture()
    b.targets[:] = 0
    b.targets[-2] = 1.0
    teams = EnergyTeam(), EnergyTeam()
    for _ in range(4):
        oa, ob = a.observe(), b.observe()
        x, y = teams[0].act(oa), teams[1].act(ob)
        assert x == y
        a.step(oa, *x)
        b.step(ob, *y)


def test_offline_maps_and_exact_baseline(tmp_path):
    provision(tmp_path)
    assert len(list((tmp_path / "maps").glob("*/*-80.json.gz"))) == 60
    case, method, cfg, net = next(jobs(roster()[0]["id"]))
    trial = Trial(*case, "energy", method, network=net)
    original = execute(tmp_path, trial)
    repeated = episode(tmp_path, case, method, cfg, net)
    assert repeated["trace_hash"] == original["trace_hash"]
    assert repeated["energy"] == original["energy"]
    assert repeated["early_docks"] == 0
    first = episode(tmp_path, case, "info_e", PRIMARY["info_e"])
    second = episode(tmp_path, case, "info_e", PRIMARY["info_e"])
    assert first["trace_hash"] == second["trace_hash"]
    assert first["start"] == repeated["start"]
    assert first["ticks"] == 160 and first["interventions"] == 0


def test_matrix_and_missing_data_rejected(tmp_path):
    import pandas as pd

    keys = [(*case, n, m) for c in roster() for case, m, _, n in jobs(c["id"])]
    assert len(keys) == len(set(keys)) == 1800
    df = pd.DataFrame(keys, columns=["city", "patch", "zone", "seed", "network", "method"])
    with pytest.raises(ValueError, match="Missing"):
        verify(df.iloc[:-1], tmp_path)
    with pytest.raises(ValueError, match="duplicated"):
        verify(pd.concat([df, df.iloc[:1]]), tmp_path)
