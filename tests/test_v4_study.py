"""Integrity, ablation, statistical, and training checks with tiny synthetic fixtures."""

import sqlite3
from contextlib import closing
from itertools import product

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from src.v4.common import CITIES, EV, MAP, put, sha
from src.v4.maps import admissible, compressed, geographic_audit, load_map
from src.v4.qualify import separate
from src.v4.report import contrasts, factorial, holm, interval, sign_flip
from src.v4.study import open_db, store, validated
from src.v4.trials import FACTORS, LEARNED, block, matrix
from src.v4.world import World


def test_geography_and_qc():
    past = geographic_audit()
    assert {"chicago", "sanfrancisco", "lisbon", "madrid", "zurich", "vienna"} <= set(past)
    assert len({c["id"] for c in CITIES if c["split"] == "test"}) == 20
    with pytest.raises(ValueError, match="exposure"):
        geographic_audit(["Sao Paulo"])
    assert separate((0, 0), (1, 0)) and not separate((0, 0), (0.5, 0.5))
    q = dict(density=0.3, component=0.96, targets=32, obstacles=456)
    assert admissible(q)
    for change in (dict(obstacles=0), dict(targets=1), dict(component=0.89), dict(density=0.75)):
        assert not admissible(q | change)


def test_invalid_map_and_lossless_offline_roundtrip(tmp_path):
    p = tmp_path / "map.json.gz"
    obj = {"n": 9, "blocked": [0], "missions": [[10, 1.0]]}
    compressed(p, obj)
    first = sha(p)
    compressed(p, obj)
    assert first == sha(p)
    f, w = load_map(p)
    assert not f[0, 0] and w[1, 1] == 1
    for bad in (dict(missions=[[0, 1.0]]), dict(blocked=list(range(18, 27))), dict(missions=[])):
        compressed(p, obj | bad)
        with pytest.raises(ValueError):
            load_map(p)


def test_balanced_methods_and_seeds():
    trials = list(matrix(True))
    assert len({j.key() for j in trials}) == len(trials) == 178
    assert {j.city for j in trials} == {"amsterdam"}
    assert len({j.episode_seed() for j in trials}) == 1
    for network in [*EV["networks"], "mission_stop"]:
        part = [j for j in trials if j.panel == network]
        assert len(part) == 20 and {j.method for j in part} == set(EV["methods"])
        for method in LEARNED:
            assert {j.training for j in part if j.method == method} == set(EV["training_seeds"])
    test = list(matrix())
    assert len(test) == 106800
    assert len({j.case() for j in test}) == 600
    assert len({j.episode_seed() for j in test}) == 600
    assert {j.city for j in test} == {c["id"] for c in CITIES if c["split"] == "test"}
    assert len({j.grid for j in test}) == 1 and test[0].grid == MAP["primary_grid"]


def test_journal_rejects_partial_duplicates_tampering_and_cross_plan(tmp_path):
    path = tmp_path / "journal.sqlite"
    j, k = list(block("x", 0, "NE", 4))[:2]
    expected = {j.key(), k.key()}
    with closing(open_db(path, "a")) as db:
        store(db, "a", j, dict(ticks=8))
        with pytest.raises(ValueError, match="Incomplete"):
            list(validated(db, "a", expected, True))
        with pytest.raises(sqlite3.IntegrityError):
            store(db, "a", j, dict(ticks=8))
    with pytest.raises(ValueError, match="different"):
        open_db(path, "b")
    with closing(open_db(path, "a")) as db:
        store(db, "a", k, dict(ticks=8))
        assert len(list(validated(db, "a", expected, True))) == 2
        db.execute("UPDATE episodes SET checksum='bad'")
        with pytest.raises(ValueError, match="corrupted"):
            list(validated(db, "a", expected))


def test_exact_signs_ties_and_holm():
    assert sign_flip(np.ones(8)) == 0.0078125
    assert sign_flip(np.ones(20)) == 2**-19
    assert sign_flip([0] * 20) == 1.0
    values = np.array([0.5, -0.3, 1.0, 0.1, 0.3, 0])
    brute = np.array([abs(sign @ values) for sign in product([-1, 1], repeat=len(values))])
    assert sign_flip(values) == np.mean(brute >= abs(values.sum()) - 1e-12)
    np.testing.assert_allclose(holm([0.03, 0.01, 0.04, 0.5, 0.005]), [0.09, 0.04, 0.09, 0.5, 0.025])
    assert interval(np.ones((20, 5))) == [1.0, 1.0]
    with pytest.raises(ValueError):
        sign_flip([np.nan])


def test_balanced_factorial_and_loss_interaction():
    rows = []
    for city in range(20):
        for name in FACTORS:
            info, event, res, graph = map(int, name[-4:])
            rows.append(
                dict(
                    city=city,
                    method=name,
                    panel="ablation",
                    discovery=0.1 + 0.25 * info + 0.02 * event + 0.1 * res + 0.05 * graph,
                )
            )
        for mode, delta in zip(["iid03", "iid30", "perfect"], [0.10, 0.15, 0.07], strict=True):
            for m in ("info_d", "ears_safe"):
                rows.append(
                    dict(
                        city=city,
                        method=m,
                        panel=mode,
                        discovery=0.30 + delta * (m == "info_d"),
                        energy_per_robot_time=0.1,
                    )
                )
    frame = pd.DataFrame(rows)
    f = factorial(frame)
    assert f.shape == (20, 15)
    np.testing.assert_allclose(f["event*graph"], 0, atol=1e-12)
    effects, tests = contrasts(frame)
    expected = [0.1, 0.25, 0.02, 0.1, 0, 0.08]
    np.testing.assert_allclose(effects.mean(), expected, atol=1e-12)
    assert tests.reject_at_05.tolist() == [True, True, True, True, False, True]
    with pytest.raises(ValueError, match="factorial"):
        factorial(frame.iloc[1:])


@pytest.mark.parametrize("kind", LEARNED)
def test_actor_updates_and_greedy_reload(kind, tmp_path):
    torch = pytest.importorskip("torch")
    from src.v4.learn import Greedy, Learner, load_actor

    def example():
        free = np.ones((10, 10), bool)
        return World(free, free.astype(float), team=2, horizon=10, side_m=200)

    learner = Learner(kind, 2, 37)
    before = [p.detach().clone() for p in learner.actor.parameters()]
    loss = learner.segment(example, 40, 40)
    assert np.isfinite(loss) and learner.updates > 0
    assert any(not torch.equal(p, q) for p, q in zip(before, learner.actor.parameters(), strict=True))
    file = tmp_path / "test.pt"
    torch.save(learner.actor.state_dict(), file)
    obs = example().observe()
    assert Greedy(learner.actor).act(obs) == load_actor(file).act(obs)


def test_qmix_monotonicity():
    torch = pytest.importorskip("torch")
    from src.v4.learn import WIDTH, Mixer

    mixer = Mixer(4)
    q = torch.randn(3, 4, requires_grad=True)
    state = torch.randn(3, 4, WIDTH)
    mixer(q, state).sum().backward()
    assert (q.grad >= 0).all()


def test_pilot_spec_cannot_substitute_for_final_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from src.v4 import learn

    d = learn.model_dir(tmp_path, "ippo", 1, False)
    d.mkdir(parents=True)
    put(d / "training.json", {"spec": {"quick": True}, "history": [{"ticks": 128}]})
    monkeypatch.setattr(learn, "identity", lambda *a: ({"quick": False}, None, None))
    with pytest.raises(ValueError, match="incompatible"):
        learn.check_model(tmp_path, "ippo", 1)
