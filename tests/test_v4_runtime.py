"""Small offline regression fixtures only. No fixture is eligible for publication."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from src.v4.adapters import View
from src.v4.policies import Options, Team, gains, intentions
from src.v4.world import Network, Packet, World


def example(**kw):
    free = np.ones((15, 15), bool)
    free[3:12, 7] = False
    priority = np.zeros_like(free, float)
    priority[13, 2] = 0.75
    return World(free, priority, **({"team": 3, "side_m": 300, "horizon": 32} | kw))


def play(w, controller):
    while not w.done:
        obs = w.observe()
        w.step(obs, *controller.act(obs))
    return w.metrics()


def test_visibility_is_reciprocal_and_walls_occlude():
    g = example().geom
    prior = {int(c): set(g.footprint(c)) for c in np.flatnonzero(g.free)}
    assert 5 * 15 + 8 not in prior[5 * 15 + 6]
    assert 3 * 15 + 7 not in prior[2 * 15 + 6]
    assert 2 * 15 + 7 not in prior[3 * 15 + 6]
    assert (g.visible != g.visible.T).nnz == 0
    assert all(v == set(g.footprint(k)) for k, v in prior.items())
    assert all(0 <= c < 225 and g.free[c] for s in prior.values() for c in s)


def test_return_takes_detour_and_deducts_pending_move():
    w = example(team=1)
    w.pos[0] = 7 * 15 + 6
    base = 7 * 15 + 8
    w.bases = (base,)
    w.home = w.geom.distance(base)
    assert w.home[w.pos[0]] > 2
    w.battery[0] = w.reserve + w.home[w.pos[0]] * w.bound - 0.1
    assert w.observe()[0].valid.tolist() == [True, False, False, False, False]
    w.battery[0] += 1.0
    o = w.observe()[0]
    assert o.valid.any() and not o.valid[0]
    assert (o.home[o.geom.moves[o.pos, o.valid]] < o.home[o.pos]).all()


def test_conflict_veto_invalid_action_and_energy_ledger():
    w = example(team=2, noise=True)
    w.pos[:] = [30, 32]
    w.step(w.observe(), [4, 3])
    assert w.stats["conflict_vetoes"] == 1 and len(set(w.pos)) == 2
    w.step(w.observe(), [999, 0])
    assert w.stats["interventions"] == 1
    m = play(w, Team("info_d"))
    assert m["ticks"] == w.horizon
    np.testing.assert_allclose(w.battery + w.energy.sum(1), 100)
    assert m["energy"] == pytest.approx(
        sum(m[k] for k in ["movement", "idle", "sensing", "radio", "parked_energy"])
    )
    assert m["incidents"] == 0


def test_battery_failure_is_an_incident_even_if_no_contact():
    w = example(team=1, horizon=2)
    w.energy[0, 0] = 99.99
    w.battery[0] = 0.01
    w.step(w.observe(), [0])
    assert w.metrics()["failures"] == w.metrics()["incidents"] == 1
    w.step(w.observe(), [0])
    assert w.energy.sum() == pytest.approx(100.0)
    assert w.metrics()["ticks"] == 2


def test_no_early_stop_in_equal_duration_trial():
    fixed, stop = example(), example(mission_stop=True)
    for w in [fixed, stop]:
        w.discovered[:] = True
        w._milestones()
        w.step(w.observe(), [0] * w.team)
    assert not fixed.done and stop.done
    assert fixed.metrics()["time95"] == 0


def test_messages_obey_delay_capacity_partition_expiry_and_staleness():
    w = example(team=2)
    a, b = w.beliefs
    a.sense(0, [0, 1], [0.5, 1.0])
    msg = a.packet(0, 1, 6, 48)
    assert msg.size == 48 and msg.records[0][0] == 0
    net = Network("delay5", 988, 2)
    net.p = 0.0
    net.send(0, [msg])
    net.deliver(4, w.beliefs)
    assert not b.seen[0]
    net.deliver(5, w.beliefs)
    assert b.seen[0] and b.priority[1] == 1 and b.visits[0] == 1
    assert not b.receive(msg)
    w.time = 6
    o = w.observe()[1]
    o.belief.tick = 6
    assert intentions(o, True)[1]
    w.time = 7
    o = w.observe()[1]
    assert not intentions(o, True).any()
    assert not intentions(o, False).any()
    bad = Packet(0, -1, 0, 1, 6, ((0, 100.0, 100),), 36)
    assert not b.receive(bad) and b.priority[0] == 0.5
    net = Network("partition", 2, 2)
    net.p = 0.0
    net.send(39, [msg])
    net.deliver(40, w.beliefs)
    net.send(50, [msg])
    assert net.stats["lost"] == 2 and net.stats["received"] == 0
    with pytest.raises(ValueError):
        Network("limited", 2, 2).send(0, [Packet(0, 0, 0, 0, 1, (), 121)])


def test_no_live_map_or_true_peer_position_when_packets_drop():
    w = example(team=2)
    w.net.p = 1.0
    w.beliefs[0].sense(0, [0], [1.0])
    w.step(w.observe(), [0, 0])
    o = w.observe()[1]
    assert not o.belief.seen[0] and not o.belief.peers
    v = View(o)
    v.refresh(o)
    assert set(v.get_positions()) == {1}
    assert not any(hasattr(v, k) for k in ["mission_zones", "priority_map", "world"])
    w.shared = True
    assert not w.observe()[1].belief.seen[0]
    assert w.observe()[1].belief.peers[0].pos == w.pos[0]


def test_exogenous_loss_draws_do_not_depend_on_active_set():
    a, b = Network("limited", 900, 3), Network("limited", 900, 3)
    p = Packet(1, 0, 1, 1, 3, (), 24)
    q = Packet(2, 0, 2, 2, 3, (), 24)
    for t in range(25):
        a.send(t, [p, q])
        b.send(t, [q])

    def trace(net):
        return sorted((t, j) for t, items in net.queue.items() for j, m in items if m.sender == 2)

    assert trace(a) == trace(b)


@pytest.mark.parametrize("name", ["info_d", "ears_safe", "v9", "ant", "frontier", "periodic", "no_info"])
def test_hidden_target_relocation_cannot_change_actions(name):
    w, v = example(), example()
    v.targets[13 * 15 + 2] = 0
    v.targets[14 * 15 + 1] = 1.0
    p, q = Team(name), Team(name)
    for _ in range(8):
        a, b = w.observe(), v.observe()
        left, right = p.act(a), q.act(b)
        assert left == right
        w.step(a, *left)
        v.step(b, *right)


def test_cache_behavior_and_factorial_equivalence():
    traces = [
        play(example(horizon=72), Team(name))["trace_hash"] for name in ("info_d", "fac_1111", "no_cache")
    ]
    assert len(set(traces)) == 1


def test_priority_is_observable_and_local_gain_matches_full_field():
    w = example()
    obs = w.observe()[0]
    obs.belief.priority[0] = 1
    obs.belief.seen[0] = True
    avail = obs.geom.free & ~obs.belief.seen
    cells = np.flatnonzero(obs.geom.free)
    for opt in (Options(), Options(information=False), Options(priority=0.0)):
        central = gains(obs, None, avail, opt)
        np.testing.assert_allclose(central[cells], gains(obs, cells, avail, opt), rtol=1e-6)
    assert gains(obs, [0], avail, Options())[0] > gains(obs, [0], avail, Options(priority=0.0))[0]
