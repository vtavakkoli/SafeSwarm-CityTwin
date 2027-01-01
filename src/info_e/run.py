"""Paired, equal-horizon evaluation using the unmodified V4 simulator."""

from time import perf_counter

import numpy as np

from src.v4.common import digest
from src.v4.policies import Team
from src.v4.trials import Trial, scenario

from .controller import EnergyTeam, Settings


def dock(world, requests):
    """Optional terminal standby at a real base after movement and sensing.
    Uses V4 parking from the following tick. No movement or cost is refunded.
    """
    if len(requests) != world.team:
        raise ValueError("One request per robot")
    eligible = world.active & (world.home[world.pos] == 0) & np.asarray(requests, bool)
    world.parked |= eligible
    return int(eligible.sum())


def episode(root, case, method, settings=None, network="iid03"):
    job = Trial(*case, "energy", method, network=network)
    world, h = scenario(root, job)
    start = digest([h, world.pos.tolist(), world.bases, job.episode_seed(), network, job.horizon, job.team])
    policy = Team("info_d") if settings is None else EnergyTeam(settings)
    # The D + dock control uses the same soft return trigger as E and D's
    # original shortest-home tie breaking. Plain D takes the untouched V4 path.
    comparable = method == "d_dock"
    requests = np.zeros(world.team, dtype=bool)
    early = retreads = moves = 0
    seconds = 0.0
    while not world.done:
        obs = world.observe()
        t = perf_counter()
        actions, intents = policy.act(obs)
        if comparable:
            for i, o in enumerate(obs):
                if (
                    o.battery - o.home[o.pos] * o.move_bound <= Settings().margin
                    or o.horizon - o.t <= o.home[o.pos] + 3
                ):
                    requests[i] = True
                if requests[i]:
                    valid = np.flatnonzero(o.valid)
                    actions[i] = int(valid[o.home[o.geom.moves[o.pos, valid]].argmin()])
                    intents[i] = (-1, -1)
        seconds += perf_counter() - t
        prior = world.covered.copy()
        world.step(obs, actions, intents)
        if comparable:
            early += dock(world, requests)
        if settings is not None and settings.dock:
            early += dock(world, policy.dock_requests())
        moving = world.last_action > 0
        retreads += int(prior[world.pos[moving]].sum())
        moves += int(moving.sum())
    m = world.metrics()
    return dict(
        city=job.city,
        patch=job.patch,
        zone=job.zone,
        seed=job.seed,
        method=method,
        network=network,
        early_docks=early,
        start=start,
        map_hash=h,
        retreads=retreads,
        moves=moves,
        seconds=seconds,
        **{
            k: m.get(k, 0)
            for k in (
                "discovery",
                "coverage",
                "sensed_fraction",
                "weight",
                "energy",
                "incidents",
                "reserve_exceptions",
                "interventions",
                "conflict_vetoes",
                "away_at_stop",
                "ticks",
                "movement",
                "idle",
                "sensing",
                "radio",
                "parked_energy",
                "trace_hash",
                "initial_discovery",
                "parked",
                "min_battery",
                "overlap_rate",
                "discovery_auc",
            )
        },
        **{k: policy.stats[k] for k in ("standby_ticks", "sleep_starts", "wakes")},
    )
