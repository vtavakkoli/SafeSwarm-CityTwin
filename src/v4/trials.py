"""Balanced scenario matrix and single-episode execution. No access to hidden data in actors."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
from time import perf_counter

import numpy as np

from .common import CITIES, EV, MAP, digest, sha
from .maps import load_map
from .policies import Team
from .world import World

LEARNED = ("ippo", "mappo", "qmix")
PAIR = ("info_d", "ears_safe")
FACTORS = tuple(f"fac_{k:04b}" for k in range(16))
EXTRAS = ("local", "no_priority", "no_cache", "shared")


@dataclass(frozen=True)
class Trial:
    city: str
    patch: int
    zone: str
    seed: int
    panel: str
    method: str
    training: int = 0
    network: str = EV["primary_network"]
    team: int = EV["team"]
    grid: int = MAP["primary_grid"]
    horizon: int = EV["horizon"]
    targets: str = "observed"
    noise: bool = False
    option: str = ""
    value: float = 0.0

    def key(self):
        return digest(asdict(self))

    def case(self):
        return (self.city, self.patch, self.zone, self.seed)

    def episode_seed(self):
        # Independent streams across cities, patches and start districts, paired across policies.
        return int(digest(list(self.case()))[:8], 16)


def block(city, patch, zone, seed):
    """178 episodes per case. Variants are evaluated at identical external conditions."""
    base = Trial(city, patch, zone, seed, "iid03", "info_d")
    for mode in [*EV["networks"], "mission_stop"]:
        for name in EV["methods"]:
            for train in EV["training_seeds"] if name in LEARNED else (0,):
                yield replace(
                    base,
                    method=name,
                    training=train,
                    panel=mode,
                    network=mode if mode != "mission_stop" else EV["primary_network"],
                )
    for name in FACTORS + EXTRAS:
        yield replace(base, method=name, panel="ablation")
    for name in PAIR:
        for d in (3, 5, 10):
            yield replace(base, method=name, panel=f"delay{d}", network=f"delay{d}")
        yield replace(base, method=name, panel="noise", noise=True)
        yield replace(base, method=name, panel="swap", targets="shuffle")
        for size in (4, 16, 32):
            yield replace(base, method=name, panel=f"team{size}", team=size)
    for mode in ("iid30", "partition"):
        yield replace(base, method="shared", panel="ideal_" + mode, network=mode)


def matrix(pilot=False):
    if pilot:
        yield from block("amsterdam", 0, "NE", 421)
        return
    cities = [c["id"] for c in CITIES if c["split"] == "test"]
    for case in product(cities, range(MAP["patches"]), EV["starts"], EV["seeds"]):
        yield from block(*case)


@lru_cache(maxsize=8)
def prepared(path):
    return (*load_map(path), sha(path))


@lru_cache(maxsize=16)
def learned(path):
    from .learn import load_actor

    return load_actor(path)


def scenario(root, job):
    path = root / "maps" / job.city / f"p{job.patch}-{job.grid}.json.gz"
    free, weights, h = prepared(path)
    seed = job.episode_seed()
    if job.targets != "observed":
        rng = np.random.default_rng([seed, 290])
        cells = np.flatnonzero(free)
        pool = weights[weights > 0].copy()
        weights = np.zeros_like(weights)
        rng.shuffle(pool)
        if job.targets == "sparse":
            pool = pool[: max(1, len(pool) // 4)]
        if job.targets == "cluster":
            y, x = np.divmod(cells, len(free))
            i = rng.integers(len(cells))
            ids = np.argsort((x - x[i]) ** 2 + (y - y[i]) ** 2 + rng.random(len(cells)))[: len(pool)]
            loc = cells[ids]
        elif job.targets in ("shuffle", "sparse"):
            loc = rng.choice(cells, len(pool), replace=False)
        else:
            raise ValueError(job.targets)
        weights.flat[loc] = pool
    w = World(
        free,
        weights,
        team=job.team,
        horizon=job.horizon,
        network=job.network,
        zone=job.zone,
        seed=seed,
        mission_stop=job.panel == "mission_stop",
        noise=job.noise,
        shared=job.method == "shared",
        side_m=MAP["side_m"],
    )
    return w, h


def execute(root, job, pilot=False):
    started = perf_counter()
    w, h = scenario(root, job)
    if job.method in LEARNED:
        from .learn import model_dir

        controller = learned(model_dir(root, job.method, job.training, pilot) / "selected.pt")
    else:
        controller = Team(job.method, **({job.option: job.value} if job.option else {}))
    initial = digest(
        [
            h,
            w.pos.tolist(),
            w.bases,
            job.episode_seed(),
            job.network,
            job.noise,
            job.horizon,
            job.targets,
            job.team,
        ]
    )
    timings = []
    gaps = []
    while not w.done:
        obs = w.observe()
        start = perf_counter()
        actions, intents = controller.act(obs)
        timings.append(perf_counter() - start)
        w.step(obs, actions, intents)
        gaps.append(float(np.min(w.battery - w.bound * w.home[w.pos] - w.reserve)))
    results = w.metrics()
    if job.panel != "mission_stop" and results["ticks"] != job.horizon:
        raise RuntimeError("Fixed-time trial stopped early")
    for k in (
        "collisions",
        "blocked_entries",
        "reserve_exceptions",
        "conflict_vetoes",
        "lost",
        "received",
        "stale",
        "interventions",
        "events",
        "accepted",
        "rejected",
        "route_ticks",
    ):
        results.setdefault(k, 0)
    for level in (80, 95):
        t = results[f"time{level}"]
        results[f"censored{level}"] = t is None
        results[f"restricted_time{level}"] = job.horizon if t is None else t
    results.update(controller.stats)
    results.update(
        initial=initial,
        map_hash=h,
        min_slack=min(gaps),
        actual_seed=job.episode_seed(),
        action_ms_mean=float(np.mean(timings) * 1e3),
        action_ms_p95=float(np.percentile(timings, 95) * 1e3),
        action_ms_max=max(timings) * 1e3,
        wall_seconds=perf_counter() - started,
    )
    return results
