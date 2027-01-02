"""EARS-Info-E versus all eight V4 implementations on the same 600 cases."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.v4_parallel import provision as legacy
from scripts.v4_parallel import worker_count
from src.info_e.bundle import provision
from src.info_e.controller import Settings
from src.info_e.maps import roster
from src.info_e.run import dock, episode
from src.info_e.study import ENDPOINTS, SEEDS
from src.v4.common import EV, ROOT, digest, sha
from src.v4.policies import Team
from src.v4.trials import LEARNED, Trial, learned, scenario

OUT = ROOT / "results/v4-matched"
CITIES = [c["id"] for c in roster()]
GROUPS = {f"{c}-{z}": (c, z) for c, z in product(CITIES, ("NE", "SW"))}
METHODS = tuple(EV["methods"])
TRAIN = tuple(EV["training_seeds"])
PANELS = ("native", "common")
COLUMNS = (
    "ticks",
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
DESIGN = dict(
    cities=CITIES,
    methods=METHODS,
    training=TRAIN,
    panels=PANELS,
    seeds=SEEDS,
    endpoints=ENDPOINTS,
    tests="two-sided sign flips of city effects, global Holm 80",
    team=8,
    horizon=160,
    network="iid03",
    zones=["NE", "SW"],
    patches=[0, 1, 2],
)


def prepare(root):
    from src.v4.learn import check_model

    root.mkdir(exist_ok=True, parents=True)
    legacy(root, ROOT / "reproduction")
    provision(root)
    checks = {f"{m}-{t}": sha(check_model(root, m, t)) for m, t in product(LEARNED, TRAIN)}
    if len(set(checks.values())) != 15:
        raise ValueError("Nonunique learned checkpoints")
    return checks


def cases(group):
    city, zone = GROUPS[group]
    for patch, seed in product(range(3), SEEDS):
        yield city, patch, zone, seed


def jobs(case):
    yield case, "info_e", 0, "both"
    for method in METHODS:
        for train in TRAIN if method in LEARNED else (0,):
            for panel in PANELS:
                yield case, method, train, panel


def force_return(obs, actions, intents, requests):
    """Use the archived D+dock wrapper for every rival. Never expose target ground truth."""
    for i, o in enumerate(obs):
        if o.battery - o.home[o.pos] * o.move_bound <= 20.0 or o.horizon - o.t <= o.home[o.pos] + 3:
            requests[i] = True
        if requests[i]:
            valid = np.flatnonzero(o.valid)
            actions[i] = int(valid[o.home[o.geom.moves[o.pos, valid]].argmin()])
            intents[i] = (-1, -1)


def run(task):
    root, job = task
    case, method, training, panel = job
    trial = Trial(*case, "energy", method, training, network="iid03")
    if method == "info_e":
        m = episode(root, case, method, Settings())
    else:
        w, h = scenario(root, trial)
        start = digest(
            [h, w.pos.tolist(), w.bases, trial.episode_seed(), trial.network, trial.horizon, trial.team]
        )
        policy = (
            learned(root / "models" / method / str(training) / "selected.pt") if training else Team(method)
        )
        requests = np.zeros(w.team, dtype=bool)
        early = moves = retreads = 0
        while not w.done:
            obs = w.observe()
            actions, intents = policy.act(obs)
            if panel == "common":
                force_return(obs, actions, intents, requests)
            previous = w.covered.copy()
            w.step(obs, actions, intents)
            if panel == "common":
                early += dock(w, requests)
            moving = w.last_action > 0
            moves += int(moving.sum())
            retreads += int(previous[w.pos[moving]].sum())
        m = w.metrics() | dict(start=start, map_hash=h, early_docks=early, moves=moves, retreads=retreads)
    return dict(
        city=case[0],
        patch=case[1],
        zone=case[2],
        seed=case[3],
        method=method,
        training=training,
        panel=panel,
        **{k: m.get(k, 0) for k in (*COLUMNS, "start", "map_hash", "early_docks", "moves", "retreads")},
    )


def worker(root, group, workers):
    tasks = [(root, j) for case in cases(group) for j in jobs(case)]
    final = root / f"{group}.jsonl.gz"
    tmp = final.with_suffix(".tmp")
    with ProcessPoolExecutor(worker_count(workers)) as pool, gzip.open(tmp, "wt") as handle:
        for i, row in enumerate(pool.map(run, tasks, chunksize=2), 1):
            handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print(group, i, flush=True)
    if i != 615:
        raise ValueError("Incomplete matrix")
    tmp.replace(final)
    print(group, i, sha(final), flush=True)


def archive():
    path = ROOT / "reproduction/EARS-Info-E-Evidence.zip"
    if sha(path) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Prior evidence checksum mismatch")
    with ZipFile(path) as z:
        import pandas as pd

        data = pd.concat([pd.read_csv(z.open(name + ".csv")) for name in [*CITIES, "extra_controls"]])
    return data[(data.network == "iid03") & data.method.isin(["info_e", "info_d", "d_dock"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--group", choices=list(GROUPS) + ["all", "plan"], default="plan")
    args = parser.parse_args()
    checks = prepare(args.out)
    print(digest(DESIGN), len(checks), "verified checkpoints", flush=True)
    if args.group != "plan":
        for key in GROUPS if args.group == "all" else [args.group]:
            worker(args.out, key, args.workers)


if __name__ == "__main__":
    main()
