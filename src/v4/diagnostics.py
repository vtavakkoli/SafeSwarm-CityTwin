"""Reproducible development-only sensitivities and scalability measurements."""

import argparse
import resource
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import ndimage

from .common import DATA, MAP, put, read, sha
from .maps import verify
from .policies import Team
from .trials import Trial, execute, scenario
from .world import World, geometry

SWEEPS = {
    "threshold": [0.0, 0.04, 0.08, 0.12, 0.16, 0.24],
    "information_weight": [1.0, 1.5, 2.0, 2.5, 3.0],
    "travel_discount": [0.05, 0.10, 0.15, 0.20, 0.30],
    "priority": [0.0, 0.25, 0.5, 1.0],
    "novelty_weight": [0.175, 0.35, 0.70],
    "ttl": [1, 3, 5, 10],
}


def cases(quick):
    for city, patch, zone, seed in product(
        ("amsterdam", "prague"),
        range(1 if quick else 3),
        ("NE",) if quick else ("NE", "SW"),
        (8501,) if quick else (8501, 8513, 8543),
    ):
        base = Trial(city, patch, zone, seed, "sensitivity", "info_d")
        for key, levels in SWEEPS.items():
            for value in levels:
                yield replace(base, option=key, value=value)
        for variant in ["observed", "sparse", "cluster", "shuffle"]:
            yield replace(base, panel="distribution", targets=variant)
        for n in MAP["resolutions"]:
            yield replace(base, panel="resolution", grid=n, horizon=2 * n)


def density_trial(root, job, delta):
    """Geometry-only corruption. Preserve a connected region and record any lost POIs."""
    w, _ = scenario(root, job)
    free = w.geom.free.reshape(job.grid, job.grid).copy()
    weights = w.targets.reshape(free.shape).copy()
    rng = np.random.default_rng([job.episode_seed(), 5001])
    target = free if delta > 0 else ~free
    ids = np.flatnonzero(target)
    count = min(len(ids), round(abs(delta) * free.size))
    free.flat[rng.permutation(ids)[:count]] = delta < 0
    labels, n = ndimage.label(free)
    if n == 0:
        raise ValueError("Empty perturbation")
    free = labels == 1 + np.bincount(labels.ravel())[1:].argmax()
    weights[~free] = 0.0
    z = World(
        free,
        weights,
        team=job.team,
        horizon=job.horizon,
        network=job.network,
        zone=job.zone,
        seed=job.episode_seed(),
    )
    policy = Team(job.method)
    while not z.done:
        obs = z.observe()
        z.step(obs, *policy.act(obs))
    return dict(
        z.metrics(),
        obstacle_shift=delta,
        actual_blocked=1.0 - float(free.mean()),
        remaining_targets=int(np.count_nonzero(weights)),
    )


def sensitivity(root, quick):
    for job in cases(quick):
        info = read(root / "maps" / job.city / "manifest.json")["accepted"][job.patch]["levels"][
            str(job.grid)
        ]
        result = execute(root, job)
        yield asdict(job) | result | dict(density=info["density"], grid_targets=info["targets"])
        if job.panel == "distribution" and job.targets == "observed":
            for shift in (-0.05, 0.0, 0.05, 0.10):
                yield asdict(replace(job, panel="density")) | density_trial(root, job, shift)


def scale(root, quick):
    # Force cold starts between rows. Linux ru_maxrss is a process high water mark.
    for n, team, rep in product(MAP["resolutions"], (4, 8, 16, 32, 64, 128), range(1 if quick else 3)):
        geometry.cache_clear()
        job = Trial(
            "vienna", rep, "NE", 11001 + rep, "scalability", "info_d", grid=n, team=team, horizon=2 * n
        )
        started = perf_counter()
        w, _ = scenario(root, job)
        policy = Team(job.method)
        init = perf_counter() - started
        times = []
        for _ in range(12 if quick else job.horizon):
            obs = w.observe()
            start = perf_counter()
            acts = policy.act(obs)
            times.append(1000 * (perf_counter() - start))
            w.step(obs, *acts)
        # One controlled relocation query independent of the natural event frequency.
        sample = obs[0]
        open_mask = sample.geom.free & ~sample.belief.seen
        natural = dict(policy.stats)
        start = perf_counter()
        policy.actors[0].choose_goal(sample, open_mask, 0.0)
        cold_candidate_ms = 1000 * (perf_counter() - start)
        vis = w.geom.visible
        yield dict(
            grid=n,
            team=team,
            replicate=rep,
            ticks=w.time,
            init_seconds=init,
            latency_ms_median=float(np.median(times)),
            latency_ms_p95=float(np.percentile(times, 95)),
            latency_ms_max=float(np.max(times)),
            probe_ms=cold_candidate_ms,
            process_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            visibility_bytes=vis.data.nbytes + vis.indices.nbytes + vis.indptr.nbytes,
            cache_hits=natural.get("hits", 0),
            fields=natural.get("builds", 0),
            visibility_nnz=vis.nnz,
            bytes_sent=w.net.stats["bytes_sent"],
            **natural,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sensitivity", "scale"))
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    for split in ("train", "validation"):
        verify(args.root, split)
    name = args.mode + ("-quick" if args.quick else "")
    target = args.root / "diagnostics" / (name + ".csv")
    target.parent.mkdir(exist_ok=True, parents=True)
    records = []
    for rec in (scale if args.mode == "scale" else sensitivity)(args.root, args.quick):
        records.append(rec)
        print(name, len(records), rec.get("grid"), rec.get("team"), flush=True)
    pd.DataFrame(records).to_csv(target, index=False)
    put(
        target.with_suffix(".json"),
        dict(
            count=len(records), quick=args.quick, split="development", sha256=sha(target), code=sha(__file__)
        ),
    )


if __name__ == "__main__":
    main()
