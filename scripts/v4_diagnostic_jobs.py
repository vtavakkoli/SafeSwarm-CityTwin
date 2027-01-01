"""Full development-only sweeps. Split workloads without touching the released simulator."""

import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.v4_parallel import provision, worker_count
from src.v4.common import MAP, ROOT, digest, put, read, sha
from src.v4.diagnostics import cases, density_trial
from src.v4.maps import verify
from src.v4.policies import Team
from src.v4.trials import Trial, execute, scenario
from src.v4.world import geometry

OUT = ROOT / "results/v4-diagnostic"
TEAMS = (4, 8, 16, 32, 64, 128)


def groups():
    # Keep one host free of other simulations during each timing measurement.
    for n, rep in product(reversed(MAP["resolutions"]), range(3)):
        for teams in [(128,), (64,), TEAMS[:4]] if n >= 160 else [TEAMS]:
            yield f"scale-{n}-{rep}-{max(teams)}", [(n, team, rep) for team in teams]
    for city, patch, zone in product(("amsterdam", "prague"), range(3), ("NE", "SW")):
        selected = []
        for job in cases(False):
            if (job.city, job.patch, job.zone) != (city, patch, zone):
                continue
            selected.append(job)
            if job.panel == "distribution" and job.targets == "observed":
                selected.extend(replace(job, panel="density", value=x) for x in (-0.05, 0.0, 0.05, 0.10))
        yield f"sweep-{city}-{patch}-{zone}", selected


def measure(job):
    if job.panel == "density":
        return asdict(job) | density_trial(OUT, job, job.value)
    info = read(OUT / "maps" / job.city / "manifest.json")["accepted"][job.patch]["levels"][str(job.grid)]
    return asdict(job) | execute(OUT, job) | dict(density=info["density"], grid_targets=info["targets"])


def benchmark(item):
    # Same full-horizon timing boundaries as src.v4.diagnostics.scale.
    n, team, rep = item
    geometry.cache_clear()
    job = Trial("vienna", rep, "NE", 11001 + rep, "scalability", "info_d", grid=n, team=team, horizon=2 * n)
    started = perf_counter()
    w, _ = scenario(OUT, job)
    policy = Team(job.method)
    init = perf_counter() - started
    times = []
    for _ in range(job.horizon):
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
    return dict(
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


def identity(item):
    return digest(list(item)) if isinstance(item, tuple) else item.key()


def run(name, tasks):
    provision(OUT, ROOT / "reproduction")
    for split in ("train", "validation"):
        verify(OUT, split)
    if name.startswith("scale"):
        rows = [benchmark(t) for t in tasks]
    else:
        with ProcessPoolExecutor(worker_count()) as pool:
            rows = list(pool.map(measure, tasks))
    cpu = next(
        (
            x.split(":", 1)[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        "unknown",
    )
    data = dict(
        name=name, commit=os.environ.get("GITHUB_SHA"), cpu=cpu, keys=list(map(identity, tasks)), rows=rows
    )
    put(OUT / "parts" / (name + ".json"), dict(data=data, checksum=digest(data)))
    print(name, len(rows), "completed")


def merge(all_groups):
    folder = OUT / "parts"
    if {p.stem for p in folder.glob("*.json")} != set(all_groups):
        raise ValueError("Missing or unexpected diagnostic groups")
    scale, sweep = [], []
    seen = set()
    for name, tasks in all_groups.items():
        doc = read(folder / (name + ".json"))
        data = doc["data"]
        if (
            doc["checksum"] != digest(data)
            or data["name"] != name
            or data["commit"] != os.environ.get("GITHUB_SHA")
            or data["keys"] != list(map(identity, tasks))
        ):
            raise ValueError(f"Corrupt diagnostic batch {name}")
        for task, row in zip(tasks, data["rows"], strict=True):
            key = identity(task)
            if key in seen:
                raise ValueError("Repeated diagnostic")
            seen.add(key)
            row.update(cpu=data["cpu"], batch=name)
            if isinstance(task, tuple):
                if (row["grid"], row["team"], row["replicate"]) != task or row["ticks"] != 2 * task[0]:
                    raise ValueError("Invalid scale row")
                scale.append(row)
            else:
                if any(row[k] != v for k, v in asdict(task).items()) or row["ticks"] != task.horizon:
                    raise ValueError("Invalid sensitivity row")
                sweep.append(row)
    if (len(scale), len(sweep)) != (72, 1404):
        raise ValueError("Incomplete diagnostic results")
    report = OUT / "report"
    report.mkdir(exist_ok=True)
    for name, rows in [("scale", scale), ("sensitivity", sweep)]:
        table = pd.DataFrame(rows)
        table.to_csv(report / (name + ".csv"), index=False)
        if name == "scale":
            result = table.groupby(["grid", "team"])[
                ["latency_ms_median", "latency_ms_p95", "latency_ms_max", "probe_ms", "process_max_rss_kib"]
            ].median()
        else:
            result = table.groupby(["panel", "option", "value", "grid", "targets"])[
                ["discovery", "coverage", "energy", "incidents"]
            ].mean()
        print(result.to_csv())
        result.to_csv(report / (name + "_summary.csv"))
    put(
        report / "audit.json",
        dict(
            commit=os.environ.get("GITHUB_SHA"),
            run=os.environ.get("GITHUB_RUN_ID"),
            scale=len(scale),
            sensitivity=len(sweep),
            split="development",
            timing="shared GitHub runners",
            files={p.name: sha(p) for p in sorted(report.glob("*.csv"))},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "worker", "merge"])
    parser.add_argument("--group")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    batches = dict(groups())
    if args.stage == "plan":
        ids = {identity(i) for batch in batches.values() for i in batch}
        if len(ids) != 1476 or sum(map(len, batches.values())) != len(ids):
            raise ValueError("Invalid coverage")
        with Path(os.getenv("GITHUB_OUTPUT", "/dev/stdout")).open("a") as handle:
            print("groups=" + json.dumps(list(batches), separators=(",", ":")), file=handle)
    elif args.stage == "worker":
        run(args.group, batches[args.group])
    else:
        merge(batches)


if __name__ == "__main__":
    main()
