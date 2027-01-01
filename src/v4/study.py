"""Freeze an experiment, run it resumably and reject partial or mismatched evidence."""

import argparse
import fcntl
import json
import os
import platform
import sqlite3
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import asdict
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from .common import DATA, EV, ROOT, SPEC, canonical, digest, put, read, sha
from .maps import geographic_audit, verify
from .qualify import audit
from .trials import LEARNED, execute, matrix


def snapshot(root, pilot, prior=()):
    from .learn import check_model

    excluded = geographic_audit(prior)
    if pilot:
        maps = {f"{c}/{i}": sha(p) for split in ("train", "validation") for c, i, p in verify(root, split)}
    else:
        maps = audit(root)["manifests"]
    models = {}
    for method in LEARNED:
        for seed in EV["training_seeds"]:
            p = check_model(root, method, seed, pilot)
            models[f"{method}/{seed}"] = [sha(p), sha(p.with_name("training.json"))]
    fixed = [
        "configs/cities_v4.json",
        "configs/study_v4.json",
        "requirements-v4.txt",
        "src/environment/city_twin.py",
        "src/environment/obstacles.py",
        "src/agents/observable_utils.py",
        "src/agents/ears_v6.py",
        "src/agents/ears_v9.py",
        "src/agents/bio_swarm_agents.py",
    ]
    files = [ROOT / f for f in fixed] + list((ROOT / "src/v4").glob("*.py"))
    if pilot:
        files = [f for f in files if f.name not in ("report.py", "diagnostics.py", "legacy.py")]
    code = {str(p.relative_to(ROOT)): sha(p) for p in files}
    env = {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "torch")}
    env.update(
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    )
    counts = Counter(j.panel for j in matrix(pilot))
    return dict(
        pilot=pilot,
        prior=list(prior),
        excluded=excluded,
        code=code,
        models=models,
        maps=maps,
        protocol=SPEC,
        environment=env,
        counts=dict(counts),
        total=sum(counts.values()),
        history_status="Repository and supplied exclusions only. Check private prior use.",
    )


def freeze(root, pilot, prior=()):
    out = root / ("pilot" if pilot else "study")
    path = out / "plan.json"
    if path.exists() or (out / "episodes.sqlite").exists():
        raise FileExistsError("Study exists. Use run to resume it.")
    record = snapshot(root, pilot, prior)
    put(path, dict(plan=record, sha256=digest(record)))
    return record


def reopen(root, pilot):
    out = root / ("pilot" if pilot else "study")
    record = read(out / "plan.json")
    plan = record["plan"]
    if digest(plan) != record["sha256"] or plan != snapshot(root, pilot, plan["prior"]):
        raise ValueError("Frozen inputs changed. Restore the exact study before resuming.")
    return out, record["sha256"]


@contextmanager
def lock(root, pilot):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ("pilot.lock" if pilot else "study.lock")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def open_db(path, pin):
    db = sqlite3.connect(path)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS meta(pin TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS episodes(id TEXT PRIMARY KEY,payload BLOB,checksum TEXT)")
    active = db.execute("SELECT pin FROM meta").fetchall()
    if not active and not db.execute("SELECT 1 FROM episodes LIMIT 1").fetchone():
        db.execute("INSERT INTO meta VALUES(?)", (pin,))
        db.commit()
    elif active != [(pin,)]:
        db.close()
        raise ValueError("Journal belongs to a different study")
    return db


def store(db, pin, job, result):
    key = job.key()
    record = dict(job=asdict(job), metrics=result)
    with db:
        db.execute("INSERT INTO episodes VALUES(?,?,?)", (key, canonical(record), digest([pin, key, record])))


def validated(db, pin, expected, require_all=False):
    found = set()
    for key, payload, check in db.execute("SELECT id,payload,checksum FROM episodes ORDER BY id"):
        row = json.loads(payload)
        if (
            key in found
            or key not in expected
            or digest(row["job"]) != key
            or digest([pin, key, row]) != check
            or canonical(row) != payload
        ):
            raise ValueError("Unexpected or corrupted trial")
        found.add(key)
        yield key, row
    if require_all and found != expected:
        raise ValueError(f"Incomplete evidence: {len(found)} of {len(expected)} runs")


def evaluate(root, jobs, pilot, workers):
    if workers < 1:
        raise ValueError("Specify a positive worker count")
    if workers == 1:
        for j in jobs:
            yield j, execute(root, j, pilot)
        return
    # Keep a bounded number in flight. One parent owns the SQLite writer.
    with ProcessPoolExecutor(workers) as pool:
        running = {}

        def add():
            j = next(jobs, None)
            if j:
                running[pool.submit(execute, root, j, pilot)] = j

        for _ in range(2 * workers):
            add()
        while running:
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in ready:
                job = running.pop(future)
                yield job, future.result()
                add()


def run(root, pilot, workers, limit=None):
    out, pin = reopen(root, pilot)
    jobs = {j.key(): j for j in matrix(pilot)}
    if len(jobs) != read(out / "plan.json")["plan"]["total"]:
        raise ValueError("Duplicate case")
    with closing(open_db(out / "episodes.sqlite", pin)) as db:
        done = {k for k, _ in validated(db, pin, jobs.keys())}
        pending = (v for k, v in jobs.items() if k not in done)
        for job, result in evaluate(root, islice(pending, limit), pilot, workers):
            store(db, pin, job, result)
            done.add(job.key())
            if len(done) % 25 == 0 or len(done) == len(jobs):
                print(len(done), "of", len(jobs), flush=True)
        print("Committed", len(done), "of", len(jobs))
    return len(done)


def report(root, pilot):
    from .report import export

    out, pin = reopen(root, pilot)
    keys = {j.key() for j in matrix(pilot)}
    with closing(open_db(out / "episodes.sqlite", pin)) as db:
        rows = [r["job"] | r["metrics"] for _, r in validated(db, pin, keys, require_all=True)]
    return export(out, rows, pilot, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["count", "freeze", "run", "report"])
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--pilot", action="store_true", help="One development block with short training")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prior", type=Path, help="At freeze only, a UTF-8 list of previously used cities")
    args = parser.parse_args()
    if args.command == "count":
        print(Counter(j.panel for j in matrix(args.pilot)))
        return
    if args.command != "freeze" and args.prior:
        parser.error("--prior is a freeze option")
    with lock(args.root, args.pilot):
        if args.command == "freeze":
            prior = (
                [s.strip() for s in args.prior.read_text().splitlines() if s.strip()] if args.prior else []
            )
            print("Frozen", freeze(args.root, args.pilot, prior)["total"])
        elif args.command == "run":
            run(args.root, args.pilot, args.workers, args.limit)
        else:
            report(args.root, args.pilot)


if __name__ == "__main__":
    main()
