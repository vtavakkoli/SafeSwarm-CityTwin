"""One node, independent simulation workers, one resumable SQLite journal."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from src.v4.common import DATA, ROOT, read, sha


def worker_count(request="auto", slurm="", *, affinity=None, cgroup=Path("/sys/fs/cgroup")):
    """Respect cpusets, CPU quotas, scheduler allocations and an optional smaller pool."""
    if affinity is None:
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    caps = [affinity]
    v2 = cgroup / "cpu.max"
    if v2.is_file():
        quota, period = v2.read_text().split()
        if quota != "max":
            caps.append(max(1, int(quota) // int(period)))
    else:
        for folder in (cgroup / "cpu", cgroup / "cpu,cpuacct", cgroup):
            limit = folder / "cpu.cfs_quota_us"
            if limit.is_file():
                quota = int(limit.read_text())
                if quota > 0:
                    caps.append(max(1, quota // int((folder / "cpu.cfs_period_us").read_text())))
                break
    for value in (request, slurm):
        if value not in ("", "auto"):
            if not str(value).isdecimal() or int(value) < 1:
                raise ValueError(f"Expected auto or a positive worker count, received {value!r}")
            caps.append(int(value))
    return min(caps)


def provision(root, inputs):
    # The checksum file is part of the image. Never trust a replacement supplied with a mount.
    expected = (ROOT / "reproduction/SHA256SUMS").read_text().splitlines()
    archives = []
    for line in expected:
        fingerprint, name = line.split()
        path = inputs / name
        if sha(path) != fingerprint:
            raise ValueError(f"Release input checksum mismatch for {path}")
        archives.append(path)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        temp = Path(scratch)
        for path in archives:
            with ZipFile(path) as archive:
                for member in archive.namelist():
                    parts = Path(member).parts
                    if parts[:2] != ("results", "v4") or ".." in parts:
                        raise ValueError(f"Unsafe archive member {member}")
                archive.extractall(temp)
        staged = temp / "results/v4"
        for name in ("maps", "models"):
            destination = root / name
            if destination.is_symlink():
                raise ValueError(f"Unexpected symlink at {destination}")
            if not destination.exists():
                (staged / name).rename(destination)
            else:
                for f in (staged / name).rglob("*"):
                    if f.is_file() and sha(destination / f.relative_to(staged / name)) != sha(f):
                        raise ValueError(f"Changed {name} input {f.name}. Choose a clean output directory.")
        # Keep published evidence distinct from the reproduction's own output.
        ref = staged / "development/development.csv"
        if sha(ref) != read(staged / "development/summary.json")["export"]:
            raise ValueError("Invalid reference validation file")
        shutil.copyfile(ref, root / "reference-validation.csv")
        for name in ("MAPS.txt", "atlas.html"):
            if not (root / name).exists():
                shutil.copyfile(staged / name, root / name)


def compare_validation(root):
    import pandas as pd

    keys = ["city", "patch", "zone", "method", "training"]
    fields = [
        "initial",
        "trace_hash",
        "discovery",
        "coverage",
        "energy",
        "incidents",
        "conflict_vetoes",
        "reserve_exceptions",
    ]

    def table(path):
        frame = pd.read_csv(path)
        if len(frame) != 240 or frame.duplicated(keys).any():
            raise ValueError("Expected 240 distinct validation episodes")
        return frame.set_index(keys)[fields].sort_index()

    pd.testing.assert_frame_equal(
        table(root / "reference-validation.csv"),
        table(root / "development/development.csv"),
        check_exact=True,
    )
    print("All 240 validation traces and checked outcomes match the reference.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["all", "verify", "validate", "freeze", "run", "report", "count", "test"],
        default="all",
        nargs="?",
    )
    parser.add_argument("--limit", type=int, help="Maximum additional episodes for run only")
    parser.add_argument("--prior", type=Path, help="Prior city list at first freeze")
    args = parser.parse_args()
    if args.limit is not None and (args.stage != "run" or args.limit < 0):
        parser.error("--limit requires run and a nonnegative integer")
    if args.prior is not None and args.stage not in ("all", "freeze"):
        parser.error("Use --prior at the first freeze")
    workers = worker_count(os.getenv("WORKERS", "auto"), os.getenv("SLURM_CPUS_PER_TASK", ""))
    print(f"V4 uses {workers} process workers and one numerical thread per process.", flush=True)
    if args.stage == "count":
        return
    root = Path(os.environ.get("ROOT_V4", DATA)).resolve()
    inputs = Path(os.environ.get("V4_INPUTS", ROOT / "reproduction")).resolve()
    env = dict(
        os.environ,
        ROOT_V4=str(root),
        WORKERS=str(workers),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    if args.stage == "test":
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *map(str, sorted((ROOT / "tests").glob("test_v4*.py")))],
            cwd=ROOT,
            env=env,
            check=True,
        )
        return

    def call(stage, *extra):
        subprocess.run(["bash", "scripts/v4_run.sh", stage, *extra], cwd=ROOT, env=env, check=True)

    root.mkdir(exist_ok=True, parents=True)
    with (root / "parallel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provision(root, inputs)
        call("verify")
        if args.stage == "validate":
            call("validate")
            compare_validation(root)
        if args.stage in ("freeze", "all"):
            plan = root / "study/plan.json"
            if not plan.exists():
                call("freeze", *(["--prior", str(args.prior.resolve())] if args.prior else []))
            elif args.prior is not None:
                raise ValueError("A frozen plan exists. Prior exposure inputs cannot be changed on resume.")
            elif args.stage == "freeze":
                call("run", "--limit", "0")
            print("Plan", read(plan)["sha256"], flush=True)
        if args.stage in ("run", "all"):
            call("run", *(["--limit", str(args.limit)] if args.limit is not None else []))
        if args.stage in ("report", "all"):
            call("report")


if __name__ == "__main__":
    main()
