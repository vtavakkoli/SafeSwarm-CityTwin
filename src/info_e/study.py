"""Frozen design. Five primary contrasts, three mechanism checks and a loss stress test."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

from src.v4.common import ROOT, digest, sha

from .bundle import provision
from .controller import Settings
from .maps import BASE, roster
from .run import episode

SEEDS = (11071, 11083, 11113, 11131, 11149)
PRIMARY = {"info_d": None, "info_e": Settings()}
CHECKS = {
    "e_standard": replace(Settings(), margin=18, dock=False),
    "e_awake": replace(Settings(), standby=False),
    "d_dock": None,
}
ENDPOINTS = ("discovery", "coverage", "sensed_fraction", "energy", "cost_per_weight")
OUTPUT = BASE / "study"


def fingerprint():
    paths = [
        *Path(__file__).parent.glob("*.py"),
        *(ROOT / "src/v4").glob("*.py"),
        ROOT / "configs/study_v4.json",
        ROOT / "configs/cities_info_e.csv",
        ROOT / "reproduction/EARS-Info-E-Maps.sha256",
    ]
    return digest(
        {str(p.relative_to(ROOT)): sha(p) for p in paths if p.name != "report.py" or p.parent.name == "v4"}
    )


def jobs(city):
    for case in product([city], range(3), ("NE", "SW"), SEEDS):
        for method, settings in PRIMARY.items():
            yield case, method, settings, "iid03"
        if case[3] == SEEDS[0]:
            for method, settings in CHECKS.items():
                yield case, method, settings, "iid03"
            for method, settings in PRIMARY.items():
                yield case, method, settings, "iid30"


def run_city(city, out, signature):
    rows = [dict(episode(out, *args), protocol=signature) for args in jobs(city)]
    p = out / f"{city}.csv"
    with p.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    p.with_suffix(".tmp").replace(p)
    return city, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=[c["id"] for c in roster()])
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    provision(args.out)
    cities = [args.city] if args.city else [c["id"] for c in roster()]
    signature = fingerprint()
    print("Study", signature, flush=True)
    with ProcessPoolExecutor(min(args.workers, len(cities))) as pool:
        for fut in as_completed(pool.submit(run_city, c, args.out, signature) for c in cities):
            print(*fut.result(), flush=True)


if __name__ == "__main__":
    main()
