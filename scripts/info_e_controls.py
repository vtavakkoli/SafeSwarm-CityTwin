"""Post hoc replication of the mechanism checks on all five seeds without changing the primary design."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.info_e.bundle import provision
from src.info_e.maps import roster
from src.info_e.report import KEY, PARTS, city_means, contrasts, verify
from src.info_e.run import episode
from src.info_e.study import CHECKS, OUTPUT, SEEDS, fingerprint
from src.v4.report import holm


def extra(task):
    root, case, signature = task
    return [dict(episode(root, case, method, cfg), protocol=signature) for method, cfg in CHECKS.items()]


def extended(root, workers, replay):
    provision(root)
    cities = [c["id"] for c in roster()]
    base = pd.concat([pd.read_csv(root / (city + ".csv")) for city in cities], ignore_index=True)
    verify(base, root)
    signature = fingerprint()
    more = root / "extra_controls.csv"
    if not replay:
        tasks = [(root, case, signature) for case in product(cities, range(3), ("NE", "SW"), SEEDS[1:])]
        rows = []
        with ProcessPoolExecutor(workers) as pool:
            for i, chunk in enumerate(pool.map(extra, tasks, chunksize=3), 1):
                rows.extend(chunk)
                if i % 60 == 0:
                    print(len(rows), "additional controls complete", flush=True)
        pd.DataFrame(rows).to_csv(more, index=False)
    add = pd.read_csv(more)
    expected = {
        (*case, "iid03", m) for case in product(cities, range(3), ("NE", "SW"), SEEDS[1:]) for m in CHECKS
    }
    if set(add[KEY].itertuples(index=False, name=None)) != expected or add.duplicated(KEY).any():
        raise ValueError("Unexpected additional controls")
    if (add.protocol != signature).any() or (add.ticks != 160).any() or add.isna().any().any():
        raise ValueError("Bad control protocol or missing data")
    if not np.allclose(add[PARTS].sum(axis=1), add.energy, rtol=0, atol=1e-8):
        raise ValueError("Control energy accounting mismatch")
    df = pd.concat([base[base.network == "iid03"], add], ignore_index=True)
    if (df.groupby(KEY[:-1])[["start", "map_hash", "initial_discovery"]].nunique() != 1).any().any():
        raise ValueError("Control pairing mismatch")
    means = city_means(df)
    means.to_csv(root / "extended_by_city.csv")
    print(
        means.groupby(level="method")
        .mean()[
            [
                "discovery",
                "coverage",
                "sensed_fraction",
                "energy",
                "cost_per_weight",
                "away_at_stop",
                "incidents",
            ]
        ]
        .to_string()
    )
    tables = []
    for control in CHECKS:
        sub = df[df.method.isin([control, "info_e"])].copy()
        sub.loc[sub.method == control, "method"] = "info_d"
        table = contrasts(city_means(sub)).rename(columns={"info_d": "control_mean"}).drop(columns=["p_holm"])
        tables.append(table.assign(control=control))
    report = pd.concat(tables, ignore_index=True)
    report["p_holm_15"] = holm(report.p)
    report.to_csv(root / "extended.csv", index=False)
    print(report[["control", "metric", "delta", "p_holm_15"]].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    extended(args.out, args.workers, args.replay)
