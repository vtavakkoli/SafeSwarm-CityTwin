"""Run full-budget selected policies and five controls on the two validation cities only."""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import pandas as pd

from src.v4.common import DATA, EV, put, sha
from src.v4.learn import check_model
from src.v4.maps import verify
from src.v4.study import evaluate
from src.v4.trials import LEARNED, block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.root
    valid = verify(root, "validation")
    models = {
        f"{kind}/{seed}": sha(check_model(root, kind, seed))
        for kind, seed in product(LEARNED, EV["training_seeds"])
    }
    jobs = (
        job
        for (city, j, _), zone in product(valid, EV["starts"])
        for job in block(city, j, zone, 64013)
        if job.panel == EV["primary_network"]
    )
    rows = []
    for job, metrics in evaluate(root, jobs, False, args.workers):
        rows.append(asdict(job) | metrics)
        if len(rows) % 20 == 0:
            print("Validation", len(rows), flush=True)
    data = pd.DataFrame(rows).sort_values(["city", "patch", "zone", "method", "training"])
    grouped = data.groupby(["city", "patch", "zone"])
    if (
        len(data) != 240
        or len(grouped) != 12
        or not (grouped.size() == 20).all()
        or not (grouped.initial.nunique() == 1).all()
        or not (data.ticks == EV["horizon"]).all()
    ):
        raise ValueError("Incomplete or unmatched validation conditions")
    out = root / "development"
    out.mkdir(exist_ok=True, parents=True)
    fields = ["discovery", "coverage", "energy", "conflict_vetoes", "incidents", "reserve_exceptions"]
    data.groupby(["method", "training", "city"])[fields].mean().to_csv(out / "by_seed.csv")
    data.groupby("method")[fields].mean().to_csv(out / "descriptive.csv")
    data.to_csv(out / "development.csv", index=False)
    put(
        out / "summary.json",
        dict(
            label="Validation cities only. Used for checkpoint selection.",
            episodes=len(rows),
            hashes=models,
            script=sha(__file__),
            export=sha(out / "development.csv"),
        ),
    )


if __name__ == "__main__":
    main()
