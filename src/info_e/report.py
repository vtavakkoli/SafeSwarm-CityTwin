"""Reject incomplete or unmatched panels. Estimate paired city effects, with five Holm tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.v4.common import sha
from src.v4.report import holm, interval, sign_flip

from .bundle import provision
from .maps import roster
from .study import ENDPOINTS, OUTPUT, PRIMARY, SEEDS, fingerprint, jobs

KEY = ["city", "patch", "zone", "seed", "network", "method"]
PARTS = ["movement", "idle", "sensing", "radio", "parked_energy"]


def verify(df, root):
    cities = [c["id"] for c in roster()]
    expected = {(*case, n, m) for c in cities for case, m, _, n in jobs(c)}
    if df.duplicated(KEY).any() or set(df[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing, duplicated or unexpected trial")
    if df.isna().any().any() or not np.isfinite(df.select_dtypes("number")).all().all():
        raise ValueError("Missing or non-finite value")
    if not (df.protocol == fingerprint()).all() or not (df.ticks == 160).all():
        raise ValueError("Protocol or horizon mismatch")
    if (df.groupby(KEY[:-1])[["start", "initial_discovery"]].nunique() != 1).any().any():
        raise ValueError("Unmatched starts")
    for (city, patch), block in df.groupby(["city", "patch"]):
        if not (block.map_hash == sha(root / "maps" / city / f"p{patch}-80.json.gz")).all():
            raise ValueError("Map mismatch")
    if not np.allclose(df[PARTS].sum(axis=1), df.energy, rtol=0, atol=1e-8):
        raise ValueError("Energy accounting mismatch")
    if not np.allclose(df.moves * 0.55, df.movement, rtol=0, atol=1e-8):
        raise ValueError("Movement accounting mismatch")
    if (df.retreads > df.moves).any() or (df.coverage > df.sensed_fraction).any():
        raise ValueError("Inconsistent motion or coverage")
    for key in ["coverage", "sensed_fraction", "discovery", "initial_discovery"]:
        if not df[key].between(0, 1).all():
            raise ValueError("Invalid fraction")


def city_means(df):
    means = df.groupby(["city", "method"]).mean(numeric_only=True)
    if (means.weight <= 0).any():
        raise ValueError("Undefined pooled cost. Inspect zero-yield cities.")
    means["cost_per_weight"] = means.energy / means.weight
    return means.drop(columns=["seed", "patch"])


def contrasts(means):
    d = means.xs("info_d", level="method")
    e = means.xs("info_e", level="method")
    rows = []
    for metric in ENDPOINTS:
        x = (e[metric] - d[metric]).to_numpy()
        low, high = interval(x)
        direction = -1 if metric in ("energy", "cost_per_weight") else 1
        rows.append(
            dict(
                metric=metric,
                info_d=d[metric].mean(),
                info_e=e[metric].mean(),
                delta=x.mean(),
                ci_low=low,
                ci_high=high,
                wins=int((direction * x > 0).sum()),
                ties=int((x == 0).sum()),
                p=sign_flip(x),
            )
        )
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p)
    return result


def report(root):
    provision(root)
    df = pd.concat([pd.read_csv(root / (c["id"] + ".csv")) for c in roster()], ignore_index=True)
    verify(df, root)
    main = df[(df.network == "iid03") & df.method.isin(PRIMARY)]
    means = city_means(main)
    means.to_csv(root / "primary_by_city.csv")
    effects = contrasts(means)
    effects.to_csv(root / "effects.csv", index=False)
    print(effects.to_string(index=False))
    subset = df[df.seed == SEEDS[0]]
    panels = {
        "primary": means,
        "controls": city_means(subset[subset.network == "iid03"]),
        "loss30": city_means(subset[subset.network == "iid30"]),
    }
    results = pd.concat({k: v.groupby(level="method").mean() for k, v in panels.items()}, names=["panel"])
    results.to_csv(root / "means.csv")
    print(
        results[
            [
                "energy",
                "discovery",
                "coverage",
                "sensed_fraction",
                "retreads",
                "standby_ticks",
                "away_at_stop",
                "conflict_vetoes",
                "cost_per_weight",
            ]
        ]
        .round(5)
        .to_string()
    )
    print(
        df.groupby(["network", "method"])[
            ["incidents", "reserve_exceptions", "interventions", "away_at_stop", "sleep_starts", "wakes"]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    report(parser.parse_args().out)
