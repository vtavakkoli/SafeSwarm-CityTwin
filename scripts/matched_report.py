"""Audit the entire crossed design and compare Info-E with eight paired alternatives."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.matched import (
    CITIES,
    COLUMNS,
    DESIGN,
    ENDPOINTS,
    GROUPS,
    METHODS,
    OUT,
    PANELS,
    SEEDS,
    archive,
    cases,
    jobs,
    prepare,
)
from src.v4.common import digest, put, sha
from src.v4.report import STATS, holm, interval, sign_flip

CASE = ["city", "patch", "zone", "seed"]
KEY = CASE + ["method", "training", "panel"]
COSTS = ["movement", "idle", "sensing", "radio", "parked_energy"]
LOWER = {"energy", "cost_per_weight"}
METRICS = [k for k in COLUMNS if k not in ("trace_hash", "ticks")] + ["early_docks", "moves", "retreads"]


def read_shard(stream, expected):
    rows = [json.loads(line) for line in stream]
    keys = [tuple(r[k] for k in KEY) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing, duplicate or unplanned condition")
    return rows


def expected_jobs(group):
    return {(*case, m, t, p) for c in cases(group) for case, m, t, p in jobs(c)}


def collect(root, source):
    rows = []
    if source:
        with ZipFile(source) as bundle:
            for g in GROUPS:
                with bundle.open(g + ".jsonl.gz") as raw, gzip.GzipFile(fileobj=raw) as stream:
                    rows.extend(read_shard(stream, expected_jobs(g)))
    else:
        for g in GROUPS:
            with gzip.open(root / (g + ".jsonl.gz")) as stream:
                rows.extend(read_shard(stream, expected_jobs(g)))
    return pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)


def verify(df, root):
    if len(df) != 24600 or df.duplicated(KEY).any() or df.isna().any().any():
        raise ValueError("Invalid trial matrix")
    if not np.isfinite(df.select_dtypes("number")).all().all() or not (df.ticks == 160).all():
        raise ValueError("Invalid metrics or time horizon")
    if (df.groupby(CASE)[["start", "map_hash", "initial_discovery"]].nunique() != 1).any().any():
        raise ValueError("Unmatched initial state")
    for (city, patch), block in df.groupby(["city", "patch"]):
        if not (block.map_hash == sha(root / "maps" / city / f"p{patch}-80.json.gz")).all():
            raise ValueError("Map hash mismatch")
    if not np.allclose(df[COSTS].sum(axis=1), df.energy, rtol=0, atol=1e-8):
        raise ValueError("Energy components do not balance")
    if not np.allclose(df.movement, 0.55 * df.moves, rtol=0, atol=1e-8):
        raise ValueError("Movement cost mismatch")
    if (
        (df.retreads > df.moves).any()
        or (df.coverage > df.sensed_fraction).any()
        or (df.loc[df.panel == "native", "early_docks"] != 0).any()
    ):
        raise ValueError("Invalid movement, sensing or docking")
    for m in ["discovery", "coverage", "sensed_fraction", "initial_discovery"]:
        if not df[m].between(0, 1).all():
            raise ValueError("Fraction out of range")
    # Prior archive supplies independent expected starts and traces for each matched case.
    now = df[df.method.isin(["info_d", "info_e"])].copy()
    now.loc[now.panel == "common", "method"] = "d_dock"
    names = CASE + ["method"]
    prior = archive().set_index(names)
    for col in ["start", "trace_hash"]:
        pd.testing.assert_series_equal(now.set_index(names)[col].sort_index(), prior[col].sort_index())


def compare_replay(df, root):
    expected = {(*case, m, t, p) for city in CITIES for case, m, t, p in jobs((city, 0, "NE", SEEDS[0]))}
    with gzip.open(root / "replay.gz") as stream:
        local = pd.DataFrame(read_shard(stream, expected)).set_index(KEY).sort_index()
    subset = df.set_index(KEY).loc[local.index].sort_index()
    pd.testing.assert_frame_equal(subset, local, check_exact=True)
    return len(local)


def city_table(frame):
    # Every checkpoint is evaluated on all 30 cases in each city.
    means = frame.groupby(["city", "method"])[METRICS].mean()
    if (means.weight <= 0).any():
        raise ValueError("No yield in a pooled city. Energy per weight is undefined.")
    means["cost_per_weight"] = means.energy / means.weight
    return means


def energy_units(effects):
    """Integer lattice for city means of 30 or 150 episodes in units of 0.005."""
    scaled = effects * (200 * 150)
    if not np.allclose(scaled, np.rint(scaled), rtol=0, atol=1e-6):
        raise ValueError("Unexpected energy quantum")
    return np.rint(scaled).astype(np.int64)


def contrasts(means, panel):
    e = means.xs("info_e", level="method")
    rows = []
    for method in METHODS:
        other = means.xs(method, level="method")
        if not e.index.equals(other.index) or len(other) != 20:
            raise ValueError("Missing city pair")
        for metric in ENDPOINTS:
            x = (e[metric] - other[metric]).to_numpy()
            direction = -1 if metric in LOWER else 1
            # Integer arithmetic preserves all exact energy ties in the permutation tail.
            test_values = energy_units(x) if metric == "energy" else x
            lo, hi = interval(x)
            rows.append(
                dict(
                    panel=panel,
                    competitor=method,
                    metric=metric,
                    info_e=e[metric].mean(),
                    baseline=other[metric].mean(),
                    delta=x.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    city_wins=int((direction * test_values > 0).sum()),
                    ties=int((test_values == 0).sum()),
                    p=sign_flip(test_values),
                )
            )
    return rows


def adjust(rows):
    df = pd.DataFrame(rows)
    if len(df) != 80 or df.duplicated(["panel", "competitor", "metric"]).any():
        raise ValueError("Incomplete test family")
    df["holm80"] = holm(df.p)
    favorable = np.where(df.metric.isin(LOWER), -df.delta, df.delta)
    df["winner"] = np.where(
        df.holm80 < 0.05, np.where(favorable > 0, "info_e", df.competitor), "inconclusive"
    )
    return df


def summarize(df, folder):
    rows = []
    summary = []
    by_city = []
    seeds = []
    sensitivity = []
    for panel in PANELS:
        f = df[df.panel.isin(["both", panel])]
        means = city_table(f)
        rows += contrasts(means, panel)
        by_city.append(means.reset_index().assign(panel=panel))
        table = means.groupby(level="method").mean().sort_values("discovery", ascending=False)
        table["episodes"] = f.groupby("method").size()
        for col in ["incidents", "reserve_exceptions", "interventions", "away_at_stop"]:
            table["total_" + col] = f.groupby("method")[col].sum()
        summary.append(table.reset_index().assign(panel=panel))
        trained = f[f.training != 0].groupby(["training", "method", "city"])[METRICS].mean()
        # Supplementary intervals resample crossed training seeds and cities independently.
        for method in sorted(f.loc[f.training != 0, "method"].unique()):
            grid = trained.xs(method, level="method").discovery.unstack("training")
            diff = grid.rsub(means.xs("info_e", level="method").discovery, axis=0)
            lo, hi = interval(diff.to_numpy())
            sensitivity.append(
                dict(
                    panel=panel,
                    competitor=method,
                    seeds=grid.shape[1],
                    discovery_min=grid.mean().min(),
                    discovery_max=grid.mean().max(),
                    discovery_sd=grid.mean().std(),
                    delta=diff.to_numpy().mean(),
                    low=lo,
                    high=hi,
                )
            )
        seeds.append(trained.groupby(level=["method", "training"]).mean().reset_index().assign(panel=panel))
    out = adjust(rows)
    folder.mkdir(exist_ok=True, parents=True)
    out.to_csv(folder / "contrasts.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(folder / "training_sensitivity.csv", index=False)
    pd.concat(summary).to_csv(folder / "means.csv", index=False)
    pd.concat(by_city).to_csv(folder / "cities.csv", index=False)
    pd.concat(seeds).to_csv(folder / "checkpoints.csv", index=False)
    print(
        pd.concat(summary)[["panel", "method", *ENDPOINTS, "total_incidents", "total_away_at_stop"]]
        .round(5)
        .to_string(index=False)
    )
    print(out.pivot(index=["panel", "competitor"], columns="metric", values="winner").to_string())


def report(root, source, replay):
    models = prepare(root)
    df = collect(root, source)
    verify(df, root)
    n = compare_replay(df, root) if replay else 0
    folder = root / "tables"
    summarize(df, folder)
    put(
        folder / "audit.json",
        dict(
            design=DESIGN,
            design_hash=digest(DESIGN),
            models=models,
            episodes=len(df),
            cases=df.groupby(CASE).ngroups,
            matched_prior_traces=1800,
            local_replays=n,
            bootstrap=STATS["bootstrap_draws"],
            raw_zip=sha(source) if source else None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, help="Combined GitHub artifact ZIP")
    parser.add_argument("--replay", action="store_true", help="Require the independent local trace check")
    opt = parser.parse_args()
    report(opt.out, opt.source, opt.replay)
