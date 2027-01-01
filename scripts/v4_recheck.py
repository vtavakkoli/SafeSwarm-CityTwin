"""Recompute the six planned city tests from the Actions evidence archive."""

import argparse
import json
import tarfile
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v4_actions import GROUPS, PIN, TOTAL, read_part
from src.v4.common import EV, SPEC, digest, read, sha

CASE = ["city", "patch", "zone", "seed"]
KEY = CASE + ["panel", "method", "training"]
STATS = SPEC["statistics"]


def exact_p(deltas):
    """Count assignments in both tails by joining two sets of 1,024 signed sums."""
    x = np.asarray(deltas, dtype=float)
    if x.shape != (20,) or not np.isfinite(x).all():
        raise ValueError("Expected 20 finite differences")
    signs = np.array(list(product((-1, 1), repeat=10)))
    a = signs @ x[:10]
    b = np.sort(signs @ x[10:])
    bound = abs(x.sum()) - 32 * np.finfo(float).eps * np.abs(x).sum()
    if bound <= 0:
        return 1.0
    lower = np.searchsorted(b, -bound - a, side="right").sum()
    upper = (len(b) - np.searchsorted(b, bound - a, side="left")).sum()
    return float((lower + upper) / (2**20))


def recalculate(df):
    ref = df.loc[df.panel.eq("iid03")]
    if len(ref) != 12000 or not ref.ticks.eq(160).all():
        raise ValueError("Incomplete primary panel")
    pair = ref.loc[ref.method.isin(["info_d", "ears_safe"])]
    if not pair.groupby("city").size().eq(60).all():
        raise ValueError("Expected 30 paired comparisons in each city")

    def contrast(frame, col):
        grouped = frame.pivot(index=CASE, columns="method", values=col)
        return (grouped.info_d - grouped.ears_safe).groupby("city").mean()

    out = {"primary": contrast(pair, "discovery")}
    factorial = df[df.method.str.startswith("fac_")]
    for i, label in enumerate(["information", "timing", "reservations"]):
        levels = factorial.method.str[4 + i]
        by_level = factorial.groupby(["city", levels]).discovery.mean().unstack()
        out[label] = by_level["1"] - by_level["0"]
    # Follow the frozen order of arithmetic. Nearly tied signed sums can otherwise
    # move across the two-sided cutoff when two close energy means are subtracted.
    rates = pair.assign(rate=pair.energy / (pair.team * pair.ticks))
    rate_means = rates.groupby(["city", "method"]).rate.mean().unstack()
    out["energy"] = rate_means.info_d - rate_means.ears_safe
    diff = {}
    for panel in ("perfect", "iid30"):
        sub = df.loc[df.panel.eq(panel) & df.method.isin(["ears_safe", "info_d"])]
        diff[panel] = contrast(sub, "discovery")
    out["loss_interaction"] = diff["iid30"] - diff["perfect"]
    data = pd.DataFrame(out).sort_index()
    if data.shape != (20, 6) or data.isna().any().any():
        raise ValueError("Missing tests")
    indices = np.random.default_rng(STATS["bootstrap_seed"]).integers(20, size=(20000, 20))
    records = []
    for label, series in data.items():
        low, high = np.quantile(series.to_numpy()[indices].mean(axis=1), [0.025, 0.975])
        records.append(dict(test=label, mean=series.mean(), low=low, high=high, p_raw=exact_p(series)))
    result = pd.DataFrame(records).set_index("test")
    f = result["p_raw"].iloc[1:].sort_values()
    result["p_adjusted"] = result.p_raw
    result.loc[f.index, "p_adjusted"] = (f * np.arange(5, 0, -1)).cummax().clip(upper=1)
    return data, result


def energy_sensitivity(raw):
    """Diagnostic only. Preserve the frozen result and quantify numerical ties."""
    pair = raw.loc[raw.panel.eq("iid03") & raw.method.isin(["info_d", "ears_safe"])]
    # For 80x80 noiseless runs, all component costs are multiples of 0.005.
    quanta = pair.energy * 200
    if not np.allclose(quanta, quanta.round(), atol=1e-7, rtol=0):
        raise ValueError("Unexpected energy granularity")
    integer = pair.assign(quanta=quanta.round().astype("int64"))
    totals = integer.groupby(["city", "method"]).quanta.sum().unstack()
    summed = totals.info_d - totals.ears_safe
    rates = pair.assign(rate=pair.energy / (pair.team * pair.ticks))
    matched = rates.pivot(index=CASE, columns="method", values="rate")
    difference_first = (matched.info_d - matched.ears_safe).groupby("city").mean()
    return dict(raw_p_integer_quanta=exact_p(summed), raw_p_difference_first=exact_p(difference_first))


def recheck(root):
    plan = read(root / "plan.json")
    folder = root / "report"
    meta, source = read(folder / "completion.json"), read(folder / "sources.json")
    if not (PIN == plan["sha256"] == digest(plan["plan"]) == meta["plan"] == source["plan"]):
        raise ValueError("Plan mismatch")
    if meta["pilot"] or meta["cities"] != 20 or meta["episodes"] != TOTAL:
        raise ValueError("Unexpected report dimensions")
    for path, hashes in [(folder, meta["hashes"]), (root / "parts", source["parts"])]:
        for name, fingerprint in hashes.items():
            if Path(name).name != name or sha(path / name) != fingerprint:
                raise ValueError("Checksum mismatch")
    if set(source["parts"]) != {name + ".jsonl.gz" for name in GROUPS}:
        raise ValueError("Shard manifest mismatch")
    cols = KEY + ["initial", "trace_hash", "discovery", "coverage", "energy", "ticks", "team", "incidents"]
    raw = (
        pd.DataFrame({k: row[k] for k in cols} for name in GROUPS for row in read_part(root / "parts", name))
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    csv = pd.read_csv(folder / "episodes.csv", usecols=cols, float_precision="round_trip")
    pd.testing.assert_frame_equal(raw, csv[cols].sort_values(KEY).reset_index(drop=True), check_exact=True)
    if len(raw) != TOTAL or raw.duplicated(KEY).any() or not raw.groupby(CASE).size().eq(178).all():
        raise ValueError("Unbalanced raw results")
    if not raw.groupby(CASE + ["panel"]).initial.nunique().eq(1).all():
        raise ValueError("Unmatched input")
    if set(raw.training) != {0, *EV["training_seeds"]}:
        raise ValueError("Training seed mismatch")
    deltas, tests = recalculate(raw)
    reference = pd.read_csv(folder / "prespecified_tests.csv", index_col="test")
    effects = pd.read_csv(folder / "city_differences.csv", index_col="city")
    pd.testing.assert_frame_equal(deltas, effects[deltas.columns].sort_index(), atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(tests, reference.loc[tests.index, tests.columns], atol=1e-12, rtol=0)
    if list(tests.p_adjusted <= STATS["alpha"]) != list(reference.loc[tests.index, "reject_at_05"]):
        raise ValueError("Decisions differ")
    return dict(
        plan=PIN,
        episodes=len(raw),
        blocks=raw.groupby(CASE).ngroups,
        cities=len(deltas),
        parts=len(GROUPS),
        sign_assignments=2**20,
        energy_rounding_sensitivity=energy_sensitivity(raw),
        tests=tests.reset_index().to_dict("records"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work, tarfile.open(args.archive, "r:gz") as bundle:
        bundle.extractall(work, filter="data")
        print(json.dumps(recheck(Path(work)), indent=2))


if __name__ == "__main__":
    main()
