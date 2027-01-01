"""Prespecified city-level tests. No tests or rankings for partial or pilot runs."""

from itertools import combinations

import numpy as np
import pandas as pd

from .common import CITIES, EV, SPEC, put, sha
from .policies import FACTORS
from .trials import LEARNED

STATS = SPEC["statistics"]
CASE = ["city", "patch", "zone", "seed"]
MEASURES = [
    "discovery",
    "coverage",
    "sensed_fraction",
    "discovery_auc",
    "energy",
    "energy_per_robot_time",
    "energy_per_active_time",
    "energy_per_weight",
    "movement",
    "idle",
    "sensing",
    "radio",
    "parked_energy",
    "restricted_time80",
    "restricted_time95",
    "censored80",
    "censored95",
    "complete",
    "incidents",
    "collisions",
    "blocked_entries",
    "failures",
    "reserve_exceptions",
    "conflict_vetoes",
    "min_slack",
    "away_at_stop",
    "ticks",
    "overlap_rate",
    "mean_packet_age",
    "transmission_rate",
    "bytes_sent",
    "stale",
    "disagreement",
    "action_ms_mean",
    "action_ms_p95",
    "events",
    "accepted",
    "route_ticks",
    "wall_seconds",
]


def sign_flip(values):
    """Enumerate all signs under joint sign symmetry of independent city differences."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not 1 <= len(x) <= 20 or not np.isfinite(x).all():
        raise ValueError("Expected 1 to 20 finite city effects")
    dist = np.array([0.0])
    for delta in x:
        dist = np.concatenate([dist + delta, dist - delta])
    tol = 32 * np.finfo(float).eps * np.abs(x).sum()
    return float(np.mean(np.abs(dist) >= abs(x.sum()) - tol))


def holm(p):
    p = np.asarray(p, dtype=float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid p-value")
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def interval(x):
    """Resample cities and (if present) crossed training seeds separately."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Incomplete bootstrap matrix")
    rng = np.random.default_rng(STATS["bootstrap_seed"])
    n, k = x.shape
    sample = rng.integers(n, size=(STATS["bootstrap_draws"], n))
    seeds = rng.integers(k, size=(STATS["bootstrap_draws"], k))
    av = x[sample[:, :, None], seeds[:, None, :]].mean(axis=(1, 2))
    return np.percentile(av, [2.5, 97.5]).tolist()


def factorial(city):
    f = city[city.method.str.startswith("fac_")].pivot(index="city", columns="method", values="discovery")
    if len(f.columns) != 16 or f.isna().any().any():
        raise ValueError("Incomplete factorial cells")
    design = np.array([[1 if k == "1" else -1 for k in name[-4:]] for name in f.columns])
    effects = {}
    for size in range(1, 5):
        for ix in combinations(range(4), size):
            scale = np.prod(design[:, ix], axis=1)
            effects["*".join(FACTORS[i] for i in ix)] = f.to_numpy() @ scale / 8.0
    return pd.DataFrame(effects, index=f.index)


def contrasts(city):
    def effect(panel, metric):
        wide = city[city.panel == panel].pivot(index="city", columns="method", values=metric)
        return wide.info_d - wide.ears_safe

    main = effect("iid03", "discovery")
    f = factorial(city)
    deltas = pd.DataFrame(
        dict(
            primary=main,
            information=f.information,
            timing=f.event,
            reservations=f.reservations,
            energy=effect("iid03", "energy_per_robot_time"),
            loss_interaction=effect("iid30", "discovery") - effect("perfect", "discovery"),
        )
    )
    if (
        list(deltas.columns[1:]) != STATS["secondary_family"]
        or len(deltas) != 20
        or deltas.isna().any().any()
    ):
        raise ValueError("Changed family or missing city")
    tests = []
    for name, v in deltas.items():
        low, high = interval(v)
        tests.append(
            dict(
                test=name,
                mean=v.mean(),
                low=low,
                high=high,
                median=v.median(),
                n=len(v),
                positive=int((v > 0).sum()),
                zero=int((v == 0).sum()),
                p_raw=sign_flip(v),
            )
        )
    tab = pd.DataFrame(tests)
    tab["p_adjusted"] = np.r_[tab.p_raw.iloc[0], holm(tab.p_raw.iloc[1:])]
    tab["family"] = ["primary"] + ["secondary"] * 5
    tab["reject_at_05"] = tab.p_adjusted <= STATS["alpha"]
    return deltas, tab


def check(frame, pilot):
    expected = {"amsterdam"} if pilot else {c["id"] for c in CITIES if c["split"] == "test"}
    if set(frame.city) != expected or frame.duplicated(CASE + ["panel", "method", "training"]).any():
        raise ValueError("Duplicate or unknown geography")
    if (frame.groupby(CASE + ["panel"]).initial.nunique() != 1).any():
        raise ValueError("Unpaired starting state or link schedule")
    if not frame.discovery.between(0, 1).all() or not frame.coverage.between(0, 1).all():
        raise ValueError("Outcome out of range")
    if not np.isfinite(frame[["energy", "ticks", "discovery", "incidents"]]).all().all():
        raise ValueError("Nonfinite primary data")
    if (frame.incidents != frame.collisions + frame.blocked_entries + frame.failures).any():
        raise ValueError("Incomplete incident accounting")
    if not np.allclose(
        frame.energy, frame[["movement", "idle", "sensing", "radio", "parked_energy"]].sum(axis=1)
    ):
        raise ValueError("Incorrect energy accounting")
    if ((frame.ticks != frame.horizon) & (frame.panel != "mission_stop")).any():
        raise ValueError("Early stop in fixed-duration panel")
    active = frame[(frame.panel == "iid03") & (frame.method == "info_d")].set_index(CASE)
    for name in ("no_cache", "fac_1111"):
        other = frame[frame.method == name].set_index(CASE).reindex(active.index)
        for key in ("trace_hash", "initial", "discovery", "energy", "incidents"):
            if not active[key].equals(other[key]):
                raise ValueError(f"{name} changes {key}")
    seeds = set(EV["training_seeds"])
    if any(set(frame.loc[frame.method == m, "training"]) != seeds for m in LEARNED):
        raise ValueError("Missing training replicate")


def training_variation(frame):
    base = frame[frame.panel == "iid03"]
    ref = base[base.method == "info_d"].groupby("city").discovery.mean()
    rows = []
    for name in LEARNED:
        grid = base[base.method == name].groupby(["city", "training"]).discovery.mean().unstack()
        diff = grid.rsub(ref, axis=0)
        low, high = interval(diff)
        rows.append(
            dict(
                method=name,
                info_d_minus_method=diff.mean().mean(),
                low=low,
                high=high,
                between_seed_sd=grid.mean().std(),
                seeds=grid.shape[1],
            )
        )
    return pd.DataFrame(rows)


def figures(out, city, deltas):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    ordered = deltas.primary.sort_values() * 100
    left.barh(ordered.index, ordered, color=np.where(ordered >= 0, "#067866", "#aa4535"))
    left.axvline(0, color="black", lw=0.8)
    left.set_xlabel("Discovery difference (percentage points)")
    left.set_title("Info-D minus local EARS-Safe")
    for method in ["info_d", "ears_safe", "v9", "frontier"]:
        c = city[city.method == method].groupby("panel").discovery.mean()
        right.plot(
            [0, 3, 15, 30], 100 * c.loc[["perfect", "iid03", "iid15", "iid30"]], marker="o", label=method
        )
    right.legend()
    right.set(
        xlabel="Directed link loss (%)", ylabel="Weighted discovery (%)", title="Local observations only"
    )
    fig.savefig(out / "city_and_loss.pdf")
    plt.close(fig)


def export(path, rows, pilot, pin):
    out = path / "report"
    out.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(CASE + ["panel", "method", "training"])
    check(frame, pilot)
    tbl = {}
    frame["no_weight"] = (frame.weight == 0).astype(float)
    frame["below_reserve"] = (frame.min_slack < 0).astype(float)
    frame["recovered"] = (
        frame.get("recovery_ticks", pd.Series(index=frame.index, dtype=float)).notna().astype(float)
    )
    cols = (
        MEASURES
        + ["no_weight", "below_reserve"]
        + [
            k
            for k in [
                "recovery_ticks",
                "disagreement_40",
                "disagreement_80",
                "disagreement_90",
                "disagreement_120",
                "energy80",
                "energy95",
                "field_seconds",
                "builds",
                "hits",
                "candidates",
                "candidate_seconds",
                "reservation_seconds",
            ]
            if k in frame
        ]
    )
    groups = ["panel", "method"]
    # Preserve separate rows per training seed, then weight each city equally.
    separate = frame.groupby(groups + ["city", "training"])[cols].mean().reset_index()
    city = separate.groupby(groups + ["city"])[cols].mean().reset_index()
    summary = city.groupby(groups)[cols].mean().reset_index()
    failure = (
        frame.groupby(groups)
        .agg(
            episodes=("seed", "size"),
            failures=("failures", "sum"),
            incidents=("incidents", "sum"),
            exceptions=("reserve_exceptions", "sum"),
            attained_80=("time80", "count"),
            attained_95=("time95", "count"),
            zero_weight=("no_weight", "sum"),
        )
        .reset_index()
    )
    tbl.update(
        episodes=frame,
        by_seed=separate,
        city_means=city,
        summary=summary,
        counts=failure,
        factorial_effects=factorial(city).reset_index(),
    )
    blackout = frame[frame.panel == "partition"].copy()
    if "recovery_ticks" not in blackout:
        blackout["recovery_ticks"] = np.nan
    tbl["partition_recovery"] = (
        blackout.groupby("method")
        .agg(recovered_fraction=("recovered", "mean"), conditional_time=("recovery_ticks", "mean"))
        .reset_index()
    )
    if not pilot:
        deltas, tests = contrasts(city)
        tbl["city_differences"] = deltas.reset_index()
        tbl["leave_one_out"] = ((deltas.sum() - deltas) / (len(deltas) - 1)).reset_index()
        tbl["prespecified_tests"] = tests
        tbl["training_variation"] = training_variation(frame)
        figures(out, city, deltas)
    for name, data in tbl.items():
        data.to_csv(out / (name + ".csv"), index=False)
    result = dict(
        plan=pin,
        episodes=len(frame),
        cities=int(frame.city.nunique()),
        pilot=pilot,
        use="development checks only" if pilot else "interpret subject to documented prior city exposure",
        hashes={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.suffix in (".pdf", ".csv")},
    )
    put(out / "completion.json", result)
    print(result["episodes"], "verified rows", result["use"])
    return result
