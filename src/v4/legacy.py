"""Read-only incident reconciliation of a legacy eight-city or validation export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DATA, put, sha


def reconcile(path, output):
    frame = pd.read_csv(path)
    cols = [
        "collision_count",
        "restricted_zone_entries",
        "battery_failures",
        "actual_safety_incidents",
        "steps",
        "agents",
        "operational_score",
    ]
    if not set(cols + ["strategy", "city"]).issubset(frame) or frame.empty:
        raise ValueError("Missing historical evidence columns")
    if (
        not np.isfinite(frame[cols]).all().all()
        or (frame[cols] < 0).any().any()
        or (frame[["steps", "agents"]] == 0).any().any()
    ):
        raise ValueError("Malformed historical measurements")
    physical = frame.collision_count + frame.restricted_zone_entries
    corrected = physical + frame.battery_failures
    if not ((frame.actual_safety_incidents == physical) | (frame.actual_safety_incidents == corrected)).all():
        raise ValueError("Inconsistent historical incident definition")
    duration = frame.steps * frame.agents
    # Change only Eq. 1's incident term. Never rewrite a reported result.
    frame["incidents_including_battery"] = corrected
    frame["delta_J"] = 0.20 * (
        (frame.actual_safety_incidents / duration).clip(upper=1) - (corrected / duration).clip(upper=1)
    )
    frame["reconciled_J"] = frame.operational_score + frame.delta_J
    grouping = [k for k in ["panel", "city", "strategy", "agents", "dropout"] if k in frame]
    report = (
        frame.groupby(grouping)
        .agg(
            rows=("delta_J", "size"),
            failures=("battery_failures", "sum"),
            corrected_incidents=("incidents_including_battery", "sum"),
            mean_delta_J=("delta_J", "mean"),
            reconciled_J=("reconciled_J", "mean"),
        )
        .reset_index()
    )
    output.mkdir(exist_ok=True, parents=True)
    file = output / "historical_incidents.csv"
    meta = output / "historical_incidents.json"
    if path.resolve() in (file.resolve(), meta.resolve()):
        raise ValueError("Refusing to overwrite input")
    report.to_csv(file, index=False)
    result = dict(
        source=path.name,
        sha256=sha(path),
        rows=len(frame),
        changed=int((frame.delta_J != 0).sum()),
        failures=int(frame.battery_failures.sum()),
        export=sha(file),
    )
    put(meta, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("--out", type=Path, default=DATA / "legacy")
    args = p.parse_args()
    print(reconcile(args.episodes, args.out))
