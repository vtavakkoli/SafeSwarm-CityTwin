"""Exploratory paired mechanism and stress comparisons on the first seed, corrected as one family."""

import argparse
from pathlib import Path

import pandas as pd

from src.info_e.bundle import provision
from src.info_e.maps import roster
from src.info_e.report import city_means, contrasts, verify
from src.info_e.study import OUTPUT, SEEDS
from src.v4.report import holm


def analyze(root):
    provision(root)
    data = pd.concat([pd.read_csv(root / (c["id"] + ".csv")) for c in roster()], ignore_index=True)
    verify(data, root)
    df = data[data.seed == SEEDS[0]]
    frames = []
    for network, control in [
        ("iid03", "d_dock"),
        ("iid03", "e_awake"),
        ("iid03", "e_standard"),
        ("iid30", "info_d"),
    ]:
        sub = df[(df.network == network) & df.method.isin([control, "info_e"])].copy()
        sub.loc[sub.method == control, "method"] = "info_d"
        table = contrasts(city_means(sub)).rename(columns={"info_d": "control_mean"}).drop(columns=["p_holm"])
        frames.append(table.assign(network=network, control=control))
    report = pd.concat(frames, ignore_index=True)
    report["p_holm_20"] = holm(report.p)
    report.to_csv(root / "exploratory.csv", index=False)
    print(report[["network", "control", "metric", "delta", "p_holm_20"]].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    analyze(parser.parse_args().out)
