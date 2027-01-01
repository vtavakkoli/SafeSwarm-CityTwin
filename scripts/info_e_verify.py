"""Recompute published summaries from archived trials or verify a fresh simulation against them."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from scripts.info_e_controls import extended
from scripts.info_e_sensitivity import analyze
from src.info_e.maps import roster
from src.info_e.report import KEY, report
from src.v4.common import ROOT, sha

BUNDLE = ROOT / "reproduction/EARS-Info-E-Evidence.zip"
PRIMARY = [c["id"] + ".csv" for c in roster()]
TRIALS = PRIMARY + ["extra_controls.csv"]
SUMMARY = [
    "effects.csv",
    "means.csv",
    "primary_by_city.csv",
    "exploratory.csv",
    "extended.csv",
    "extended_by_city.csv",
]


def compare(raw, source):
    a = raw.set_index(KEY).sort_index().drop(columns="seconds")
    b = source.set_index(KEY).sort_index().drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    return len(a)


def check(run=None, ci=None):
    if sha(BUNDLE) != BUNDLE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Evidence checksum mismatch")
    with TemporaryDirectory() as work, ZipFile(BUNDLE) as z:
        folder = Path(work)
        for name in TRIALS:
            (folder / name).write_bytes(z.read(name))
        report(folder)
        analyze(folder)
        extended(folder, 1, True)
        for name in SUMMARY:
            pd.testing.assert_frame_equal(
                pd.read_csv(folder / name), pd.read_csv(z.open(name)), check_exact=True
            )
        print("All six archived summary tables reproduced.")
        if run:
            count = sum(compare(pd.read_csv(folder / name), pd.read_csv(run / name)) for name in TRIALS)
            print(count, "fresh runs matched the archive on every non-timing column.")
        if ci:
            with ZipFile(ci) as remote:
                count = sum(
                    compare(pd.read_csv(folder / name), pd.read_csv(remote.open(name))) for name in PRIMARY
                )
            print(count, "GitHub trials matched the archive on every non-timing column.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Directory from a complete local replication")
    parser.add_argument("--ci", type=Path, help="GitHub Actions EARS-Info-E-evidence artifact zip")
    opts = parser.parse_args()
    check(opts.run, opts.ci)
