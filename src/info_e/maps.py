"""Rebuild independent Info-E maps using the archived V4 rasterization and screening rules."""

import csv
from concurrent.futures import ProcessPoolExecutor

from src.v4.common import CITIES, ROOT
from src.v4.maps import geographic_audit
from src.v4.qualify import qualify

BASE = ROOT / "results/v4-energy"


def roster():
    with (ROOT / "configs/cities_info_e.csv").open() as f:
        rows = list(csv.DictReader(f))
    exclude = set(geographic_audit()) | {c["id"] for c in CITIES}
    if len(set(r["id"] for r in rows) - exclude) != len(rows):
        raise ValueError("Duplicate or known city")
    return [
        dict(
            id=r["id"],
            name=r["name"],
            lat=float(r["lat"]),
            lon=float(r["lon"]),
            split="evaluation",
            url="https://download.bbbike.org/osm/bbbike/{0}/{0}.osm.pbf".format(r["extract"]),
        )
        for r in rows
    ]


def build(c):
    try:
        index = qualify(BASE, c, True)
        print(c["id"], len(index["accepted"]), index["source"]["bytes"], flush=True)
        return index["complete"]
    except Exception as exc:
        print(c["id"], repr(exc), flush=True)
        return False


if __name__ == "__main__":
    with ProcessPoolExecutor(1) as pool:
        ok = list(pool.map(build, roster()))
    if not all(ok):
        raise SystemExit("Some extracts unavailable or incomplete. Inspect the log.")
