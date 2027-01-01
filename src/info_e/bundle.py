"""Offline provision and audit for 60 evaluation maps, using the original V4 criteria."""

import math
import zipfile

from src.v4.common import CITIES, ROOT, atomic, read, sha
from src.v4.maps import CREDIT, admissible, load_map

from .maps import BASE, roster

ARCHIVE = ROOT / "reproduction/EARS-Info-E-Maps.zip"
FILES = ["manifest.json", *(f"p{i}-80.json.gz" for i in range(3))]


def audit(root):
    cities = roster()
    if len(cities) != 20:
        raise ValueError("Expected 20 new cities")
    identities = set()
    for i, c in enumerate(cities):
        for d in CITIES + cities[:i]:
            if (
                math.hypot((c["lon"] - d["lon"]) * math.cos(math.radians(c["lat"])), c["lat"] - d["lat"])
                < 0.24
            ):
                raise ValueError("Study locations too close")
        path = root / "maps" / c["id"]
        a = read(path / "manifest.json")
        if not a["complete"] or a["city"] != c or len(a["accepted"]) != 3:
            raise ValueError("Incomplete or mismatched city")
        for patch in a["accepted"]:
            name = f"p{patch['patch']}-80.json.gz"
            if (
                name not in FILES
                or not admissible(patch["levels"]["80"])
                or sha(path / name) != a["hashes"][name]
            ):
                raise ValueError(f"Unqualified map {path / name}")
            free, weights = load_map(path / name)[:2]
            if free.shape != (80, 80) or (weights > 0).sum() != patch["levels"]["80"]["targets"]:
                raise ValueError("Raster metadata mismatch")
            identities.add((free.tobytes(), weights.tobytes()))
    if len(identities) != 60:
        raise ValueError("Repeated raster")


def pack():
    audit(BASE)
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "ATTRIBUTION.txt",
            CREDIT + "\nExtracts via BBBike. Source snapshots, dates and checksums"
            " in city manifests.\nOnly the evaluated 80 x 80 level is bundled.\n",
        )
        for c in roster():
            for name in FILES:
                key = f"maps/{c['id']}/{name}"
                z.write(BASE / key, key)
    print(sha(ARCHIVE))


def provision(root):
    if sha(ARCHIVE) != (ARCHIVE.with_suffix(".sha256")).read_text().split()[0]:
        raise ValueError("Unexpected map archive")
    with zipfile.ZipFile(ARCHIVE) as z:
        for c in roster():
            for name in FILES:
                key = f"maps/{c['id']}/{name}"
                atomic(root / key, z.read(key))
    audit(root)


if __name__ == "__main__":
    pack()
