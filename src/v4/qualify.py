"""Second search pass for sparse or disconnected cities, without changing screening thresholds."""

import argparse
from pathlib import Path

import numpy as np

from .common import CITIES, DATA, MAP, digest, put, read, sha
from .maps import (
    admissible,
    build,
    compressed,
    features,
    geographic_audit,
    load_map,
    raster,
    source,
    tile,
    verify,
)


def extra_offsets():
    # Keep the whole tile inside the clipped area. At most 4,625 + 800 m from its centre.
    return sorted(
        ((i / 2, j / 2) for i in range(-5, 6) for j in range(-5, 6) if i % 2 or j % 2),
        key=lambda p: (p[0] ** 2 + p[1] ** 2, p[1], p[0]),
    )


def separate(x, y):
    return max(abs(a - b) for a, b in zip(x, y, strict=True)) * MAP["spacing_m"] >= MAP["side_m"]


def qualify(root, c, fetch=False):
    m = build(root, c, fetch)
    if m["complete"]:
        return m
    path = root / "maps" / c["id"]
    feats = features(source(root, c, False)[0], c)
    m["second_pass"] = sha(__file__)
    for off in extra_offsets():
        if not all(separate(off, p["offset"]) for p in m["accepted"]):
            continue
        t = tile(feats, off)
        if t is None:
            m["candidates"].append({"offset": off, "rejected": "coastline"})
            continue
        patch = len(m["accepted"])
        grid, q = raster(t, MAP["primary_grid"])
        m["candidates"].append({"offset": off, **q})
        if grid is None or not admissible(q):
            continue
        entry = {"offset": off, "patch": patch, "levels": {}}
        for size in MAP["resolutions"]:
            data, qual = (grid, q) if size == MAP["primary_grid"] else raster(t, size)
            entry["levels"][str(size)] = qual
            if data is not None:
                name = f"p{patch}-{size}.json.gz"
                compressed(path / name, data)
                m["hashes"][name] = sha(path / name)
                load_map(path / name)
        m["accepted"].append(entry)
        if len(m["accepted"]) == MAP["patches"]:
            m["complete"] = True
            break
    put(path / "manifest.json", m)
    return m


def audit(root):
    """Check all levels, distinct patches, footprint source IDs and raw snapshot identities."""
    verify(root)
    rows = []
    seen = set()
    for c in CITIES:
        d = root / "maps" / c["id"]
        m = read(d / "manifest.json")
        offsets = []
        for p in m["accepted"]:
            if not all(separate(p["offset"], old) for old in offsets):
                raise ValueError(f"Overlap in {d}")
            offsets.append(p["offset"])
            for n in MAP["resolutions"]:
                name = f"p{p['patch']}-{n}.json.gz"
                f, w = load_map(d / name)
                q = p["levels"][str(n)]
                if (
                    f.shape != (n, n)
                    or name not in m["hashes"]
                    or int((~f).sum()) != sum(q[k] for k in ("restricted", "obstacles", "outside_component"))
                    or int((w > 0).sum()) != q["targets"]
                    or (w < 0).any()
                    or (w > 1).any()
                ):
                    raise ValueError(f"Map statistics mismatch {d / name}")
                key = digest([n, np.flatnonzero(~f).tolist(), np.flatnonzero(w).tolist()])
                if key in seen:
                    raise ValueError(f"Duplicate grid {d / name}")
                seen.add(key)
            rows.append(
                dict(
                    city=c["id"],
                    split=c["split"],
                    patch=p["patch"],
                    offset=p["offset"],
                    **p["levels"][str(MAP["primary_grid"])],
                )
            )
    return dict(
        manifests={c["id"]: sha(root / "maps" / c["id"] / "manifest.json") for c in CITIES},
        rows=rows,
        grids=len(seen),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--city", choices=[c["id"] for c in CITIES], action="append")
    parser.add_argument("--expect", type=Path, help="Released snapshot index to compare")
    args = parser.parse_args()
    geographic_audit()
    if not args.verify:
        for c in CITIES:
            if args.city and c["id"] not in args.city:
                continue
            m = qualify(args.root, c, args.fetch)
            print(c["id"], len(m["accepted"]), "qualified patches", flush=True)
            if not m["complete"]:
                raise ValueError(c["id"])
        if args.city:
            return
    record = audit(args.root)
    if args.expect and read(args.expect) != record:
        raise ValueError("Snapshot differs from expected index")
    put(args.root / "map_audit.json", record)
    print("Verified", len(record["rows"]), "patches and", record["grids"], "grids", digest(record))


if __name__ == "__main__":
    main()
