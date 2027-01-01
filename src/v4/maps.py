"""Build fixed-extent OSM trials. Inputs and processed maps have independent hashes."""

import argparse
import gzip
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

from .common import CITIES, DATA, MAP, ROOT, atomic, canonical, digest, put, read, sha

CREDIT = "© OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright"
# Candidate order is fixed independently of agent outcomes. All tiles are disjoint.
OFFSETS = sorted(
    ((i, j) for i in range(-2, 3) for j in range(-2, 3)), key=lambda p: (p[0] ** 2 + p[1] ** 2, p[1], p[0])
)
KEYS = [
    "amenity",
    "shop",
    "tourism",
    "office",
    "railway",
    "public_transport",
    "leisure",
    "landuse",
    "natural",
    "water",
    "building",
    "access",
    "waterway",
]


def geographic_audit(extra=()):
    import unicodedata

    def norm(s):
        return "".join(ch for ch in unicodedata.normalize("NFKD", s.casefold()) if ch.isalnum())

    used = {norm(n) for n in extra}
    for path in (ROOT / "configs").glob("*protocol*.json"):
        for city in read(path).get("cities", []):
            used.update(norm(city[k].split(",")[0]) for k in ("name", "place"))
    test = [c for c in CITIES if c["split"] == "test"]
    if (
        len(test) != 20
        or len({c["id"] for c in CITIES}) != len(CITIES)
        or len({norm(c["name"]) for c in CITIES}) != len(CITIES)
    ):
        raise ValueError("Invalid or duplicate city identifiers")
    collision = [c["name"] for c in test if norm(c["name"]) in used]
    if collision:
        raise ValueError(f"Prior city exposure: {collision}")
    for i, c in enumerate(CITIES):
        for d in CITIES[:i]:
            if (
                math.hypot((c["lon"] - d["lon"]) * math.cos(math.radians(c["lat"])), c["lat"] - d["lat"])
                < 0.24
            ):
                raise ValueError("Overlapping study geography")
    return sorted(used)


def source(root, city, fetch):
    import osmium

    key = city["id"]
    raw = root / "raw" / f"{key}.osm.pbf"
    clip = root / "clips" / raw.name
    if not raw.exists() and fetch:
        import requests

        raw.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(city["url"], stream=True, timeout=(20, 180)) as res:
            res.raise_for_status()
            tmp = raw.with_suffix(".part")
            with tmp.open("wb") as out:
                for chunk in res.iter_content(2**20):
                    out.write(chunk)
            if res.headers.get("Content-Length") and tmp.stat().st_size != int(res.headers["Content-Length"]):
                raise ValueError("Short download")
            raw.with_suffix(".url").write_text(res.url)
            tmp.replace(raw)
    if not raw.exists():
        raise FileNotFoundError(raw)
    with osmium.io.Reader(str(raw)) as r:
        header = r.header()
        bounds = header.box()
        lon, lat = city["lon"], city["lat"]
        if bounds.valid() and not (
            bounds.bottom_left.lon < lon < bounds.top_right.lon
            and bounds.bottom_left.lat < lat < bounds.top_right.lat
        ):
            raise ValueError(f"Source bounds miss {key}")
        meta = {
            "url": city["url"],
            "resolved": raw.with_suffix(".url").read_text()
            if raw.with_suffix(".url").exists()
            else city["url"],
            "bytes": raw.stat().st_size,
            "raw_sha256": sha(raw),
            "bounds": str(bounds),
            "timestamp": header.get("osmosis_replication_timestamp"),
            "generator": header.get("generator"),
        }
    clip.parent.mkdir(parents=True, exist_ok=True)
    dy = 0.052
    dx = dy / math.cos(math.radians(lat))
    bbox = ",".join(str(round(x, 7)) for x in (lon - dx, lat - dy, lon + dx, lat + dy))
    tag = clip.with_suffix(".source.json")
    origin = {"source": meta["raw_sha256"], "bbox": bbox}
    if not clip.exists() or not tag.exists() or read(tag) != {**origin, "clip": sha(clip)}:
        temp = clip.with_name(key + ".tmp.osm.pbf")
        subprocess.run(
            [
                "osmium",
                "extract",
                "-s",
                "complete_ways",
                "-b",
                bbox,
                str(raw),
                "-o",
                str(temp),
                "-O",
                "--set-bounds",
            ],
            check=True,
        )
        temp.replace(clip)
        put(tag, {**origin, "clip": sha(clip)})
    return clip, meta


def features(clip, city):
    import osmium
    import pyproj
    import shapely as sh
    from src.environment.obstacles import _priority_for_row

    proj = pyproj.Transformer.from_crs(
        4326, f"+proj=aeqd +lat_0={city['lat']} +lon_0={city['lon']} +datum=WGS84 +units=m", always_xy=True
    )
    fmt = osmium.geom.WKBFactory()
    polygons, coasts, points = [], [], []
    errors = Counter()

    def project(geom):
        return sh.transform(geom, proj.transform, interleaved=False)

    fp = (
        osmium.FileProcessor(str(clip))
        .with_locations()
        .with_areas()
        .with_filter(osmium.filter.KeyFilter(*KEYS))
    )
    for obj in fp:
        t = obj.tags
        if obj.is_way():
            if t.get("natural") == "coastline":
                try:
                    coasts.append(project(sh.from_wkb(fmt.create_linestring(obj))))
                except (RuntimeError, osmium.InvalidLocationError):
                    errors["coastline"] += 1
            continue
        if not (obj.is_node() or obj.is_area()):
            continue
        building = t.get("building", "no") not in ("no", "roof", "construction")
        restricted = (
            t.get("natural") in ("water", "wetland")
            or t.get("waterway") == "riverbank"
            or "water" in t
            or t.get("landuse") in ("industrial", "railway")
            or t.get("access") == "private"
        )
        priority = _priority_for_row(t)
        if obj.is_node():
            if priority and obj.location.valid():
                points.append(
                    (*proj.transform(obj.location.lon, obj.location.lat), priority, "n" + str(obj.id))
                )
        elif building or restricted or priority:
            try:
                shape = project(sh.from_wkb(fmt.create_multipolygon(obj)))
                if not shape.is_valid:
                    shape = sh.make_valid(shape)
                if shape.is_empty:
                    errors["empty"] += 1
                    continue
                if building or restricted:
                    polygons.append((shape, 2 if restricted else 1))
                if priority:
                    pt = shape.representative_point()
                    points.append(
                        (pt.x, pt.y, priority, ("w" if obj.from_way() else "r") + str(obj.orig_id()))
                    )
            except (RuntimeError, osmium.InvalidLocationError, sh.errors.GEOSException):
                errors["polygon"] += 1
    if not polygons or not points or errors.get("coastline", 0):
        raise ValueError(f"Missing features or invalid coastline: {errors}")
    return (
        sh.STRtree([p[0] for p in polygons]),
        np.array([p[1] for p in polygons]),
        sh.STRtree(coasts),
        points,
        dict(errors),
    )


def tile(features_, offset):
    import shapely as sh

    tree, types, coasts, points, _ = features_
    side = MAP["side_m"]
    x = offset[0] * MAP["spacing_m"] - side / 2
    y = offset[1] * MAP["spacing_m"] - side / 2
    clip = sh.box(x, y, x + side, y + side)
    if len(coasts.query(clip, predicate="intersects")):
        return None
    ids = tree.query(clip.buffer(1))
    geoms = sh.buffer(tree.geometries[ids], MAP["robot_radius_m"], quad_segs=2)
    shapes = sorted(zip(geoms, types[ids].tolist(), strict=True), key=lambda p: p[1])
    targets = [
        (px - x, y + side - py, w, uid)
        for px, py, w, uid in points
        if x <= px < x + side and y < py <= y + side
    ]
    return (x, y + side, shapes, targets)


def raster(tile_, n):
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from scipy.spatial import cKDTree

    x, y, shapes, targets = tile_
    step = MAP["side_m"] / n
    # Subcell area coverage avoids reducing a polygon to one point.
    scale = 4
    if not shapes:
        return None, {"error": "no coverage"}
    labels = rasterize(
        shapes,
        out_shape=(n * scale, n * scale),
        transform=from_origin(x, y, step / scale, step / scale),
        dtype="uint8",
    )

    def fraction(a):
        return a.reshape(n, scale, n, scale).mean(axis=(1, 3))

    mask = fraction(labels > 0) >= 0.50
    restricted = mask & (fraction(labels == 2) >= 0.25)
    component, count = ndimage.label(~mask)
    if not count:
        return None, {"error": "no free cell"}
    free = component == (np.bincount(component.ravel())[1:].argmax() + 1)
    tree = cKDTree((np.argwhere(free) + 0.5) * step)
    mission = {}
    moves = []
    if targets:
        dist, idx = tree.query([(py, px) for px, py, _, _ in targets])
        cells = np.flatnonzero(free)[idx]
        for (px, py, w, uid), d, cell in zip(targets, dist, cells, strict=True):
            c = int(cell) if d <= MAP["max_projection_m"] else -1
            moves.append([uid, round(px, 2), round(py, 2), w, c, round(float(d), 3)])
            if c >= 0:
                mission[c] = max(mission.get(c, 0), w)
    quality = {
        "grid": n,
        "step_m": step,
        "targets": len(mission),
        "input_pois": len(targets),
        "omitted": sum(m[4] < 0 for m in moves),
        "density": float(mask.mean()),
        "component": float(free.sum() / (~mask).sum()),
        "obstacles": int((mask & ~restricted).sum()),
        "restricted": int(restricted.sum()),
        "outside_component": int((~mask & ~free).sum()),
    }
    if not mission:
        return None, quality
    return {
        "n": n,
        "origin_m": [x, y],
        "blocked": np.flatnonzero(~free).tolist(),
        "restricted": np.flatnonzero(restricted).tolist(),
        "missions": sorted(mission.items()),
        "projection": moves,
        "quality": quality,
    }, quality


def admissible(q):
    return (
        "error" not in q
        and q["targets"] >= MAP["min_targets"]
        and MAP["min_density"] <= q["density"] <= MAP["max_density"]
        and q["component"] >= MAP["min_open_component"]
        and q["obstacles"] > 0
    )


def load_map(path):
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    n = data["n"]
    free = np.ones(n * n, bool)
    free[data["blocked"]] = False
    priority = np.zeros(n * n, np.float32)
    for k, w in data["missions"]:
        priority[k] = w
    if (
        not np.any(priority)
        or np.any(priority[~free])
        or not np.isfinite(priority).all()
        or ndimage.label(free.reshape(n, n))[1] != 1
    ):
        raise ValueError("Invalid or unreachable map")
    return free.reshape(n, n), priority.reshape(n, n)


def compressed(path, data):
    atomic(path, gzip.compress(canonical(data), compresslevel=6, mtime=0))


def build(root, city, fetch=False):
    key = city["id"]
    directory = root / "maps" / key
    index = directory / "manifest.json"
    clip, meta = source(root, city, fetch)
    signature = digest([city, MAP, meta, sha(__file__), sha(ROOT / "src/environment/obstacles.py")])
    if index.exists() and read(index)["signature"] == signature:
        data = read(index)
        if all((directory / k).exists() and sha(directory / k) == v for k, v in data["hashes"].items()):
            return data
    print("Reading", key, flush=True)
    feats = features(clip, city)
    info = {
        "city": city,
        "source": meta,
        "signature": signature,
        "attribution": CREDIT,
        "map_spec": MAP,
        "feature_errors": feats[-1],
        "candidates": [],
        "accepted": [],
        "hashes": {},
    }
    n = MAP["primary_grid"]
    for off in OFFSETS:
        value = tile(feats, off)
        if value is None:
            info["candidates"].append({"offset": off, "rejected": "coastline"})
            continue
        grid, q = raster(value, n)
        info["candidates"].append({"offset": off, **q})
        if grid is None or not admissible(q):
            continue
        patch = len(info["accepted"])
        record = {"offset": off, "patch": patch, "levels": {}}
        for size in MAP["resolutions"]:
            g, qual = (grid, q) if size == n else raster(value, size)
            record["levels"][str(size)] = qual
            if g is None:
                continue
            name = f"p{patch}-{size}.json.gz"
            compressed(directory / name, g)
            info["hashes"][name] = sha(directory / name)
            load_map(directory / name)
        info["accepted"].append(record)
        if len(info["accepted"]) == MAP["patches"]:
            break
    info["complete"] = len(info["accepted"]) == MAP["patches"]
    put(index, info)
    return info


def verify(root, split=None):
    seen = set()
    out = []
    geographic_audit()
    for c in CITIES:
        if split and c["split"] != split:
            continue
        path = root / "maps" / c["id"]
        m = read(path / "manifest.json")
        if (
            m["city"] != c
            or m["map_spec"] != MAP
            or not m["complete"]
            or len(m["accepted"]) != MAP["patches"]
        ):
            raise ValueError(f"Missing or incompatible maps for {c['name']}")
        for name, h in m["hashes"].items():
            if sha(path / name) != h:
                raise ValueError(f"Map hash mismatch: {path / name}")
        for j, r in enumerate(m["accepted"]):
            n = MAP["primary_grid"]
            name = f"p{j}-{n}.json.gz"
            if r["patch"] != j or not admissible(r["levels"][str(n)]) or name not in m["hashes"]:
                raise ValueError("Invalid primary patch")
            free, p = load_map(path / name)
            sig = digest([np.flatnonzero(~free).tolist(), np.flatnonzero(p).tolist()])
            if sig in seen:
                raise ValueError("Duplicate geographic instance")
            seen.add(sig)
            out.append((c["id"], j, path / name))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing source PBFs")
    parser.add_argument("--verify", action="store_true", help="Check saved maps offline")
    parser.add_argument("--city", choices=[c["id"] for c in CITIES], action="append")
    args = parser.parse_args()
    geographic_audit()
    if args.verify:
        print("Verified", len(verify(args.root)), "primary map patches")
        return
    failed = []
    for c in CITIES:
        if args.city and c["id"] not in args.city:
            continue
        try:
            meta = build(args.root, c, args.fetch)
            print(c["id"], len(meta["accepted"]), "qualified patches", flush=True)
            if not meta["complete"]:
                failed.append(c["id"])
        except Exception as e:
            print("FAILED", c["id"], repr(e), flush=True)
            failed.append(c["id"])
    if failed:
        raise SystemExit(f"Unqualified cities: {failed}")
    if not args.city:
        verify(args.root)


if __name__ == "__main__":
    main()
