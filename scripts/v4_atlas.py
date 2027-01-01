"""Offline gallery for all primary grids. Verify the link between source POIs and reachable cells."""

import argparse
import gzip
import json
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.v4.common import CITIES, DATA, MAP, atomic, canonical, read, sha
from src.v4.qualify import audit

NOTICE = """SafeSwarm-CityTwin • V4 map snapshot

© OpenStreetMap contributors. Derived database distributed under the Open Database License 1.0.
https://www.openstreetmap.org/copyright
https://opendatacommons.org/licenses/odbl/1-0/
Regional downloads via BBBike https://download.bbbike.org/osm/bbbike/ and
Geofabrik https://download.geofabrik.de/. Each manifest records source URL, resolved URL,
snapshot time, source hash, patch candidates, rejected geometries and raster hashes.

Extract in the root of the revision branch. Open results/v4/atlas.html in a browser.
Use python -m src.v4.qualify --verify --expect docs/v4/map-index.json to verify offline.

Coordinates use local azimuthal equidistant metres at the city centre in each manifest.
origin_m gives the northwest corner [east,north]. Flat indices count east, then south.
blocked includes restrictions and cells outside the largest free component.
missions holds [cell,maximum priority] pairs. Projection rows contain OSM object ID,
east and south offsets in metres, priority, assigned cell (−1 if omitted) and
projection distance in metres. Screening applies to 80×80 patches only. Alternate
resolutions are sensitivity views. These abstractions are unsuitable for navigation.
"""


def geometry_path(ids, n):
    return "".join(f"M{k % n} {k // n}h1v1h-1z" for k in ids)


def picture(grid, title):
    n = grid["n"]
    cells = grid["missions"]
    blocked = geometry_path(grid["blocked"], n)
    restricted = geometry_path(grid["restricted"], n)
    targets = "".join(
        f'<circle cx="{k % n + 0.5}" cy="{k // n + 0.5}" r="{0.42 + 0.28 * w:.2f}"/>' for k, w in cells
    )
    return (
        f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 {n} {n}">'
        f'<path fill="#50637b" d="{blocked}"/><path fill="#166e8d" d="{restricted}"/>'
        f'<g fill="#e85720" stroke="#fff" stroke-width=".08">{targets}</g></svg>'
    )


def gallery(root, index):
    pages = []
    source_ids = set()
    n = MAP["primary_grid"]
    for c in CITIES:
        cards = []
        d = root / "maps" / c["id"]
        m = read(d / "manifest.json")
        for patch in m["accepted"]:
            j = patch["patch"]
            grid = json.loads(gzip.decompress((d / f"p{j}-{n}.json.gz").read_bytes()))
            projected = {}
            for uid, _, _, w, k, dist in grid["projection"]:
                if uid in source_ids:
                    raise ValueError(f"Duplicated source POI {uid}")
                source_ids.add(uid)
                if k >= 0:
                    if dist > MAP["max_projection_m"] + 0.001:
                        raise ValueError("Invalid projection distance")
                    projected[k] = max(projected.get(k, 0), w)
            if projected != dict(grid["missions"]):
                raise ValueError("Priority merge mismatch")
            q = grid["quality"]
            name = f"{c['name']} · patch {j + 1}"
            cards.append(f"""<article>{picture(grid, name)}
            <h3>Patch {j + 1} · {q["targets"]} targets</h3>
            <p>{q["density"]:.1%} obstacle and restricted area<br>
            {q["component"]:.1%} of open cells connected<br>
            {q["omitted"]} of {q["input_pois"]} POIs beyond 40 m</p></article>""")
        pages.append(f"""<section id="{c["id"]}">
        <small>{escape(c["split"].upper())} / {m["source"]["timestamp"][:10]}</small>
        <h2>{escape(c["name"])}</h2><div class="cards">{"".join(cards)}</div>
        <p><a href="maps/{c["id"]}/manifest.json">Source manifest</a> ·
        <a href="#start">City list</a></p></section>""")
    nav = "".join(f'<a href="#{c["id"]}">{escape(c["name"])}</a>' for c in CITIES)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
    content="width=device-width, initial-scale=1"><title>CityTwin / V4 map atlas</title>
    <style>
    body{{font:16px/1.5 system-ui;color:#10243a;background:#f4f6fa;max-width:1120px;
    margin:3vw auto;padding:0 4vw}}
    h1,h2,h3,p{{margin:.4em 0}}h1{{line-height:1.13}}h2{{font-size:1.8rem}}
    section{{padding:2.5rem 0;border-top:1px solid #b8c5d0;break-inside:avoid}}
    small,a{{color:#00637b;font-weight:650}}article{{background:white;padding:1rem;border-radius:.6rem}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:1em}}
    nav{{display:flex;flex-wrap:wrap;gap:.45em 1em;margin:2em 0}}
    svg{{display:block;width:100%;background:#eef1e8}}p{{max-width:85ch}}
    </style><main id="start"><small>SAFESWARM / V4</small><h1>Urban exploration map atlas</h1>
    <p>20 test cities and 5 development cities · {len(index["rows"])} patches · {index["grids"]} grids</p>
    <p>Every panel shows a 1.6 km square with north at the top and 20 m cells.
    Orange marks reachable targets, slate marks blocked or excluded cells, blue marks restrictions and
    pale green marks reachable free space. Circle size reflects priority. Target positions are hidden
    from controllers until sensed. Each city has three disjoint patches.</p>
    <p>© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a> ·
    <a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a> · BBBike and Geofabrik extracts</p>
    <nav>{nav}</nav>{"".join(pages)}<p>{len(source_ids):,} distinct source POIs before projection and merging.
    These static grids are simulation inputs. They do not establish routes for physical robots.</p>
    </main></html>"""


def package(root, destination):
    index = audit(root)
    atomic(root / "atlas.html", gallery(root, index).encode())
    atomic(root / "map_audit.json", canonical(index) + b"\n")
    atomic(root / "MAPS.txt", NOTICE.encode())
    files = [root / name for name in ("MAPS.txt", "map_audit.json", "atlas.html")]
    for city in CITIES:
        d = root / "maps" / city["id"]
        files.append(d / "manifest.json")
        files.extend(d / name for name in sorted(read(d / "manifest.json")["hashes"]))
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as out:
        for path in files:
            out.write(path, "results/v4/" + path.relative_to(root).as_posix())
    with ZipFile(destination) as out:
        if out.testzip() is not None or len(out.namelist()) != len(files):
            raise ValueError("Corrupt output")
    print(destination, len(files), sha(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.root, args.destination)
