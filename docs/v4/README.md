# SafeSwarm-CityTwin V4

**Access-2026-55641 · Experimental implementation and reproducibility protocol**

V4 tests **EARS-Info-D (v10)** in a new simulation. The historical [preprint](https://arxiv.org/abs/2610.38040)
evaluates v9 in a different simulator. Keep both names, protocols and results separate. The V4 estimand is
the difference in fixed-horizon weighted discovery between Info-D and the local-view EARS-Safe control.
Generalization concerns the selected map patches in 20 cities. Claims of universal superiority, certified
safety, real-world energy savings or deployment readiness would exceed this design.

For the packaged study use the [parallel Docker Compose runner](../../reproduction/README.md). The instructions below cover native execution.

## 1. Prepare an isolated Linux environment

Start in the root of this revision. The offline bundle contains processed grids. It is not necessary to
download raw PBFs to use it. The training code runs on CPU with one numerical thread per process.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python -m pip install -r docs/v4/requirements-tested.txt 'pytest>=8,<9'
unzip reproduction/SafeSwarm-V4-OSM-Maps.zip
bash scripts/v4_run.sh verify
python -m pytest -q tests/test_v4_runtime.py tests/test_v4_study.py
python -m src.v4.study count
```

The version file pins direct dependencies from the development run. For a different compatible PyTorch
build use `requirements-v4.txt` and retrain into a new results directory. To run historical tests too,
install `requirements-dev.txt`. A separate virtual environment outside the Git working tree is also fine.

The [snapshot index](map-index.json) contains 25 manifest hashes and the 75 primary patch records.
The bundle includes an offline atlas at `results/v4/atlas.html`. Run verification after transfer.
Archive SHA-256 is `22f49267151aa31cf708120b7ed58cf872862442c1b265a84cd408ff17d0e7a3`.
Map database © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Downloads came from [BBBike](https://download.bbbike.org/osm/bbbike/) and
[Geofabrik](https://download.geofabrik.de/). See [OSM attribution](https://www.openstreetmap.org/copyright).
Code and data have separate licenses.

### Rebuild from source if needed

Install the native `osmium` executable (tested with osmium-tool 1.18) as well as the Python package.
Reserve several GB for regional PBFs and use a node with ample RAM. Build serially, especially for Brazil.

```bash
export ROOT_V4=results/v4-new
bash scripts/v4_run.sh maps
python -m src.v4.qualify --root "$ROOT_V4" --verify
python -m scripts.v4_atlas --root "$ROOT_V4" new-maps.zip
```

A fresh source may have different dates and geometry. Give it a new study identity. The strict
`verify` shell command compares against the December snapshot and will reject changed data.
After failed downloads rerun the builder. A failing city stops the build. Missing maps never trigger
random fallback data. The [city roster](../../configs/cities_v4.json) provides all coordinates and URLs.

## 2. Run the protocol

The default root is `results/v4`. Set `ROOT_V4` consistently to change it. After adding a bundle use its
corresponding root. The following stages are independent of historical checkpoints and results.

```bash
export WORKERS=4
bash scripts/v4_run.sh pilot
bash scripts/v4_run.sh diagnostics --quick
bash scripts/v4_run.sh train
bash scripts/v4_run.sh validate
bash scripts/v4_run.sh diagnostics
```

The pilot trains 15 short actors for 128 steps each and checks a full 178-run Amsterdam block.
It has its own model tree, journal and output. Completed model identities are checked on reuse.
Full training uses 65,536 environment ticks per seed. Unfinished training restarts that seed from scratch.
An evaluation interrupted after a committed row resumes at the first missing trial. Avoid concurrent
trainers writing the same seed. The validation command uses the selected models for 240 descriptive
episodes on Amsterdam and Prague. These cities participated in model selection. No inference uses them.

If supplied with the full checkpoints, unzip the checkpoint archive in the project root and run
`bash scripts/v4_run.sh validate` in the matching environment. The full training command will validate and
reuse completed seeds. Avoid unpacking over an active study. Short checkpoints cannot satisfy full preflight.

### Freeze before inspecting test outcomes

Cross-check author-held logs, older notebooks, unpublished pilots and alternate spellings of city names.
The repository audit excludes earlier protocol names. It cannot certify the history of private experiments.
An optional UTF-8 file lists additional exposed cities, one name per line. An overlap fails preflight.
If a collision is found, document a new roster and map snapshot before evaluating. Never substitute after
reading outcomes. Preserve the plan externally with a dated record before making confirmatory claims.

```bash
bash scripts/v4_run.sh freeze
# Alternatively, on a fresh root use the following command in place of the previous line.
# bash scripts/v4_run.sh freeze --prior prior-cities.txt
bash scripts/v4_run.sh run --limit 500
bash scripts/v4_run.sh run
bash scripts/v4_run.sh report
```

Freeze records the protocol, source and model hashes, city manifests, direct analysis dependencies, platform
and numerical thread settings. The parent process owns SQLite writes and holds an exclusive advisory lock.
Use one node, local storage with POSIX file locking and a bounded worker count. On Slurm select CPUs with
`--cpus-per-task` and set `WORKERS` to fit available RAM. Archive the whole root after processes close.
A shared journal across simultaneous nodes is unsupported. Checksums detect accidental modification.
They are not a substitute for an externally timestamped plan or independent archival custody.

## 3. Geographic design

| Role | Cities |
|---|---|
| Train | Vienna, London, Berlin |
| Validation | Amsterdam, Prague |
| Held out in V4 | Munich, Athens, Budapest, Edinburgh, Marseille, Boston, Seattle, Toronto, Montreal, Singapore, Seoul, Hong Kong, Taipei, Osaka, Dubai, Istanbul, Cairo, Cape Town, Buenos Aires, São Paulo |
| Historical development only | San Francisco, Paris, Barcelona, Rome, New York (Manhattan), Chicago, Tokyo, Melbourne |
| Also excluded | Zurich, Madrid, Lisbon, Stockholm, Helsinki, Copenhagen |

The public pilot already contains Zurich, Madrid, Lisbon and Helsinki. The exclusion set also covers
the other cities reserved by earlier protocols. A city name denotes an extract centred at the published
coordinate. Patches can span municipal boundaries. This is a geographically diverse, purposively
selected sample conditional on OSM coverage and grid connectivity. It is not a random sample of cities.
The same NE and SW start categories recur across splits. The city geometries and evaluation seeds differ.

Each snapshot uses three non-overlapping 1,600 m squares per city. The first search orders a 5×5 grid by
distance from the city centre, then northing and easting. When fewer than three tiles pass, a second
deterministic search uses half-spacing offsets and skips any overlap. This extension was added during
map construction when Athens produced two qualifying tiles. São Paulo also needed it. Neither search uses
policy outcomes. Retain the rejected candidates in each manifest. Each 80×80 primary tile requires at
least 30 merged targets, at least one obstacle, 5–60% masked area and ≥90% of open cells in one connected
four-neighbour component. The 60 held-out tiles have 41–830 reachable targets, 8.23–56.02% masked area
and at least 90.10% connectivity. Each city has three patches at 40, 80, 160 and 320 cells per side.

The local azimuthal equidistant projection uses metres. Polygons include buildings, water and restricted
areas. A 0.45 m buffer precedes 4× supersampling. A cell is blocked at 50% combined occupancy. Restricted
labels require at least 25% restricted coverage within a blocked cell. Coastline intersections are rejected.
Only the largest connected open component is retained. The priority mapping reuses
`src/environment/obstacles.py`. Candidate POIs are projected to a retained cell centre up to 40 m away,
merged by maximum priority and otherwise recorded as omitted. There are 30,500 distinct pre-merge source
IDs across the 75 primary patches and 15 polygon processing errors across the source clips. Errors,
omissions, projection distances and target collisions must remain visible in sensitivity reporting.
Several alternate resolutions are much sparser. Connectivity after removing small components does not prove
that a physical robot can traverse a cell. Thin walls and narrow gaps may be lost.

## 4. Experiment matrix

Each of 20 cities contributes 3 patches × 2 start districts × 5 environmental seeds. The 600 cases form
20 geographic units. A block has 178 rollouts. Only full blocks count toward the report.

| Panel | Per case | Total |
|---|---:|---:|
| Six fixed-time communication settings plus mission-stop, each with five deterministic controllers and three learners × five training seeds | 140 | 84,000 |
| Four binary factors, all combinations | 16 | 9,600 |
| Local only, priority off, cache off and ideal sharing | 4 | 2,400 |
| Delays of 3, 5 and 10 ticks for the primary pair, with 1 tick already in iid03 | 6 | 3,600 |
| Sensor and energy noise, shuffled target locations for the primary pair | 4 | 2,400 |
| Additional teams of 4, 16 and 32 for the primary pair | 6 | 3,600 |
| Ideal sharing in the 30% and partition settings | 2 | 1,200 |
| **Complete** | **178** | **106,800** |

Use `study/report/episodes.csv` for the underlying data. The report exports city, training-seed, factorial
and leave-one-out tables, incident and attainment counts, bootstrap intervals and a city/loss figure.
The threshold-specific energy means are conditional on attainment. Pair them with censoring rates and capped
times, treating failures as non-attainment if the threshold was not reached. A zero denominator for
energy per discovered weight is missing and counted separately. Energy units are simulated.

See the [reviewer matrix and methods](reviewers.md) for precise scope and interpretation.
