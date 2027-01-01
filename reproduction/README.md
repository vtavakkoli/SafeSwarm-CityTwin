# Reproduce SafeSwarm-CityTwin V4 on one CPU node

Use the repository root at tag `v4.0.0` or the matching V4 revision. Use Docker Engine with Compose v2 or later on Linux x86-64. The image build requires internet access. Simulation containers run without network access. The older `docker-compose.yaml` remains a separate experiment.

## Check the inputs and replay development validation

```bash
(cd reproduction && sha256sum --check SHA256SUMS)
docker compose -f compose.v4.yaml build experiment
docker compose -f compose.v4.yaml run --rm experiment count
docker compose -f compose.v4.yaml run --rm experiment test
docker compose -f compose.v4.yaml run --rm experiment validate
```

The runner verifies both ZIP hashes against the image, restores maps and models to a clean output directory, checks the map index and compares 240 development episodes against the published traces and outcomes. Open `results/v4/atlas.html` to inspect the maps. A failed comparison needs investigation, including CPU or library differences. Do not substitute reference output for a failed replay.

## Launch all 106,800 episodes

Check unpublished city exposure using the [protocol](../docs/v4/README.md) before first use. Freeze records only the exclusions available to the software. To add private prior cities, create a UTF-8 list with one name per line outside the checkout, then run this once before the full command.

```bash
docker compose -f compose.v4.yaml run --rm -v "$HOME/prior-cities.txt:/prior.txt:ro" experiment freeze --prior /prior.txt
```

If no supplementary list is needed, the full command freezes the plan automatically. The following command executes the study and generates its report.

```bash
docker compose -f compose.v4.yaml run --rm --build experiment
```

For a long job, build once and keep that image. Resume with `docker compose -f compose.v4.yaml run --rm experiment`. The output is stored on the host under `results/v4`. Set `export V4_OUTPUT=/absolute/path/on/local/disk` before the first command to choose another directory. Use the same image and output on resume. A plan mismatch, changed model or corrupt journal stops execution. Preserve `study/plan.json` and `study/episodes.sqlite` together. The journal stores completed episodes incrementally. A stopped worker may repeat an uncommitted episode. For interactive monitoring, the process prints progress every 25 completed episodes.

The runner uses all available logical CPUs up to the process affinity, integer CPU quota and any Slurm task allocation. One simulation runs per worker with numerical thread pools limited to one. A single parent writes the SQLite journal. Use one Compose service instance per output directory and local storage with locking. Do not scale container replicas against the same directory. Check memory on large hosts, especially when each process loads PyTorch. Use `WORKERS=16 docker compose -f compose.v4.yaml run --rm experiment` to cap the pool. CPU allocation on Docker Desktop depends on the resources assigned to its virtual machine.

## Optional staged execution

```bash
docker compose -f compose.v4.yaml run --rm experiment freeze
docker compose -f compose.v4.yaml run --rm experiment run --limit 0
docker compose -f compose.v4.yaml run --rm experiment run --limit 500
docker compose -f compose.v4.yaml run --rm experiment run
docker compose -f compose.v4.yaml run --rm experiment report
```

The zero limit checks the plan and journal without evaluating any new case. A positive limit permits that many additional test episodes. The report requires all episodes. To train new policies or build new maps in a separate directory, follow the [native instructions](../docs/v4/README.md). The release runner always enforces the published inputs.

## Data and citation

- `SafeSwarm-V4-OSM-Maps.zip` contains 75 patches from 25 cities at four resolutions, an offline atlas and provenance. The [map index](../docs/v4/map-index.json) and [roster](../configs/cities_v4.json) identify source data from [BBBike](https://download.bbbike.org/osm/bbbike/) and [Geofabrik](https://download.geofabrik.de/). Map database © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- `SafeSwarm-V4-Models-and-Validation.zip` contains 15 training outputs, validation evidence and pilot checks from [the experimental source revision](https://github.com/vtavakkoli/SafeSwarm-CityTwin/commit/f53a86e768af9eab34efcce1ec200fce25d29c87). Only the models and reference CSV are used during reproduction. No held-out results are included.
- Cite the software using [CITATION.cff](../CITATION.cff), the exact tag and the study plan hash. The archived software version has DOI [10.5281/zenodo.25870339](https://doi.org/10.5281/zenodo.25870339). The [concept DOI](https://doi.org/10.5281/zenodo.25870338) represents all versions. Cite the version DOI when reporting results with this release.
