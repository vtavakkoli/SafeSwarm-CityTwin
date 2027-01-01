# Running and checking the V4 benchmark on GitHub Actions

The release [v4.0.0](https://doi.org/10.5281/zenodo.25870339) contains the controller, study definition, models and maps. The V4 branch adds distributed execution. The software DOI identifies the released inputs. Cite the workflow run and commit separately for results.

## Three parallel workflows

| Workflow | Independent jobs | Acceptance check |
|---|---:|---|
| [Repository tests](../../.github/workflows/v4-tests.yml) | 6 | Each pytest module belongs to one suite. The final job checks all six JUnit files for failures, errors, skipped and duplicate tests. |
| [Study](https://github.com/vtavakkoli/SafeSwarm-CityTwin/actions/runs/53160325899) | 120 | Every episode must belong to its assigned group and match the frozen plan. All 600 matched blocks must be complete before analysis. |
| [Development diagnostics](https://github.com/vtavakkoli/SafeSwarm-CityTwin/actions/runs/53160717108) | 36 | All 72 scale measurements and 1,404 sensitivity episodes must be present. No development outcomes enter the city-level inference. |

Use the `revision/ieee-access-v4` branch. Changes to tests, numerical source or runner scripts start the test suites. A push changing only the run identifier in `reproduction/run-v4.txt` requests a new benchmark. The separate `reproduction/run-diagnostics.txt` starts the diagnostic suite. The workflows also support manual dispatch when present on the default branch. For a transient failure use **Re-run failed jobs** in the existing run to reuse successful parts. Each retry replaces its own named artifact. Never mix jobs from different runs. Keep results from the first complete run, including unfavorable effects.

### Study design

Each study job covers one city, one of three patches and one of two starting areas. It runs five environmental seeds with 178 episodes per seed. The worker validates the released plan, uses one process per allocated CPU and one thread per numerical library, then exports compressed checksummed records. Its output is accepted only after it has been read back. There are up to 40 concurrent jobs, subject to runner availability.

The reference plan SHA-256 is `6334c05bbc5ccea9d88475d9940c636eaf4d87273b0034f24a4698cf3c3b76bc`. The [plan artifact](https://github.com/vtavakkoli/SafeSwarm-CityTwin/actions/runs/53160325899/artifacts/18410605062) was uploaded before the test jobs. The city exclusion list is based on the published repository. Unpublished use of these cities cannot be ruled out. Once this evaluation has run, the same maps can support replication but no longer qualify as unseen for further tuning.

### Results and independent check

Download `v4-results` and `v4-evidence` from the study run. The former contains report tables, the figure, plan, shard hashes and an archive checksum. The latter contains the complete report with per-episode data and 120 compressed files of raw records. The diagnostics workflow produces `v4-diagnostics` and the test workflow produces `v4-tests`. The final artifacts have a requested 60-day retention. Store a durable copy before expiry.

```bash
gh run download 53160325899 --name v4-results --dir check
gh run download 53160325899 --name v4-evidence --dir check
gh run download 53160717108 --name v4-diagnostics --dir check/diagnostics
(cd check && sha256sum --check evidence.sha256)
python -m scripts.v4_recheck check/evidence.tar.gz
```

Run the check with the pinned Python dependencies, from a checkout including `scripts/v4_recheck.py`. It compares raw records and the CSV and reconstructs the six contrasts. Its separate sign-flip calculation joins two sets of 1,024 signed sums to count all 1,048,576 assignments. The five secondary tests use Holm correction. All other contrasts are descriptive. Treat latency and memory as observations on shared runner hardware. The runtime interlock, known map geometry and idealized sensors limit deployment claims.

### Energy arithmetic

The frozen report averages per-robot energy rates for each controller within a city before subtracting those means. Use that order to reproduce the original sign counts. The recheck also computes two diagnostic p-values. One uses the paired differences first. The other sums exact 0.005-unit increments, which are valid for the noiseless 80 × 80 primary panel. A few nearly tied sign assignments can fall on opposite sides of the numerical cutoff. Preserve the planned estimate and report any impact on the adjusted decision.
