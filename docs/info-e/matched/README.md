# EARS-Info-E against eight competing implementations

**Info-E ranked first by mean weighted discovery, visited area, sensed area and energy per unit of
discovered weight under both return policies. IPPO consumed the least total energy.** No single method
led all five outcomes. In the 80 paired tests against Info-E, 69 favored Info-E, seven favored a
competitor on total energy, and four were inconclusive after Holm correction. This count summarizes
correlated tests and is not an overall performance score.

| Outcome | Competitors significantly outperformed with original rules | With common return trigger and docking |
|---|---:|---:|
| Weighted discovery | 7 of 8 | 8 of 8 |
| Visited area | 7 of 8 | 8 of 8 |
| Sensed area | 8 of 8 | 8 of 8 |
| Total team energy | 5 of 8 | 2 of 8 |
| Energy per unit of discovered weight | 8 of 8 | 8 of 8 |

## Original controller rules

Each method keeps its own behavior in the same V4 world. Info-E uses its early-return rule and
voluntary parking. Each rival uses its archived V4 implementation. This comparison includes the
benefit of the earlier docking option.

| Controller | Discovery | Visited | Sensed | Energy | Energy per weight | Robots away at end |
|---|---:|---:|---:|---:|---:|---:|
| EARS-Info-E | 36.70% | 18.29% | 39.46% | 646.83 | 16.76 | 0.00% |
| EARS-Info-D | 36.03% | 17.67% | 38.45% | 661.86 | 17.47 | 0.02% |
| EARS-Info v9 | 34.16% | 17.74% | 36.73% | 655.84 | 18.31 | 2.52% |
| Frontier | 31.58% | 16.94% | 31.02% | 662.18 | 19.45 | 2.10% |
| EARS-Safe | 27.97% | 18.10% | 30.03% | 661.84 | 22.31 | 0.27% |
| AntSwarm | 27.87% | 17.79% | 29.66% | 661.40 | 22.43 | 0.50% |
| QMIX | 22.64% | 11.88% | 24.13% | 536.60 | 22.76 | 46.15% |
| IPPO | 14.08% | 7.47% | 15.36% | 406.92 | 28.32 | 70.50% |
| MAPPO | 13.50% | 7.05% | 14.12% | 515.38 | 37.26 | 50.32% |

Info-E exceeded Info-D by 0.668 percentage points in discovery, with a higher mean in 16 cities.
The unadjusted p-value was 0.01546. In the earlier five-test study the adjusted p-value was also
0.01546. The larger family here gives **0.06182**. The visited-area lead over EARS-Safe was
0.192 percentage points (adjusted p = 0.08176). Both differences remain uncertain under the larger
correction. IPPO, MAPPO and QMIX each consumed significantly less total energy than Info-E.

## Common return trigger and docking

All methods initiate return when the graph-based battery slack reaches 20 units or remaining time
falls to the distance home plus three ticks. A rival that has already started returning can do so
earlier. The wrapper directs each rival along a legal shortest path using the first minimum in the
action order. Info-E keeps its sensing-based tie breaker between equally short moves. All methods
can park at a base after a paid step. This controls the return trigger and docking opportunity while
retaining a difference in route selection. These are modified baseline runs.

| Controller | Discovery | Visited | Sensed | Energy | Energy per weight | Robots away at end |
|---|---:|---:|---:|---:|---:|---:|
| EARS-Info-E | 36.70% | 18.29% | 39.46% | 646.83 | 16.76 | 0.00% |
| EARS-Info-D | 35.19% | 17.20% | 37.54% | 647.51 | 17.50 | 0.00% |
| EARS-Info v9 | 33.13% | 16.60% | 35.44% | 643.88 | 18.48 | 0.06% |
| Frontier | 30.79% | 16.53% | 30.27% | 647.63 | 19.53 | 0.60% |
| AntSwarm | 27.27% | 17.01% | 28.94% | 646.52 | 22.50 | 0.00% |
| EARS-Safe | 27.22% | 17.15% | 29.11% | 647.00 | 22.37 | 0.10% |
| QMIX | 22.37% | 11.73% | 23.74% | 559.38 | 23.98 | 8.96% |
| IPPO | 13.43% | 7.17% | 14.55% | 426.47 | 31.11 | 11.76% |
| MAPPO | 13.35% | 6.90% | 13.92% | 531.64 | 38.92 | 18.11% |

All 32 differences in discovery, the two coverage measures and energy per weight favored Info-E
after adjustment (each adjusted p at most 0.000153). Info-E used significantly less total energy
than Info-D and Frontier. EARS-Info v9, IPPO, MAPPO and QMIX used significantly less than Info-E.
The energy comparisons with AntSwarm (adjusted p = 0.08176) and EARS-Safe (0.09796) were inconclusive.
Mean discovery for Info-D fell when the common rule was imposed. Info-E is unchanged across panels.

## Design and scope

The [simulation commit](https://github.com/vtavakkoli/SafeSwarm-CityTwin/commit/0de0e5025b3b0a1c012cfeeddb3194d881e27a15)
specifies the comparison family. The [GitHub Actions run](https://github.com/vtavakkoli/SafeSwarm-CityTwin/actions/runs/53225638418)
covers 20 cities, three disjoint 80 × 80 patches per city, two start districts and five paired episode
seeds. All 600 scenarios use eight robots for 160 ticks with 3% independent link loss.
These are the [same maps and prior Info-E cases](../README.md), so this is a broader comparison
on existing evaluation geography. No controller was tuned or retrained for this run.

Each scenario uses one Info-E trace shared by both panels, five deterministic competitors per panel
and three learned policies with five separate training seeds each per panel. That gives
600 × (1 + 2 × (5 + 15)) = 24,600 distinct episode records. There are 600 observations per
deterministic method and 3,000 per learned method in each panel. Learned results average all five
archived checkpoints equally. The IPPO, MAPPO and QMIX implementations are project adaptations.
The comparisons concern these particular trained policies and baseline adapters.

Discovery is the fraction of total target priority observed. Visited and sensed area use free cells
as the denominator. The energy columns use simulated units. For energy per weight, sum energy within
each method and city and divide by the sum of discovered priority, including zero-yield episodes.
Then average equally across cities. The last column is the fraction of robots still away from a base
at tick 160. It is descriptive. All Info-E robots reached a base. The simulator recorded zero
collisions, blocked-cell entries and battery depletions across all methods. It actively vetoes unsafe
movement. These data cannot certify physical safety or predict hardware battery usage.

For each endpoint the analysis pairs 20 city means and enumerates all 1,048,576 signs of the paired
differences. Two-sided tests assume independent, sign-symmetric city effects under the null. The
family includes two panels × eight rivals × five outcomes. Holm controls the family-wise error rate
at 0.05. Energy tests use the exact 0.005-unit cost grid and the common denominator of 30 and 150
observations to avoid floating-point tie errors. City percentile intervals use 20,000 bootstrap
resamples and are unadjusted. The main tests condition on the frozen training runs. Supplementary
discovery intervals resample both cities and training seeds. The evidence supports comparisons
in these selected static simulations, not universal superiority or claims for other platforms.

## Evidence and reproduction

- [Means](means.csv), [city-level outcomes](cities.csv) and [all 80 paired comparisons](contrasts.csv).
- [Training checkpoints](checkpoints.csv) and [training-seed sensitivity](training_sensitivity.csv).
- [Audit record](audit.json) and [raw episode archive](../../../reproduction/EARS-Info-E-Matched.zip).
- [Simulation driver](../../../scripts/matched.py), [analysis](../../../scripts/matched_report.py) and [local replay](../../../scripts/matched_replay.py).

All 15 learned checkpoints passed the V4 validation and hash checks. All 1,800 prior Info-E, Info-D
and modified Info-D traces matched. All 820 locally repeated records, spanning every method and
checkpoint in one case per city, matched GitHub on every recorded field. The independent replays
are verification only and add no observations to the tests.

Run from the root of this branch on Linux with Python 3.12.16 and the CPU dependencies below.
The analysis reads existing archives without downloading maps. The local replay step is optional
if the report command omits the replay flag.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 'pytest>=8,<9'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c reproduction/EARS-Info-E-Matched.sha256
python -m pytest -q tests/test_matched.py tests/test_info_e.py tests/test_v4*.py
python -m scripts.matched_replay --workers 8
python -m scripts.matched_report --source reproduction/EARS-Info-E-Matched.zip --replay
```

For a new simulation run `python -m scripts.matched --group all --workers 8`, followed by
`python -m scripts.matched_report`. Reports go to `results/v4-matched/tables`. The
[parallel workflow](../../../.github/workflows/info-e-matched.yml) produces the raw ZIP in 40 shards.
