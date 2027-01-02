# EARS-Info-E

This research branch compares the energy-aware controller with **EARS-Info-D** from [V4](../v4/README.md).
The V4 release, its Zenodo record and its results are unchanged. This is a separate simulation
with new cities. The [subsequent eight-competitor evaluation](matched/README.md) expands the comparison family to 80 tests.

## Outcome

Across 600 matched scenarios, Info-E found more weighted targets, visited and sensed more of the map,
and used less simulated team energy on average. Energy and visited coverage improved in all 20 city
averages. See the [city breakdown](cities.md). Discovery fell in Adelaide, Curitiba, Ljubljana and Oslo.

| Metric | Info-D | Info-E | E minus D | 95% interval for difference | Cities favoring E | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Weighted discovery | 36.031% | 36.699% | +0.668 pp | +0.188 to +1.168 pp | 16/20 | 0.01546 |
| Free cells visited | 17.667% | 18.288% | +0.621 pp | +0.515 to +0.729 pp | 20/20 | 0.00000954 |
| Free cells sensed | 38.455% | 39.459% | +1.005 pp | +0.712 to +1.301 pp | 19/20 | 0.00001717 |
| Team energy | 661.862 | 646.828 | −15.034 | −15.261 to −14.836 | 20/20 | 0.00000954 |
| Energy per unit of discovered weight | 17.465 | 16.755 | −0.710 | −1.008 to −0.449 | 19/20 | 0.00001907 |

Differences were calculated before rounding. “pp” denotes percentage points. Energy dropped 2.27% and
energy per discovered weight dropped 4.06%. Moves onto previously visited cells fell from 328.53 to
270.49 per episode (−17.67%). The retread count uses executed moves and the team's visited map before
the step. The controller has no access to this evaluation map.

## What changes in the controller

[EnergyActor](../../src/info_e/controller.py) sees the known geometry, its own state and locally
observed or delivered evidence. Each actor maintains its own history, goal and standby state. The
only shared cache holds distances on static geometry. Information about hidden targets is unavailable.

1. For a feasible move, count newly visible unreserved cells divided by the nominal sensing footprint.
   Scale this gain by one plus 0.65 times the largest previously observed priority in that footprint.
   Add a straight-ahead lookahead that counts only new cells beyond the first footprint.
2. Combine twice the priority-adjusted gain, 0.38 divided by one plus the destination visit count,
   and 0.55 times the normalized lookahead. Divide by one plus the move cost bound plus 0.06 times
   any increase in the energy bound for reaching a base. Subtract visit and peer proximity penalties.
   The score is a weighted heuristic. It offers no guarantee of optimality.
3. When stalled or locally exhausted, reuse the graph-based Info-D relocation search. Screen
   destinations using route and return distance. Reserve intended sensing areas through delivered
   messages. While returning, use sensing and novelty to break ties among shortest steps home.
4. A robot can temporarily stop moving if a lower-ID neighbor recently advertised a live intention
   within four cells and little additional information is available. It must have time and battery
   slack, no route commitment and a valid wait. It rechecks each tick, rests at most three ticks,
   then stays awake at least five ticks. This changes the moving team size locally. Sensors and radios
   remain on and the simulator charges the ordinary 0.12 wait cost. The primary panel recorded
   3,126 standby starts and 3,126 wakes, or 10.96 standby robot-ticks per team episode.
5. The controller initiates return when the battery remaining after a conservative graph return
   would be at most 20 units, or when remaining time is at most the return distance plus three ticks.
   The [execution wrapper](../../src/info_e/run.py) allows voluntary terminal parking only at a base
   after the ordinary charged step. Parked robots leave the motion grid and incur 0.005 energy per
   tick thereafter. No charge is refunded. Info-D retains its original 18-unit rule. A separate
   comparison gives Info-D the same early-return and parking option to isolate this advantage.

## Experimental design

The candidate was selected on 30 development scenarios across Amsterdam, Berlin, London, Prague and
Vienna. A preliminary check showed base congestion when early arrivals stayed in place until the
18-unit parking threshold. The subsequent [development screen](../../src/info_e/dev.py) compared
seven configurations and Info-D. The chosen configuration, `lean`, balanced lower energy, discovery
and coverage. All controller settings and the test matrix were fixed before measuring new-city outcomes.
The study fingerprint is `9ec1b70de7718e162bdcac90d8867c7e79168169925c41cac315fcf95a2c238b`.

The [roster](../../configs/cities_info_e.csv) covers Adelaide, Austin, Bordeaux, Bristol, Brno, Calgary,
Curitiba, Dublin, Graz, Krakow, Ljubljana, Montevideo, Oslo, Ottawa, Porto, Riga, Sofia, Tallinn, Turin
and Zagreb. Each city has three disjoint 1.6 km square patches. The 60 connected 80 × 80 maps have
44–786 target cells and 164–2,151 obstacle cells each. Each patch was screened with the V4 rules.
The bundled rasters use © OpenStreetMap contributors under [ODbL 1.0](https://www.openstreetmap.org/copyright)
via BBBike extracts dated 26 December 2026. Each manifest includes source URLs and hashes.
These are selected urban abstractions. They do not sample all possible cities or model dynamic streets.

The [main design](../../src/info_e/study.py) uses eight robots, 160 ticks, northeast and southwest starts,
five seeds per patch and start, and independent 3% link loss. Within each pair, the map, starting
positions, bases, episode seed and network draws match. Every city gets equal weight. Energy per
discovered weight divides summed energy by summed discovered priority within each city and method.
All episodes contribute, including those with no discovery. Weighted discovery is the fraction of total
target weight found. Sensing includes cells visible from a robot without requiring entry.

The analysis uses two-sided paired sign flips over all 2²⁰ city sign patterns, assuming independence
and sign symmetry under the null. Holm correction covers the five main endpoints. The unadjusted
percentile intervals use 20,000 city bootstrap draws. The city is the unit of inference. These results
apply to the selected simulation design. Code was frozen locally before evaluation and subsequently
pushed to GitHub. This is not a registered study.

## Checks and limitations

**The return policy explains most of the energy gap.** When both methods get the same early-return
trigger and docking option, the gap falls from 15.034 to 0.684 units (0.11%). Info-E still finds
1.510 percentage points more target weight, visits 1.089 points more free cells and senses 1.918
points more free cells than this modified D control. All five differences survived the exploratory
15-test adjustment. These effects cover the combined controller changes and cannot be assigned
individually to lookahead, pricing or the other scoring terms.

| Controller on the same 600 cases | Discovery | Visited | Sensed | Energy | Energy per weight |
|---|---:|---:|---:|---:|---:|
| Original D | 36.03% | 17.67% | 38.45% | 661.86 | 17.47 |
| D with E's return trigger and docking | 35.19% | 17.20% | 37.54% | 647.51 | 17.50 |
| E without temporary standby | 36.86% | 18.33% | 39.52% | 647.52 | 16.64 |
| E with 18-unit margin and original parking | 37.65% | 18.76% | 40.42% | 661.24 | 16.70 |
| Full E | 36.70% | 18.29% | 39.46% | 646.83 | 16.76 |

Temporary motor standby saved 0.690 units versus always-awake E (adjusted p < 0.0001). Its
discovery difference of −0.159 percentage points was inconclusive (adjusted p = 0.522).
The 18-unit E variant achieved the highest average discovery and both coverage measures in this
table, while using 14.41 more energy units than full E. Nine robots across its 600 episodes were
away from a base at the horizon. That variant retains E's time guard and return-path tie breaking.

The original 1,800 trials include the main 1,200 episodes, 360 control episodes and 240 stress
episodes. The first-seed checks compare full E with three controls plus a high-loss D comparison,
using Holm correction across 20 exploratory tests. After reviewing those outcomes, 1,440 additional
control episodes extended the three comparisons to all five seeds. The table above includes these
post hoc checks. A separate Holm family covers the 15 extended tests. They reuse the first seed
and are not independent replications of that screen.

With 30% link loss on the first seed, Info-E used 646.86 versus 661.88 energy units and visited
18.20% versus 17.47% of cells. Discovery averaged 36.65% versus 35.15% but did not survive the
exploratory 20-test correction (adjusted p = 0.175). One robot per method was away from a base at
the horizon in this stress panel. In the main 600 pairs, all Info-E robots reached a base and one
Info-D robot was still away. Neither primary method recorded a collision, blocked-cell entry or
battery depletion. The simulator vetoes conflicting motion. Zero observed incidents do not certify
physical safety. Power units are simulated and exclude processor consumption, hardware wake costs
and real battery losses. Further validation requires robot measurements, localization and sensor
uncertainty, dynamic obstacles, and tests beyond the selected maps.

## Reproduce the results

Use Linux with Python 3.12.16 and run from the repository root. No raw map downloads, training
or GPU are needed for these comparisons.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 'pytest>=8,<9'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_info_e.py tests/test_v4_runtime.py
python -m scripts.info_e_verify
```

The [evidence archive](../../reproduction/EARS-Info-E-Evidence.zip) contains per-city trials, the extra
control runs, six summary tables and development data. The [map archive](../../reproduction/EARS-Info-E-Maps.zip)
contains all 60 primary rasters and city manifests. The verifier checks the archive checksums, trial
matrix, matched starts and energy accounting before recalculating the tables. Run the following commands for a new simulation.

```bash
python -m src.info_e.study --workers 8
python -m src.info_e.report
python -m scripts.info_e_sensitivity
python -m scripts.info_e_controls --workers 8
python -m scripts.info_e_verify --run results/v4-energy/study
```

The [parallel workflow](../../.github/workflows/info-e.yml) runs one job per city and one analysis job.
[Run 53217226428](https://github.com/vtavakkoli/SafeSwarm-CityTwin/actions/runs/53217226428)
reproduced the 1,800 original episodes, including all trajectory hashes and non-timing columns.
To check that artifact, run `python -m scripts.info_e_verify --ci EARS-Info-E-evidence.zip`
on the downloaded GitHub artifact. Timing is machine-dependent. The subsequent 1,440 extra control
runs were executed locally and are provided separately in the evidence archive.
