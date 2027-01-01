# Audit and reviewer response matrix

**Access-2026-55641 · Engineering record for revision**

Audit anchors are [arXiv 2610.38040v1](https://arxiv.org/abs/2610.38040v1),
[the base commit](https://github.com/vtavakkoli/SafeSwarm-CityTwin/tree/1162f08485ff8e1c30f131757cec681549aa7d0e)
and the decision letter. This is a guide to evidence and manuscript edits. The confirmatory tables
must be populated only from the complete, locked study. A null result or adverse finding belongs in
both the response and article.

## Earlier study and changed claims

| Reviewer concerns | Audit finding | Implementation and evidence to report |
|---|---|---|
| R1.1, R2.1, R2.3 | In Sections 4.1–4.2, EARS-Safe and v9 differ in local scoring, routing, events and reservations. Their difference cannot isolate any one component. | Separate the full-system comparison from four crossed factors, local-only, priority and cache controls. Use the variant table below and report triggers, accepted routes and overlap alongside effect sizes. |
| R1.2, R2.5 | All eight V3 cities were inspected during development. A later four-city pilot also exists. | Retain these data as historical only. Use the [new splits](README.md), provenance and author exposure review. Aggregate the 60 new patches into 20 city units. |
| R1.3, R2.7, R3 Figure 2 | Shared sensor arrays and true robot positions survived dropout in the original environment. | Rewrite the original caption as a link-status perturbation. Use directed delivery, per-actor evidence, timestamp expiry, partitions and bandwidth limits in V4. Compare shared access and local access separately. Report residual disagreement and recovery censoring. |
| R1.4, R2.4–5 | The 30-method comparison used heterogeneous adaptations and one training replicate. | Use the five-seed controls below. Report every seed, training budget, checkpoint selection, relative wall time and conflicts. Keep old rankings in their own simulator. |
| R1.5, R2.12 | Eight two-sided sign flips have minimum p = 2/256. The first Holm threshold for 1,739 comparisons is about 0.00002875. | Preserve the historical family as exploratory. V4 specifies one new primary and five adjusted secondary tests. All other analyses are descriptive. |
| R1.6, R2.9 | Early stopping mixes energy use with execution duration. | Base the energy contrast on fixed time. Also show energy per active time and per discovered weight, censoring, failures, time-to-discovery and mission-stop results. |
| R1.7, R2.11 | Table 2 uses 40×40 maps. Chicago has one target, no obstacles and two restricted cells. | Keep historical Chicago visible. V4 applies polygon coverage, connectivity and target screening. Supply per-patch statistics, target projections, density stress, target redistribution and resolution views. |
| R2.2 | Equation 5 counts newly visible cells. Unknown target labels cannot legitimately enter the policy. | Use the observable priority proxy below. Report its removal as a separate exploratory contrast. |
| R2.6, R2.13 | Geometry is static and known. Physical sensing, navigation and communication have additional failure modes. | Describe the execution boundary, modeled perturbations and physical validation plan below. |
| R2.8 | The old pre-action return check and Manhattan approximation can understate risk. Section 3 and the recorded incident field also differ on battery failures. | Apply graph distance after deducting the pending cost, log conflict vetoes and negative slack, and reconcile historical incident counts separately. No formal guarantee follows. |
| R2.10 | The original grids do not characterize larger workloads. | Run the scale command over four grids and six team sizes. Report initialization, p95 and worst decision times, field builds, cache memory, candidate work and reservation costs. |
| R3 coefficients, comparison table, example, related work | The 0.08 rule has limited justification and overlap is hard to visualize. | Explain the inherited margin and its sensitivity, include the following comparison and example, and compare frontier allocation, redundancy reduction and information optimization in related work. |

## Controller variants

| Controller | Local score and trigger | Route and coordination |
|---|---|---|
| EARS-Safe adapter | Repository v6 novelty, visits, evidence, congestion and event logic | Original goal utility with Manhattan outward cost and graph distance to base exposed by the adapter. Graph-progress execution. |
| v9 adapter | Repository count gain and original event rules | Original graph routes and return option. Its original within-joint-call reservations do not cross single-robot calls. V9 internally estimates a diamond footprint, while the simulator actually senses with occlusion. |
| Ant adapter | Repository ant scorer | Local move, no relocation. |
| Frontier | Unseen cells adjacent to observed cells | Each actor solves a minimum-cost graph-distance assignment from its local list of peers. Inconsistent views may yield inconsistent assignments. |
| Info-D | LOS marginal gain weighted by nearby observations, visits, congestion, exhaustion and stagnation | Graph-feasible discounted routes and expiring received footprint intents. No live team state. |
| Local only / priority off / no cache | One change per variant | Remove relocation, set priority coefficient to zero or recompute identical graph fields on demand. |
| Factorial | First two bits turn footprint gain and event timing on or off | Last two bits switch sensing reservations and graph ranking/progress. All variants retain the same graph feasibility mask and execution interlock. |

The adapters keep original action selection under a one-robot observable view. The pheromone proxy is
min(2, 0.2 × local cumulative visits). Fresh coordinates come from packets. The negative field has zero
weight in the default EARS-Safe control. Vectorized single-actor scoring preserves coordinate tie order.
The V4 comparison is with these specified implementations. Do not describe it as a new replay of the
historical training checkpoints. If discussing novelty, distinguish the integration of local evidence,
expiring intent and constrained reallocation from established frontier, pathfinding and overlap methods.

### Information and reservations

For a candidate c, let F(c) be its free, line-of-sight Manhattan footprint. Let U contain unobserved
free cells after subtracting footprints of nonexpired received intents. The gain equals
|F(c) ∩ U| / (1 + 2r(r+1)) multiplied by (1 + 0.5 × maximum observed priority in F(c)).
The maximum defaults to zero. This encodes a testable local clustering assumption. It estimates neither
entropy nor hidden target weight. The information-off control uses the unseen indicator at c in place of
the footprint fraction. The same exhaustion detector remains active. All controllers receive sensor data
only after visibility checks.

At radius two, an unobstructed footprint contains 13 cells. Suppose 7 would be new, but 4 are in a
fresh announced footprint. Marginal gain falls from 7/13 to 3/13 before priority weighting. Another
candidate with 5 unreserved new cells then wins if other terms match. A lost or expired announcement
restores the original local estimate. This discount cannot prevent a collision.

Route utility divides 2 × gain + 0.35/(1 + visits) by 1 + 0.15 × scaled travel distance. Accept only if
the result beats the best legal local numerator by at least 0.08. This inherited hysteresis discourages
switching for small changes. For an unweighted, unobstructed radius-two footprint one additional unseen
cell contributes 2/13 ≈ 0.154 before travel discount. The margin is about half that increment. This is an
interpretation of the scale, not evidence that the historical choice was optimal. At most one proposal
is attempted per 16-step window with a five-step retry delay. The periodic arm uses phase eight. Equal caps
do not force equal event counts. Include attempts and acceptances. The deterministic development sweep varies
the threshold from 0 to 0.24, information from 1 to 3, travel discount from 0.05 to 0.30, priority from
0 to 1, novelty from 0.175 to 0.70 and intent expiry from 1 to 10 ticks. Do not retune on test results.

### Observation, radio and execution boundaries

All actors know the static grid, bases, their own state and legal action mask. Each stores local visit
counts, sensed priority evidence and the last delivered timestamp per peer. Normal broadcasts model a
24-byte header and up to 38 twelve-byte records, primarily recent personal readings. Cumulative visit
counts are merged by sender high-water mark. Duplicate and out-of-order packets are rejected. Positions
age out after 10 ticks. Info-D announces the current route goal or the next local destination, valid
for five ticks. A broadcast reports the sender's pre-movement position. Joint arbitration happens only
after decisions. An announced move can therefore be vetoed.

Fixed-time panels are lossless delivery, 3%, 15% and 30% independent directed loss with one tick delay,
a parity-group partition on ticks 40–79 over 3% loss, and a 120-byte broadcast cap with 15% loss and
1–10 tick random delays. The primary condition is 3%. The seed schedule is independent of action draws
and active set. The shared diagnostic supplies instantaneous global sensed data and peer positions.
It is an upper-information control, without a claim that performance is necessarily higher.
Recovery means first post-partition disagreement no larger than at tick 40. An unobserved recovery
is censored. Disagreement measures peer differences in seen-cell masks.
Packet counters include attempted sends at the final tick, even when delivery would follow termination.

The centralized simulator vetoes entering another current position or a previously claimed destination.
This idealized interlock is common to all methods. It can cause waiting and deadlock. Decentralized
policy inputs do not demonstrate decentralized collision avoidance. Execution subtracts the pending
move or wait cost before checking a shortest traversable path to any base plus five battery units.
The proactive return margin is 18. An emergency wait may still violate reserve. A robot can finish
away from a base. Report minimum slack, exceptional waits, collisions, blocked entries, depleted robots,
blocked proposals and terminal locations separately. V4 incident counts include depletion.

The earlier `src/training/policy_learning.py` records battery failures separately from physical incidents.
Run `python -m src.v4.legacy path/to/episodes.csv` to quantify the Eq. 1 change without rewriting historical
evidence. The public 768-row validation file contained zero battery failures. This check alone says
nothing about the 168,000 historical evaluation rows. Historical J remains a separate endpoint.

## Learning controls and inference

Each learner sees the same 52 local features, action mask and team reward. IPPO uses a local critic,
MAPPO a critic conditioned on the concatenated team representations. Both share actor parameters over
robots, use GAE (0.95), discount 0.99, ratio clipping 0.2, entropy coefficient 0.01 and four passes per
128-step rollout. QMIX uses shared feed-forward utilities, absolute hypernetwork weights, nonlinear
monotone mixing, replay, masked double-Q targets and a 100-update target refresh. It has no recurrent
utility network. These are environment-specific implementations. Equal environment steps do not imply
equal FLOPs or perfect convergence. Reward includes discovery, new coverage, consumed energy and failures.
No test feedback updates the policy. Every 8,192 steps the actor is evaluated on six validation patches.
The earliest maximum validation discovery wins separately for each seed. Retain all five selected actors
per learner, including weak ones. Show training curves and intervention rates alongside discovery.

Within each case average replicates, then give each patch, start and environmental seed equal weight within
city. The predeclared two-sided primary test is mean within-city Info-D minus EARS-Safe weighted discovery,
8 robots, 160 ticks and 3% directed link loss. Enumerate all 2²⁰ sign assignments under independent,
sign-symmetric city differences. The best attainable two-sided p with no ties is 1.90735 × 10⁻⁶.
The test relies on this symmetry assumption and does not prove that the cities represent all urban settings.
Use 20,000 percentile bootstrap draws over cities with seed 91827. Report the full distribution of city
differences, medians, signs and leave-one-city-out sensitivity.

Apply Holm at 0.05 within the following secondary family. The primary test is separate. This does not
provide a joint 5% bound over both families. The discovery contrasts for information, timing and sensing
reservations each average the eight on-minus-off pairs over the remaining factors. Energy is Info-D minus
EARS-Safe per robot-time at 3% loss. The loss interaction subtracts their perfect-link discovery difference
from their difference at 30% loss. Report raw and adjusted p-values. Treat graph effects, higher interactions,
coefficients, priority, individual cities, alternative comparisons and learner rankings as exploratory.
The learned comparisons resample city rows and training-seed columns independently in a crossed bootstrap.
Five seeds still give imprecise variation estimates. Failure to reject does not establish equivalence.

## Deployment and resubmission

The current task is search for unknown labels on known static geometry. The perturbation panel combines
10% missing observations and ±15% movement cost variation. It cannot isolate those two effects. No SLAM,
odometry drift, dynamic obstacles, false positives, terrain-specific battery model or physical radio is
validated. Before field claims, calibrate power per mode and sensor errors, measure latency distributions,
test packet recovery and local emergency stops, and replay recorded moving obstacles and localization drift.
Then run matched indoor trials on several robots with independent position tracking, safety supervision,
a documented abort rule, fail-safe return and measured energy. Compare simulated and measured discovery,
missed detections, localization error, deadline misses, near contacts and battery residuals.

For the single permitted resubmission, give each reviewer point its own concern, response and implemented
action with page, table and artifact references. Upload the response, a highlighted PDF covering all edits
and clean manuscript source plus PDF. Follow the editor's checklist and the separate byline request
procedure if authorship changes. Neither software checks nor a development pilot replace the test evidence.
