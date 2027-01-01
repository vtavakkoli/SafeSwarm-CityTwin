"""Known geometry, local evidence and a simulated execution interlock.

All flat indices are row-major (north up). No policy receives a World.
"""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

# 0 is wait, 1..4 = north, south, west, east
DELTAS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
NETWORKS = {
    "perfect": (0, 1),
    "iid03": (0.03, 1),
    "iid15": (0.15, 1),
    "iid30": (0.30, 1),
    "partition": (0.03, 1),
    "limited": (0.15, 0),
    **{f"delay{d}": (0.03, d) for d in (1, 3, 5, 10)},
}


def ray(dx, dy):
    """Supercover traversal. Walls touching a diagonal corner also occlude."""
    x = y = 0
    sx, sy = int(np.sign(dx)), int(np.sign(dy))
    while x != dx or y != dy:
        a = (2 * abs(x) + 1) * abs(dy)
        b = (2 * abs(y) + 1) * abs(dx)
        if a == b:
            yield x + sx, y
            yield x, y + sy
        if a <= b:
            x += sx
        if a >= b:
            y += sy
        yield x, y


class Geometry:
    def __init__(self, free, radius):
        if free.ndim != 2 or free.shape[0] != free.shape[1] or free.shape[0] < 5 or radius < 1:
            raise ValueError("Invalid grid")
        self.n = n = len(free)
        self.radius = r = radius
        self.free = free.astype(bool).ravel()
        k = np.arange(n * n, dtype=np.int32)
        row, col = np.divmod(k, n)
        self.row, self.col = row, col
        self.moves = np.full((n * n, 5), -1, dtype=np.int32)
        for i, (dy, dx) in enumerate(DELTAS):
            m = (row + dy >= 0) & (row + dy < n) & (col + dx >= 0) & (col + dx < n) & self.free
            dest = k[m] + dy * n + dx
            self.moves[m, i] = np.where(self.free[dest], dest, -1)
        ii, jj = np.nonzero(self.moves[:, 1:] >= 0)
        self.graph = sparse.csr_matrix((np.ones(len(ii)), (ii, self.moves[ii, jj + 1])), shape=(n * n, n * n))
        self.footprint_size = 1 + 2 * r * (r + 1)
        self._visible = None
        self._rays = [
            tuple(y * n + x for x, y in ray(dx, dy))
            for dy in range(-r, r + 1)
            for dx in range(-r, r + 1)
            if abs(dx) + abs(dy) <= r
        ]
        self._offsets = [
            (dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if abs(dx) + abs(dy) <= r
        ]
        self._footprints = {}

    def footprint(self, c):
        if self._visible is not None:
            v = self._visible
            return v.indices[v.indptr[c] : v.indptr[c + 1]]
        if c not in self._footprints:
            row, col = divmod(c, self.n)
            self._footprints[c] = np.array(
                [
                    c + dy * self.n + dx
                    for (dy, dx), line in zip(self._offsets, self._rays, strict=True)
                    if 0 <= row + dy < self.n
                    and 0 <= col + dx < self.n
                    and all(self.free[c + d] for d in line)
                ],
                np.int32,
            )
        return self._footprints[c]

    @property
    def visible(self):
        if self._visible is None:
            n = self.n
            rows, cols = [], []
            for (dy, dx), line in zip(self._offsets, self._rays, strict=True):
                src = np.flatnonzero(
                    self.free
                    & (self.row + dy >= 0)
                    & (self.row + dy < n)
                    & (self.col + dx >= 0)
                    & (self.col + dx < n)
                ).astype(np.int32)
                for d in line:
                    src = src[self.free[src + d]]
                rows.append(src)
                cols.append(src + dy * n + dx)
            self._visible = sparse.csr_matrix(
                (np.ones(sum(map(len, rows)), np.float32), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n * n, n * n),
            )
            self._footprints.clear()
        return self._visible

    def distance(self, source):
        return dijkstra(self.graph, indices=int(source), unweighted=True).astype(np.float32)


@lru_cache(maxsize=3)
def geometry(n, raw, radius):
    return Geometry(np.frombuffer(raw, dtype=bool).reshape(n, n), radius)


class Fields:
    """Private LRU cache for one controller. Geometry is static for one rollout."""

    def __init__(self, geom, limit=96):
        self.geom = geom
        self.limit = limit
        self.cache = OrderedDict()
        self.stats = Counter()

    def get(self, c):
        if c in self.cache:
            self.stats["hits"] += 1
            self.cache.move_to_end(c)
            return self.cache[c]
        start = perf_counter()
        v = self.geom.distance(c)
        self.stats["field_seconds"] += perf_counter() - start
        self.stats["builds"] += 1
        if self.limit:
            self.cache[c] = v
            if len(self.cache) > self.limit:
                self.cache.popitem(last=False)
        return v


@dataclass(frozen=True)
class Packet:
    sender: int
    tick: int
    pos: int
    goal: int
    until: int
    records: tuple
    size: int


class Belief:
    """Local observations plus timestamped direct messages. No simulator reference."""

    def __init__(self, geom, aid, team):
        m = geom.n**2
        self.seen = np.zeros(m, bool)
        self.priority = np.zeros(m, np.float32)
        self.visits = np.zeros(m, np.int32)
        self.own = np.zeros(m, np.int32)
        self.last = np.full(team, -1, int)
        self.aid = aid
        self.peers = {}
        self.remote_visits = {}
        self.recent = OrderedDict()
        self.tick = 0

    def sense(self, pos, cells, values):
        self.own[pos] += 1
        self.visits[pos] += 1
        self.seen[cells] = True
        self.priority[cells] = np.maximum(self.priority[cells], values)
        for c in cells:
            self.recent[int(c)] = None
            self.recent.move_to_end(int(c))
        self.recent[int(pos)] = None
        self.recent.move_to_end(int(pos))

    def packet(self, pos, goal, until, limit):
        # Wire model: 24 byte header, then 12 per (cell, evidence, visit count).
        capacity = (limit - 24) // 12
        if capacity < 1:
            raise ValueError("Insufficient bandwidth for packet header and a record")
        from itertools import islice

        records = tuple(
            (c, float(self.priority[c]), int(self.own[c])) for c in islice(reversed(self.recent), capacity)
        )
        return Packet(self.aid, self.tick, int(pos), int(goal), int(until), records, 24 + 12 * len(records))

    def receive(self, msg):
        if msg.sender == self.aid or self.last[msg.sender] >= msg.tick:
            return False
        self.last[msg.sender] = msg.tick
        self.peers[msg.sender] = msg
        for c, value, v in msg.records:
            self.seen[c] = True
            self.priority[c] = max(self.priority[c], value)
            key = msg.sender, c
            old = self.remote_visits.get(key, 0)
            if v > old:
                self.visits[c] += v - old
                self.remote_visits[key] = v
        return True

    def fresh(self, ttl=10):
        return [p for p in self.peers.values() if self.tick - p.tick <= ttl]


class Network:
    """Draws use absolute tick, sender and receiver. Inactive peers do not shift draws."""

    def __init__(self, mode, seed, team):
        self.mode, self.team, self.seed = mode, team, seed
        self.p, self.delay = NETWORKS[mode]
        self.queue = defaultdict(list)
        self.stats = Counter()
        self.capacity = 120 if mode == "limited" else 480
        self.blackout = (40, 80)
        self.rng = np.random.default_rng([seed, 302])

    def send(self, t, packets):
        shape = (self.team, self.team)
        lost = self.rng.random(shape) < self.p
        delays = self.rng.integers(1, 11, shape) if not self.delay else None
        for msg in packets:
            i = msg.sender
            if msg.size > self.capacity:
                raise ValueError("Message exceeds link budget")
            self.stats["broadcasts"] += 1
            self.stats["bytes_sent"] += msg.size
            for j in range(self.team):
                if i == j:
                    continue
                self.stats["attempted"] += 1
                if lost[i, j] or self.cut(t, i, j):
                    self.stats["lost"] += 1
                    continue
                self.queue[t + (self.delay or int(delays[i, j]))].append((j, msg))

    def cut(self, t, i, j):
        return self.mode == "partition" and self.blackout[0] <= t < self.blackout[1] and (i % 2) != (j % 2)

    def deliver(self, t, beliefs):
        for j, msg in self.queue.pop(t, []):
            if self.cut(t, msg.sender, j):
                self.stats["lost"] += 1
            elif beliefs[j].receive(msg):
                self.stats["received"] += 1
                self.stats["age_sum"] += t - msg.tick
            else:
                self.stats["stale"] += 1


@dataclass(frozen=True)
class Observation:
    geom: Geometry
    belief: Belief
    pos: int
    battery: float
    valid: np.ndarray
    home: np.ndarray
    bases: tuple
    t: int
    horizon: int
    scale: float
    reserve: float
    move_bound: float
    team: int


class World:
    """Static metric map, independent per-robot sensors, and synchronized joint execution."""

    def __init__(
        self,
        free,
        priority,
        *,
        team=8,
        seed=42,
        network="iid03",
        zone="NE",
        horizon=160,
        mission_stop=False,
        noise=False,
        shared=False,
        side_m=1600,
    ):
        if team < 1 or horizon < 1 or side_m <= 0 or free.ndim != 2 or free.shape[0] != free.shape[1]:
            raise ValueError("Invalid trial")
        free = np.asarray(free, bool)
        self.seed = seed
        self.scale = side_m / len(free) / 20
        self.geom = g = geometry(len(free), np.asarray(free, bool).tobytes(), max(1, round(2 / self.scale)))
        self.targets = priority.ravel().astype(float)
        if (
            priority.shape != free.shape
            or not np.isfinite(priority).all()
            or self.targets.sum() <= 0
            or np.any(priority < 0)
            or np.any(priority[~free])
        ):
            raise ValueError("Invalid hidden targets")
        self.horizon, self.mission_stop, self.noise, self.shared = horizon, mission_stop, noise, shared
        self.team = team
        self.net = Network(network, seed, team)
        self.time = 0
        self.done = False
        self.stats = Counter()
        self.discovered = np.zeros_like(g.free)
        self.sensed = np.zeros_like(g.free)
        self.covered = np.zeros_like(g.free)
        self.trace = []
        self.energy = np.zeros((team, 5), float)  # movement, waiting, sensing, radio, parking
        self.parked = np.zeros(team, bool)
        self.failed = np.zeros(team, bool)
        self.battery = np.full(team, 100.0)
        self.clock80 = self.clock95 = self.complete = None
        self.beliefs = [Belief(g, i, team) for i in range(team)]
        self.scenario_rng = np.random.default_rng([seed, 7001])
        self.noise_rng = np.random.default_rng([seed, 7101])
        self.delta_rng = np.random.default_rng([seed, 7201])
        self.reserve = 5.0
        self.bound = self.scale * (0.55 * (1.15 if noise else 1) + 0.015 + 0.005)
        # Dispersed bases near two opposite corners of the same start district.
        x, y = {
            "NE": (0.82, 0.18),
            "SW": (0.18, 0.82),
            "NW": (0.18, 0.18),
            "SE": (0.82, 0.82),
            "C": (0.5, 0.5),
            "E": (0.82, 0.5),
            "W": (0.18, 0.5),
        }[zone]
        # Randomize starts using only geometry. Targets never influence placement.
        x, y = np.array([x, y]) + self.scenario_rng.uniform(-0.045, 0.045, 2)
        candidates = np.flatnonzero(g.free)
        if team > len(candidates):
            raise ValueError("Insufficient start positions")

        def nearest(x, y):
            costs = (g.col[candidates] - x * (g.n - 1)) ** 2 + (g.row[candidates] - y * (g.n - 1)) ** 2
            return int(candidates[np.argmin(costs)])

        self.bases = tuple(sorted({nearest(x + dx, y + dy) for dx in (-0.06, 0.06) for dy in (-0.06, 0.06)}))
        self.home = np.min([g.distance(c) for c in self.bases], axis=0)
        if not np.isfinite(self.home[g.free]).all():
            raise ValueError("Disconnected free graph")
        self.pos = candidates[
            np.argsort(self.home[candidates] + self.scenario_rng.random(len(candidates)))[:team]
        ].copy()
        self.intents = [(-1, -1)] * team
        self.last_action = np.zeros(team, int)
        self._sense()
        self._milestones()
        self.initial_discovery = self.discovery()

    @property
    def active(self):
        return ~(self.parked | self.failed)

    def discovery(self):
        return float(self.targets[self.discovered].sum() / self.targets.sum())

    def _milestones(self):
        d = self.discovery()
        if self.clock80 is None and d >= 0.8:
            self.clock80 = self.time
        if self.clock95 is None and d >= 0.95:
            self.clock95 = self.time
        if self.complete is None and np.all(self.discovered[self.targets > 0]):
            self.complete = self.time

    def _sense(self):
        noise = self.noise_rng.random((self.team, self.geom.footprint_size)) if self.noise else None
        for i in np.flatnonzero(self.active):
            cells = self.geom.footprint(self.pos[i])
            if self.noise:
                # The same sensor noise field is indexed by robot and tick.
                cells = cells[noise[i, : len(cells)] >= 0.10]
            self.stats["overlap"] += int(self.sensed[cells].sum())
            self.stats["sensor_samples"] += len(cells)
            self.sensed[cells] = True
            self.discovered[cells] = self.targets[cells] > 0
            self.covered[self.pos[i]] = True
            self.beliefs[i].sense(self.pos[i], cells, self.targets[cells])

    def observe(self):
        for b in self.beliefs:
            b.tick = self.time
        self.net.deliver(self.time, self.beliefs)
        if self.shared:
            visits = sum(b.own for b in self.beliefs)
            for i, b in enumerate(self.beliefs):
                b.seen[:] = self.sensed
                b.priority[:] = np.where(self.sensed, self.targets, 0)
                b.visits[:] = visits
                for j in range(self.team):
                    if i != j and self.active[j]:
                        b.peers[j] = Packet(j, self.time, int(self.pos[j]), *self.intents[j], (), 24)
                        b.last[j] = self.time
        out = []
        for i, b in enumerate(self.beliefs):
            c = int(self.pos[i])
            valid = np.zeros(5, bool)
            if self.active[i]:
                cells = self.geom.moves[c]
                costs = np.array([0.12 * self.scale] + [self.bound] * 4)
                after = self.battery[i] - costs
                required = self.home[cells] * self.bound + self.reserve
                valid = (cells >= 0) & (after >= required)
                if self.home[c] == 0 and self.battery[i] <= 18:
                    valid[1:] = False
                if self.battery[i] <= self.home[c] * self.bound + 18 and self.home[c] > 0:
                    closer = valid & (self.home[cells] < self.home[c])
                    if closer.any():
                        valid = closer
            if not valid.any():
                valid[0] = True
            out.append(
                Observation(
                    self.geom,
                    b,
                    c,
                    float(self.battery[i]),
                    valid,
                    self.home,
                    self.bases,
                    self.time,
                    self.horizon,
                    self.scale,
                    self.reserve,
                    self.bound,
                    self.team,
                )
            )
        return out

    def step(self, obs, actions, intents=None):
        if self.done or len(actions) != self.team or len(obs) != self.team:
            raise ValueError("Invalid transition")
        self.intents = intents if intents is not None else [(-1, -1)] * self.team
        active = self.active
        old = self.pos.copy()
        occupied = set(map(int, old[~self.parked]))
        planned = set()
        actual = np.zeros(self.team, int)
        packets = []
        for k in range(self.team):
            i = (self.time + k) % self.team
            if not active[i]:
                continue
            o = obs[i]
            if o.t != self.time or o.pos != old[i]:
                raise ValueError("Stale observation")
            a = int(actions[i])
            if not 0 <= a < 5 or not o.valid[a]:
                self.stats["interventions"] += 1
                a = int(np.flatnonzero(o.valid)[0])
            dest = self.geom.moves[old[i], a]
            if a and (dest in occupied or dest in planned):
                self.stats["conflict_vetoes"] += 1
                a = 0
                dest = old[i]
            if a == 0 and self.battery[i] - 0.12 * self.scale < self.home[dest] * self.bound + self.reserve:
                self.stats["reserve_exceptions"] += 1
            planned.add(int(dest))
            actual[i] = a
            self.pos[i] = dest
            packets.append(o.belief.packet(o.pos, *self.intents[i], self.net.capacity))
        self.net.send(self.time, packets)
        self.stats["active_ticks"] += int(active.sum())
        self.stats["collisions"] += int(active.sum() - len(np.unique(self.pos[active])))
        self.stats["blocked_entries"] += int((~self.geom.free[self.pos[active]]).sum())
        moving = actual > 0
        variation = self.delta_rng.uniform(0.85, 1.15, self.team) if self.noise else np.ones(self.team)
        usage = (
            np.stack(
                [
                    0.55 * moving * variation,
                    0.10 * (active & ~moving),
                    0.015 * active,
                    0.005 * active,
                    0.005 * self.parked,
                ],
                axis=1,
            )
            * self.scale
        )
        # A depleted robot ceases drawing power. Account only for delivered energy.
        usage *= np.minimum(1.0, self.battery / np.maximum(usage.sum(axis=1), 1e-12))[:, None]
        self.energy += usage
        self.battery = np.maximum(0.0, 100 - self.energy.sum(axis=1))
        self.failed |= (self.battery <= 1e-8) & ~self.parked
        self.last_action = actual
        self.time += 1
        self._sense()
        self.parked |= (self.home[self.pos] == 0) & (self.battery <= 18) & ~self.failed
        self._milestones()
        self.done = self.time >= self.horizon or (
            self.mission_stop and (self.complete is not None or not self.active.any())
        )
        self.trace.append((actual.tolist(), self.discovery(), float(self.energy.sum())))
        for t in {40, 80, 90, 120, self.horizon}:
            if self.time == t:
                self.stats[f"disagreement_{t}"] = self.disagreement()
        if self.net.mode == "partition" and self.time > 80 and "recovery_ticks" not in self.stats:
            if self.disagreement() <= self.stats["disagreement_40"]:
                self.stats["recovery_ticks"] = self.time - 80

    def disagreement(self):
        votes = np.sum([b.seen for b in self.beliefs], axis=0, dtype=np.int64)
        return float(
            np.sum(votes * (self.team - votes))
            / max(1, self.geom.free.sum() * self.team * (self.team - 1) / 2)
        )

    def metrics(self):
        from .common import digest

        d = self.discovery()
        e = float(self.energy.sum())
        energy = dict(
            zip(
                ["movement", "idle", "sensing", "radio", "parked_energy"],
                self.energy.sum(axis=0).tolist(),
                strict=True,
            )
        )
        failures = int(self.failed.sum())
        incidents = self.stats["collisions"] + self.stats["blocked_entries"] + failures
        weight = float(self.targets[self.discovered].sum())
        results = dict(
            ticks=self.time,
            discovery=d,
            initial_discovery=self.initial_discovery,
            coverage=float(self.covered.sum() / self.geom.free.sum()),
            energy=e,
            sensed_fraction=float(self.sensed.sum() / self.geom.free.sum()),
            weight=weight,
            energy_per_active_time=e / (self.stats["active_ticks"] * self.scale)
            if self.stats["active_ticks"]
            else None,
            discovery_auc=float(np.mean([tick[1] for tick in self.trace])),
            min_battery=float(self.battery.min()),
            away_at_stop=int((self.home[self.pos] > 0).sum()),
            energy_per_robot_time=e / (self.team * self.time * self.scale),
            energy_per_weight=e / weight if weight else None,
            active_robot_time=self.stats["active_ticks"] * self.scale,
            total_robot_time=self.team * self.time * self.scale,
            complete=self.complete is not None,
            completion=self.complete,
            failures=failures,
            incidents=incidents,
            parked=int(self.parked.sum()),
            disagreement=self.disagreement(),
            overlap_rate=self.stats["overlap"] / max(1, self.stats["sensor_samples"]),
            mean_packet_age=self.net.stats["age_sum"] / max(1, self.net.stats["received"]),
            transmission_rate=self.net.stats["received"] / max(1, self.net.stats["attempted"]),
            trace_hash=digest(self.trace),
            **energy,
            **self.stats,
            **self.net.stats,
        )
        for level, t in [(80, self.clock80), (95, self.clock95)]:
            results[f"time{level}"] = t
            results[f"energy{level}"] = None if t is None else self.trace[t - 1][2] if t else 0.0
        return results
