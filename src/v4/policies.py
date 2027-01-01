"""EARS-Info-D (v10), orthogonal experimental switches and local frontier allocation."""

from collections import Counter, deque
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .adapters import ADAPTERS, LocalAdapter
from .world import Fields


@dataclass(frozen=True)
class Options:
    information: bool = True
    event: bool = True
    reservations: bool = True
    graph: bool = True
    relocation: bool = True
    cache: bool = True
    priority: float = 0.50
    threshold: float = 0.08
    information_weight: float = 2.0
    novelty_weight: float = 0.35
    travel_discount: float = 0.15
    ttl: int = 5
    window: int = 16


SWITCHES = {
    "info_d": {},
    "no_info": {"information": False},
    "no_priority": {"priority": 0.0},
    "periodic": {"event": False},
    "no_reservation": {"reservations": False},
    "local": {"relocation": False},
    "manhattan": {"graph": False},
    "no_cache": {"cache": False},
    "shared": {},
}
FACTORS = ("information", "event", "reservations", "graph")
for k in range(16):
    bits = f"{k:04b}"
    SWITCHES["fac_" + bits] = dict(zip(FACTORS, [b == "1" for b in bits], strict=True))


def taxi(g, cell):
    return np.abs(g.row - g.row[cell]) + np.abs(g.col - g.col[cell])


def intentions(o, enabled):
    mask = np.zeros(o.geom.n**2, bool)
    if enabled:
        for p in o.belief.fresh():
            if p.goal >= 0 and p.until >= o.t:
                mask[o.geom.footprint(p.goal)] = True
    return mask


def gains(o, cells, available, opt):
    """Marginal LOS coverage with an optional, bounded *observed* priority proxy."""
    g, b = o.geom, o.belief
    if cells is None:
        if opt.information:
            base = (g.visible @ available.astype(np.float32)) / g.footprint_size
        else:
            base = available.astype(np.float32)
        # Reciprocity of supercover visibility gives the maximum sensed priority.
        if opt.priority:
            prior = np.zeros_like(base)
            for k in np.flatnonzero(b.priority):
                f = g.footprint(k)
                prior[f] = np.maximum(prior[f], b.priority[k])
            base = base * (1 + opt.priority * prior)
        return base
    out = []
    for c in cells:
        f = g.footprint(c)
        base = available[f].sum() / g.footprint_size if opt.information else float(available[c])
        out.append(base * (1 + opt.priority * float(b.priority[f].max())))
    return np.asarray(out, dtype=np.float32)


class Info:
    def __init__(self, opt, fields, stats):
        self.opt, self.fields, self.stats = opt, fields, stats
        self.history = deque(maxlen=12)
        self.goal = -1
        self.until = -1
        self.last_window = -1
        self.retry = 0

    def choose_goal(self, o, available, local):
        opt, g, b = self.opt, o.geom, o.belief
        start = perf_counter()
        route = self.fields.get(o.pos)
        feasible = (
            g.free
            & (route >= 2)
            & (route <= min(o.horizon - o.t, round(32 / o.scale)))
            & ((route + o.home) * o.move_bound + 18 <= o.battery)
        )
        value = gains(o, None, available, opt)
        price = route if opt.graph else taxi(g, o.pos)
        score = (opt.information_weight * value + opt.novelty_weight / (1.0 + b.visits)) / (
            1.0 + opt.travel_discount * o.scale * price
        )
        score[~feasible | (value <= 0)] = -np.inf
        goal = int(np.argmax(score))
        self.stats["candidates"] += int(feasible.sum())
        self.stats["events"] += 1
        self.stats["candidate_seconds"] += perf_counter() - start
        self.retry = o.t + 5
        if score[goal] >= local + opt.threshold:
            self.stats["accepted"] += 1
            self.goal = goal
            self.until = o.t + int(route[goal]) + 4
        else:
            self.stats["rejected"] += 1

    def act(self, o):
        g, b, opt = o.geom, o.belief, self.opt
        self.history.append(o.pos)
        actions = np.flatnonzero(o.valid)
        cells = g.moves[o.pos, actions]
        if o.battery <= o.home[o.pos] * o.move_bound + 18 or not o.valid[1:].any():
            self.goal = -1
            a = int(actions[o.home[cells].argmin()])
            return a, (-1, -1)
        start = perf_counter()
        reserved = intentions(o, opt.reservations)
        self.stats["reservation_seconds"] += perf_counter() - start
        self.stats["reserved_area_ticks"] += int(reserved.sum())
        available = g.free & ~b.seen & ~reserved
        value = gains(o, cells, available, opt)
        visits = b.visits[cells]
        utility = opt.information_weight * value + opt.novelty_weight / (1.0 + visits)
        # Fixed detector in every information variant. Only ranking changes.
        exhausted = not any(available[g.footprint(k)].any() for k in cells)
        stalled = len(self.history) == 12 and len(set(self.history)) <= 5
        if self.goal >= 0 and (
            self.goal == o.pos or self.until < o.t or not available[g.footprint(self.goal)].any()
        ):
            self.goal = -1
            self.retry = o.t + 5
            self.stats["finished_routes"] += 1
        window, phase = divmod(o.t, opt.window)
        due = (stalled or exhausted) if opt.event else phase == opt.window // 2
        if (
            opt.relocation
            and self.goal < 0
            and o.t >= max(7, self.retry)
            and self.last_window != window
            and due
        ):
            self.last_window = window
            self.choose_goal(o, available, float(utility.max()))
        crowd = np.zeros(len(actions))
        for p in b.fresh():
            d = np.abs(g.row[cells] - g.row[p.pos]) + np.abs(g.col[cells] - g.col[p.pos])
            crowd += np.where(d <= 4, 1 / np.maximum(d, 0.5), 0)
        scores = utility - 0.10 * np.minimum(visits, 5) - 0.15 * crowd - 0.02 * (actions == 0)
        if self.goal >= 0:
            route = self.fields.get(self.goal) if opt.graph else taxi(g, self.goal)
            scores[route[cells] > route[cells].min()] = -np.inf
            self.stats["route_ticks"] += 1
        # Consistent deterministic tie-breaking that rotates by agent identity.
        tied = np.flatnonzero(scores == scores.max())
        idx = tied[b.aid % len(tied)]
        goal = self.goal if self.goal >= 0 else int(cells[idx])
        return int(actions[idx]), (goal, o.t + opt.ttl)


class Frontier:
    """Each robot independently solves an assignment using the peers it can see."""

    def __init__(self, fields, stats):
        self.fields, self.stats = fields, stats
        self.goal = -1

    def act(self, o):
        b, g = o.belief, o.geom
        acts = np.flatnonzero(o.valid)
        cells = g.moves[o.pos, acts]
        if o.battery <= o.home[o.pos] * o.move_bound + 18 or not o.valid[1:].any():
            return int(acts[o.home[cells].argmin()]), (-1, -1)
        if self.goal < 0 or b.seen[self.goal] or o.t % 8 == 0:
            frontier = g.free & ~b.seen & (g.graph @ b.seen.astype(np.float32) > 0)
            goals = np.flatnonzero(frontier)
            self.goal = -1
            if len(goals):
                peers = {p.sender: p.pos for p in b.fresh()}
                peers[b.aid] = o.pos
                ids = sorted(peers)
                cost = np.stack([self.fields.get(peers[i])[goals] for i in ids])
                self.stats["assignment_pairs"] += int(cost.size)
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols, strict=True):
                    if ids[i] == b.aid:
                        self.goal = int(goals[j])
        dist = self.fields.get(self.goal)[cells] if self.goal >= 0 else np.zeros(len(acts))
        best = int(acts[np.argmin(dist + 0.01 * np.minimum(20, b.visits[cells]))])
        return best, (self.goal, o.t + 5)


class Team:
    """One persistent state per actor. The only shared cache is immutable map geometry."""

    def __init__(self, method, **kwargs):
        self.method = method
        self.stats = Counter()
        self.fields = None
        self.actors = []
        self.opt = replace(Options(), **(SWITCHES.get(method, {}) | kwargs))
        if method not in ADAPTERS and method not in SWITCHES and method != "frontier":
            raise ValueError(method)

    def act(self, obs):
        if not self.actors:
            self.fields = Fields(obs[0].geom, 96 if self.opt.cache else 0)
            for _ in obs:
                if self.method in ADAPTERS:
                    actor = LocalAdapter(self.method)
                elif self.method == "frontier":
                    actor = Frontier(self.fields, self.stats)
                else:
                    actor = Info(self.opt, self.fields, self.stats)
                self.actors.append(actor)
        pairs = [actor.act(o) for actor, o in zip(self.actors, obs, strict=True)]
        for key, v in self.fields.stats.items():
            self.stats[key] = v
        self.stats["distance_cache_bytes"] = len(self.fields.cache) * 4 * obs[0].geom.n ** 2
        if self.method in ADAPTERS:
            for k in ("event_triggers", "accepted_relocations", "relocation_steps", "candidate_evaluations"):
                self.stats[k] = sum(int(getattr(a.policy, k, 0)) for a in self.actors)
        return [p[0] for p in pairs], [p[1] for p in pairs]
