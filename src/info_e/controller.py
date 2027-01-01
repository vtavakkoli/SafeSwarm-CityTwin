"""EARS-Info-E. Motor standby is a normal, fully charged V4 WAIT."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.v4.policies import Info, Options, gains, intentions
from src.v4.world import Fields


@dataclass(frozen=True)
class Settings:
    margin: float = 20.0
    return_price: float = 0.06
    spread: float = 0.30
    novelty: float = 0.38
    standby: bool = True
    dock: bool = True
    foresight: float = 0.55
    priority: float = 0.65


class EnergyActor(Info):
    def __init__(self, settings, fields, stats):
        super().__init__(
            Options(priority=settings.priority, threshold=0.04, window=10, travel_discount=0.11),
            fields,
            stats,
        )
        self.cfg = settings
        self.sleep_ticks = 0
        self.awake_until = 0
        self.returning = False

    def power(self, o, sleep):
        # No packet transmission is suppressed or free energy credited.
        if sleep:
            self.stats["standby_ticks"] += 1
            self.stats["sleep_starts"] += int(self.sleep_ticks == 0)
            self.sleep_ticks += 1
        elif self.sleep_ticks:
            self.stats["wakes"] += 1
            self.sleep_ticks = 0
            self.awake_until = o.t + 5

    def act(self, o):
        g, b, cfg = o.geom, o.belief, self.cfg
        self.history.append(o.pos)
        actions = np.flatnonzero(o.valid)
        cells = g.moves[o.pos, actions]
        dist = o.home[cells]
        home = o.home[o.pos]
        slack = o.battery - home * o.move_bound
        if slack <= cfg.margin or o.horizon - o.t <= home + 3:
            self.returning = True
            self.goal = -1
        if not o.valid[1:].any() or (self.returning and home == 0):
            self.power(o, False)
            return int(actions[0]), (-1, -1)

        available = g.free & ~b.seen & ~intentions(o, True)
        gain = gains(o, cells, available, self.opt)
        visits = b.visits[cells]
        # Price the outgoing edge and any added obligation to get home.
        cost = np.where(actions == 0, 0.12 * o.scale, o.move_bound)
        cost += cfg.return_price * np.maximum(0, dist - home) * o.move_bound
        benefit = 2 * gain + cfg.novelty / (1 + visits)
        if cfg.foresight and not self.returning:
            # Marginal gain beyond the next step along the same heading.
            for j, (action, cell) in enumerate(zip(actions, cells, strict=True)):
                onward = g.moves[cell, action]
                if not action or onward < 0 or (2 + o.home[onward]) * o.move_bound + cfg.margin > o.battery:
                    continue
                f = g.footprint(onward)
                first = set(g.footprint(cell))
                extra = sum(available[c] for c in f if c not in first)
                benefit[j] += cfg.foresight * extra / g.footprint_size
        score = benefit / (1 + cost) - 0.15 * np.minimum(visits, 5)
        score[actions == 0] = -np.inf
        # A neighbor's current location matters more than a stale reservation.
        helper = False
        for p in b.fresh(4):
            d = abs(int(g.row[o.pos]) - int(g.row[p.pos])) + abs(int(g.col[o.pos]) - int(g.col[p.pos]))
            if d > 7:
                continue
            nearby = np.abs(g.row[cells] - g.row[p.pos]) + np.abs(g.col[cells] - g.col[p.pos])
            score -= cfg.spread / np.maximum(0.25, nearby) / (o.t - p.tick + 1)
            if p.sender < b.aid and d <= 4 and p.goal >= 0 and p.until >= o.t:
                helper = True

        exhausted = gain.max() == 0
        stalled = len(self.history) == 12 and len(set(self.history)) <= 5
        if self.goal >= 0 and (
            self.goal == o.pos or self.until < o.t or not available[g.footprint(self.goal)].any()
        ):
            self.goal = -1
            self.retry = o.t + 2
        if self.returning:
            # Even mandatory return moves can collect fresh evidence.
            score[dist != dist.min()] = -np.inf
        else:
            window = o.t // self.opt.window
            if (
                self.goal < 0
                and o.t >= max(4, self.retry)
                and window != self.last_window
                and (exhausted or stalled)
            ):
                self.last_window = window
                self.choose_goal(o, available, float(benefit.max()))
            if self.goal >= 0:
                route = self.fields.get(self.goal)[cells]
                score[route > route.min()] = -np.inf
                self.stats["route_ticks"] += 1

        # A lower-ID active peer has priority. Recheck every tick, including
        # while asleep. Never delay the mandatory return or an accepted route.
        sleep = (
            cfg.standby
            and o.valid[0]
            and not self.returning
            and self.goal < 0
            and helper
            and gain.max() <= 1 / g.footprint_size + 1e-6
            and self.sleep_ticks < 3
            and o.t >= self.awake_until
            and slack > cfg.margin + 1
            and o.horizon - o.t > home + 6
        )
        self.power(o, sleep)
        if sleep:
            return 0, (-1, -1)
        tied = np.flatnonzero(score == score.max())
        idx = tied[b.aid % len(tied)]
        goal = self.goal if self.goal >= 0 else int(cells[idx])
        return int(actions[idx]), (goal, o.t + self.opt.ttl)


class EnergyTeam:
    def __init__(self, settings=Settings()):
        self.settings = settings
        self.stats = Counter()
        self.actors = []

    def dock_requests(self):
        return [self.settings.dock and a.returning for a in self.actors]

    def act(self, obs):
        if not self.actors:
            fields = Fields(obs[0].geom)
            self.actors = [EnergyActor(self.settings, fields, self.stats) for _ in obs]
        pairs = [a.act(o) for a, o in zip(self.actors, obs, strict=True)]
        return [p[0] for p in pairs], [p[1] for p in pairs]
