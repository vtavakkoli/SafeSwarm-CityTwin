"""Run the repository's original action selectors on a one-robot observable view."""

from types import SimpleNamespace

import numpy as np

from src.agents.bio_swarm_agents import AntSwarmPolicy
from src.agents.ears_v6 import EARSPolicy
from src.agents.ears_v9 import EARSInformationPolicy
from src.environment.city_twin import MOVE_ACTIONS, CityTwinEnvironment

NAMES = ("STAY", "UP", "DOWN", "LEFT", "RIGHT")


class VectorSafe(EARSPolicy):
    """Same single-robot EARS-Safe scores and tie order, vectorized over goal cells."""

    def _select_relocation_goals(self, env, agents, positions):
        if not agents:
            return
        if len(agents) != 1:
            raise ValueError("A local adapter can only choose its own goal")
        aid = agents[0]
        state = env.agents[aid]
        x, y = state.position
        cfg = self.config
        n = env.grid_size
        ix, iy = np.ogrid[:n, :n]
        dist = (abs(ix - x) + abs(iy - y)).astype(float)
        crowd = np.zeros((n, n), float)
        for peer, (px, py) in positions.items():
            if peer != aid:
                separation = np.hypot(ix - px, iy - py)
                crowd += 1 / np.maximum(0.5, separation)
        energy = dist * env.move_energy_cost
        reserve = env.o.home.astype(float).reshape(n, n).T * env.move_energy_cost + 12.0
        score = (
            self._global_utility(env)
            - cfg.global_distance_penalty * dist / n
            - cfg.global_energy_penalty * energy / 100.0
            - cfg.global_congestion_penalty * crowd
            - 10.0 * (energy + reserve > state.battery_level)
        )
        self._relocation_goals[aid] = divmod(int(np.argmax(score)), n)
        self._relocation_until[aid] = env.steps + max(1, cfg.relocation_duration)
        self._cooldown_until[aid] = self._relocation_until[aid] + max(1, cfg.relocation_cooldown)

    def _distance_field(self, env, goal):
        # Original _goal_action only reads current and admissible neighbors.
        o = env.o
        dist = o.geom.distance(goal[1] * env.grid_size + goal[0])
        return {env.xy(k): int(dist[k]) for k in o.geom.moves[o.pos] if k >= 0}

    def _update_negative_field(self, env):
        if self.config.negative_pheromone_weight:
            return super()._update_negative_field(env)
        self._ensure_negative_field(env)


ADAPTERS = {"ant": AntSwarmPolicy, "ears_safe": VectorSafe, "v9": EARSInformationPolicy}


class CommonMask:
    def safe_actions(self, env, agent_id, *args, **kwargs):
        return [name for name in MOVE_ACTIONS if env.o.valid[NAMES.index(name)]]

    def filter_actions(self, env, proposed):
        out = {}
        for aid, a in proposed.items():
            safe = self.safe_actions(env, aid)
            out[aid] = a if a in safe else "STAY" if "STAY" in safe else safe[0]
        return out

    def reset(self):
        pass


class LocalStates(dict):
    """Only self iterates. Peer liveness is inferred from unexpired beacons."""

    def __init__(self, current, positions):
        super().__init__(current)
        self.positions = positions

    def __missing__(self, aid):
        return SimpleNamespace(position=self.positions[aid], done=False)


class View:
    next_position = CityTwinEnvironment.next_position
    cell_to_action = CityTwinEnvironment.cell_to_action
    in_bounds = CityTwinEnvironment.in_bounds

    def __init__(self, o):
        self.grid_size = n = o.geom.n
        self.obstacles = {self.xy(k) for k in np.flatnonzero(~o.geom.free)}
        self.restricted_zones = set()
        self.base_stations = {self.xy(k) for k in o.bases}
        self.sensor_radius = o.geom.radius
        self.max_steps = o.horizon
        self.move_energy_cost = o.move_bound
        self.free = o.geom.free.reshape(n, n).T
        self.agents = {}

    def xy(self, k):
        y, x = divmod(int(k), self.grid_size)
        return x, y

    def get_neighbors(self, cell, include_stay=True):
        return [
            p
            for a in MOVE_ACTIONS
            if include_stay or a != "STAY"
            if self.in_bounds(p := self.next_position(cell, a)) and p not in self.obstacles
        ] or [cell]

    def nearest_base_distance(self, cell):
        return int(self.o.home[cell[1] * self.grid_size + cell[0]])

    def get_positions(self):
        return self.positions

    def refresh(self, o):
        self.o = o
        self.steps = o.t
        b = o.belief
        peer = b.fresh()
        self.positions = {b.aid: self.xy(o.pos), **{p.sender: self.xy(p.pos) for p in peer}}
        # Peers contribute only their last known coordinates. Only self receives an action.
        self.agents = {
            b.aid: SimpleNamespace(
                position=self.xy(o.pos),
                done=False,
                battery_level=o.battery,
                communication_status=bool(peer) or o.team == 1,
            )
        }
        self.agents = LocalStates(self.agents, self.positions)
        n = self.grid_size
        self.visit_counts = b.visits.reshape(n, n).T
        self.uncertainty_map = (~b.seen).reshape(n, n).T.astype(float)
        self.observation_map = b.priority.reshape(n, n).T.astype(float)
        self.pheromone_map = np.minimum(self.visit_counts * 0.2, 2.0)
        self.discovered_missions = {self.xy(k) for k in np.flatnonzero(b.priority)}
        # Populate the existing observable_utils caches in (x,y) order. All sensed
        # nonzero evidence has already been discovered, hence its 0.15 multiplier.
        seen = 1.0 - self.uncertainty_map
        z = np.pad(seen, 1)
        frontier = (z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:]) * 0.25
        novelty = 1.0 / (1.0 + self.visit_counts)
        frontier *= self.uncertainty_map * novelty * self.free
        utility = 1.4 * (self.observation_map * 0.15) + frontier + 0.2 * self.pheromone_map * novelty
        flat = utility.ravel()
        ids = np.flatnonzero(flat > 1e-9)
        top = ids[np.argsort(-flat[ids], kind="stable")[:32]]
        self._observable_frontier_cache_step = o.t
        self._observable_frontier_cache = frontier
        self._observable_guidance_cache = {(o.t, 32): tuple(divmod(int(k), n) for k in top)}


class LocalAdapter:
    def __init__(self, method):
        self.policy = ADAPTERS[method](monitor=CommonMask())
        self.view = None

    def act(self, o):
        if not o.valid[1:].any():
            return 0, (-1, -1)
        if self.view is None:
            self.view = View(o)
        self.view.refresh(o)
        aid = o.belief.aid
        a = self.policy.act(self.view)[aid]
        pos = self.view.next_position(self.view.xy(o.pos), a)
        return NAMES.index(a), (pos[1] * o.geom.n + pos[0], o.t + 2)
