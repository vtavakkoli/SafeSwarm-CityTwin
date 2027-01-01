"""Shared-parameter IPPO, MAPPO and feed-forward QMIX for the V4 simulator.

These are study implementations. Actor inputs are local even during training.
Training, validation and evaluation scenarios have separate seeds and maps.
"""

import argparse
import copy
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .common import DATA, EV, ROOT, digest, put, read, sha
from .maps import load_map, verify
from .world import World

LEARNED = ("ippo", "mappo", "qmix")
WIDTH = 5 * 9 + 7
GAMMA = 0.99


def encode(obs):
    """Team batch. Each row is a function of one local observation."""
    rows = []
    for o in obs:
        b, g = o.belief, o.geom
        peers = b.fresh()
        occupied = [p.pos for p in peers]
        reserved = set()
        for p in peers:
            if p.goal >= 0 and p.until >= o.t:
                reserved.update(g.footprint(p.goal))
        row = [
            o.pos // g.n / g.n,
            o.pos % g.n / g.n,
            o.t / o.horizon,
            o.battery / 100,
            b.aid / max(1, o.team - 1),
            len(peers) / max(1, o.team - 1),
            o.home[o.pos] / g.n,
        ]
        for a, k in enumerate(g.moves[o.pos]):
            if k < 0:
                row.extend([0.0] * 9)
                continue
            cells = g.footprint(k)
            row.extend(
                [
                    1.0,
                    o.valid[a],
                    o.home[k] / g.n,
                    1 / (1 + b.visits[k]),
                    b.seen[k],
                    np.count_nonzero(~b.seen[cells]) / g.footprint_size,
                    b.priority[cells].max(),
                    k in occupied,
                    sum(c in reserved for c in cells) / g.footprint_size,
                ]
            )
        rows.append(row)
    return torch.tensor(np.asarray(rows, np.float32)), torch.tensor(np.stack([o.valid for o in obs]))


def mlp(width, out):
    return nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))


class Mixer(nn.Module):
    """State-conditioned monotone mixing, with a nonlinear hidden layer."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.hyper = mlp(n * WIDTH, n * 32 + 32 + 32 + 1)

    def forward(self, q, x):
        w, b, v, c = self.hyper(x.flatten(1)).split([self.n * 32, 32, 32, 1], -1)
        hidden = nn.functional.elu((w.abs().view(-1, self.n, 32) * q.unsqueeze(-1)).sum(1) + b)
        return (hidden * v.abs()).sum(-1) + c[:, 0]


def masked(actor, x, mask):
    return actor(x).masked_fill(~mask, -1e9)


class Learner:
    def __init__(self, method, n, seed):
        if method not in LEARNED:
            raise ValueError(method)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        self.rng = np.random.default_rng([seed, 812])
        self.method, self.n = method, n
        self.actor = mlp(WIDTH, 5)
        self.ppo = method != "qmix"
        self.trained = 0
        self.updates = 0
        if self.ppo:
            self.value = mlp(WIDTH if method == "ippo" else WIDTH * (n + 1), 1)
        else:
            self.value = Mixer(n)
            self.target = copy.deepcopy(self.actor).eval()
            self.target_mix = copy.deepcopy(self.value).eval()
            self.replay = deque(maxlen=16384)
        self.params = list(self.actor.parameters()) + list(self.value.parameters())
        self.optim = torch.optim.Adam(self.params, lr=3e-4, eps=1e-5)

    def critic(self, x):
        if self.method == "mappo":
            team = x.flatten(-2).unsqueeze(-2).expand(*x.shape[:-1], self.n * WIDTH)
            x = torch.cat([x, team], -1)
        return self.value(x).squeeze(-1)

    @torch.no_grad()
    def sample(self, x, mask, progress):
        scores = masked(self.actor, x, mask)
        if self.ppo:
            pi = Categorical(logits=scores)
            a = pi.sample()
            return a, pi.log_prob(a), self.critic(x)
        explore = torch.rand(self.n) < max(0.05, 1 - 1.5 * progress)
        a = torch.where(explore, torch.multinomial(mask.float(), 1).squeeze(-1), scores.argmax(-1))
        return a, None, None

    def optimize(self, loss):
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.optim.step()
        self.updates += 1
        return float(loss.detach())

    def ppo_update(self, steps, tail):
        x, m, a, old, v, r, done = [torch.stack(t) for t in zip(*steps, strict=True)]
        gae = torch.zeros_like(v)
        with torch.no_grad():
            future = self.critic(tail)
            adv = 0
            for i in reversed(range(len(steps))):
                cont = GAMMA * (1.0 - done[i])
                delta = r[i] + cont * future - v[i]
                adv = delta + cont * 0.95 * adv
                gae[i] = adv
                future = v[i]
            targets = gae + v
            gae = (gae - gae.mean()) / (gae.std(unbiased=False) + 1e-6)
        losses = []
        for _ in range(4):
            for ix in torch.randperm(len(steps)).split(32):
                pi = Categorical(logits=masked(self.actor, x[ix], m[ix]))
                ratio = (pi.log_prob(a[ix]) - old[ix]).exp()
                gain = torch.minimum(ratio * gae[ix], ratio.clamp(0.8, 1.2) * gae[ix])
                error = (self.critic(x[ix]) - targets[ix]).square().mean()
                loss = -gain.mean() + 0.5 * error - 0.01 * pi.entropy().mean()
                losses.append(self.optimize(loss))
        return float(np.mean(losses))

    def q_update(self):
        ix = self.rng.choice(len(self.replay), size=32, replace=False)
        x, a, r, y, m, done = [torch.stack(z) for z in zip(*(self.replay[i] for i in ix), strict=True)]
        q = self.actor(x).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            choice = masked(self.actor, y, m).argmax(-1, keepdim=True)
            nxt = self.target(y).gather(-1, choice).squeeze(-1)
            target = r + GAMMA * (1 - done) * self.target_mix(nxt, y)
        loss = self.optimize(nn.functional.smooth_l1_loss(self.value(q, x), target))
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.actor.state_dict())
            self.target_mix.load_state_dict(self.value.state_dict())
        return loss

    def segment(self, make_world, total, count):
        """One segment, with GAE bootstrapping at nonterminal batch boundaries."""
        losses = []
        steps = []
        if not hasattr(self, "world"):
            self.world = make_world()
            self.obs = self.world.observe()
            self.x, self.mask = encode(self.obs)
        for i in range(count):
            w = self.world
            x, m = self.x, self.mask
            a, lp, v = self.sample(x, m, self.trained / total)
            before = w.discovery(), w.covered.sum(), w.energy.sum(), w.failed.sum()
            w.step(self.obs, a.tolist())
            reward = 100 * (w.discovery() - before[0]) + 0.02 * (w.covered.sum() - before[1])
            reward -= 0.005 * (w.energy.sum() - before[2]) + 2 * (w.failed.sum() - before[3])
            r = torch.tensor(float(reward))
            done = torch.tensor(float(w.done))
            self.trained += 1
            if w.done:
                self.world = make_world()
            self.obs = self.world.observe()
            self.x, self.mask = encode(self.obs)
            if self.ppo:
                steps.append((x, m, a, lp, v, r, done))
                if len(steps) == 128 or i + 1 == count:
                    losses.append(self.ppo_update(steps, self.x))
                    steps = []
            else:
                self.replay.append((x, a, r, self.x, self.mask, done))
                if len(self.replay) >= 32 and self.trained % 4 == 0:
                    losses.append(self.q_update())
        return float(np.mean(losses)) if losses else None


class Greedy:
    def __init__(self, actor):
        self.actor = actor
        self.stats = {}

    @torch.no_grad()
    def act(self, obs):
        x, m = encode(obs)
        a = masked(self.actor, x, m).argmax(-1).tolist()
        return a, [(-1, -1)] * len(obs)


def load_actor(path):
    torch.set_num_threads(1)
    actor = mlp(WIDTH, 5)
    actor.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return Greedy(actor.eval())


def validate(actor, maps, quick):
    controller = Greedy(actor)
    scores = []
    for i, mp in enumerate(maps):
        w = World(
            *mp,
            team=EV["team"],
            horizon=40 if quick else EV["horizon"],
            seed=54141 + i,
            zone=EV["starts"][i % 2],
            network=EV["primary_network"],
        )
        while not w.done:
            obs = w.observe()
            w.step(obs, *controller.act(obs))
        scores.append(w.discovery())
    return float(np.mean(scores))


def identity(root, method, seed, quick):
    train = verify(root, "train")
    val = verify(root, "validation")
    inputs = {p.relative_to(root).as_posix(): sha(p) for _, _, p in train + val}
    scripts = {name: sha(ROOT / "src/v4" / name) for name in ("learn.py", "world.py", "common.py", "maps.py")}
    spec = dict(
        method=method,
        seed=seed,
        team=EV["team"],
        quick=quick,
        ticks=128 if quick else EV["training_ticks"],
        stride=64 if quick else EV["checkpoint_every"],
        data=digest(inputs),
        code=digest(scripts),
        protocol=digest(EV),
        torch=str(torch.__version__),
    )
    return spec, train, val


def model_dir(root, method, seed, quick):
    return root / ("pilot_models" if quick else "models") / method / str(seed)


def check_model(root, method, seed, quick=False):
    d = model_dir(root, method, seed, quick)
    meta = read(d / "training.json")
    spec = identity(root, method, seed, quick)[0]
    history = meta["history"]
    if (
        meta["spec"] != spec
        or not history
        or history[-1]["ticks"] != spec["ticks"]
        or [v["ticks"] for v in history] != list(range(spec["stride"], spec["ticks"] + 1, spec["stride"]))
        or max(history, key=lambda v: v["validation"])["ticks"] != meta["selected"]
        or meta["sha256"] != sha(d / "selected.pt")
        or history[-1]["updates"] < 1
    ):
        raise ValueError(f"Unverified or incompatible checkpoint {d}")
    return d / "selected.pt"


def train(root, method, seed, quick=False):
    spec, train_maps, val_maps = identity(root, method, seed, quick)
    d = model_dir(root, method, seed, quick)
    if (d / "training.json").exists():
        check_model(root, method, seed, quick)
        return read(d / "training.json")
    d.mkdir(exist_ok=True, parents=True)
    maps = [load_map(p) for _, _, p in train_maps]
    val = [load_map(p) for _, k, p in val_maps if k == 0 or not quick]
    rng = np.random.default_rng([seed, 1001])

    def scenario():
        return World(
            *maps[rng.integers(len(maps))],
            seed=int(rng.integers(10**6, 2**31)),
            network=str(rng.choice(EV["networks"])),
            zone=str(rng.choice(EV["starts"])),
            horizon=EV["horizon"],
            team=EV["team"],
        )

    model = Learner(method, EV["team"], seed)
    best = -np.inf
    history = []
    selected = 0
    for _ in range(0, spec["ticks"], spec["stride"]):
        loss = model.segment(scenario, spec["ticks"], spec["stride"])
        score = validate(model.actor, val, quick)
        row = dict(ticks=model.trained, loss=loss, validation=score, updates=model.updates)
        history.append(row)
        print(method, seed, row, flush=True)
        if score > best:
            best = score
            selected = model.trained
            torch.save(model.actor.state_dict(), d / "selected.tmp")
            (d / "selected.tmp").replace(d / "selected.pt")
        put(d / "progress.json", history)
    meta = dict(spec=spec, history=history, selected=selected, sha256=sha(d / "selected.pt"))
    put(d / "training.json", meta)
    check_model(root, method, seed, quick)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--quick", action="store_true", help="Development checks only, excluded from freeze")
    parser.add_argument("--method", choices=LEARNED)
    parser.add_argument("--seed", type=int, choices=EV["training_seeds"])
    args = parser.parse_args()
    for method in [args.method] if args.method else LEARNED:
        for seed in [args.seed] if args.seed else EV["training_seeds"]:
            train(args.root, method, seed, args.quick)


if __name__ == "__main__":
    main()
