"""Transit MARL adaptations for the finite Network B holding menu.

Wang & Sun (2020, doi:10.1016/j.trc.2020.102661) motivates joint-action
conditioning. We track the latest observed peer actions instead of predicting
a synchronous vector. Wang & Sun (2021, doi:10.24963/ijcai.2021/60) motivates
asynchronous graph credit assignment. Our event graph includes the entire
active direction. Li et al. (2026, doi:10.1016/j.tre.2025.104603) motivates
graph-aware multi-line control. We adapt continuous control to masked shared
categorical policies and use clipped policy gradients throughout. The
"faithful" labels denote the requested reward families, not exact replications.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import ResidualQ, mlp, tensor_batch

from .common import ARTIFACTS, Ledger, finish, setup, validate
from .protocol_rl import (
    AccountingSimulator, CONTROL_STOPS, MARL_EXTRA_TRAIN, OFFLINE, ONLINE, make_tape,
)

PPO = "WangSun2020_PPO"
ASYNC = "WangSun2021_AsyncGraph"
LI = "Li2026_GraphMultiLine"
D3_NAMES = tuple(f"{method}_{reward}" for method in (PPO, ASYNC, LI)
                 for reward in ("faithful", "welfare"))
CHECKS = (24, 48, 72, 120, 168, 216, 240)
FAITHFUL_CREDIT = "latest_dependent_decision"
REWARDS = {
    PPO: "-abs(front-back)/H - 0.1*hold/60",
    ASYNC: "-variance(front,back)/H^2 - dwell/H",
    LI: ("-abs(front-back)/period - 0.1*queue_pressure at the next event. "
         "Merged departures have period H/2, branch departures H. Pressure is the "
         "mean of total plus absolute interline imbalance in blocked buses and "
         "waiting passenger loads across shared platforms."),
    "welfare": "-(delta Y_core + N_bg/N_core * delta Y_background) by direction",
}


class StopGraph(nn.Module):
    """One round of vehicle -> shared stop -> vehicle message passing.

    Each incoming edge carries relative headway and queue/capacity. The stop
    separately aggregates own and rival messages before broadcasting to both
    lines. Membership travels with the node, independent of its slot.
    """

    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(11, 16), nn.SiLU())
        self.attention = nn.Linear(16, 1)
        self.reply = nn.Sequential(nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 7))

    def forward(self, local, vehicles, valid):
        stop = local[:, None, [0, 1, 10, 4]].expand(-1, vehicles.size(1), -1)
        message = self.edge(torch.cat((vehicles, stop), dim=-1))
        rival = vehicles[:, :, 2].bool()
        active = torch.stack((~rival, rival), dim=1) & valid[:, None, :]
        score = self.attention(message).transpose(1, 2).double()
        # Zero the messages of an absent line, even at the service tail.
        weights = score.masked_fill(~active, -1e30).softmax(-1) * active
        pooled = torch.bmm(weights, message.double()).float().flatten(1)
        reply = self.reply(torch.cat((message, pooled[:, None].expand(
            -1, vehicles.size(1), -1)), dim=-1))
        return vehicles + reply


class TransitActor(nn.Module):
    """The deployed actor has no simulator, history callback or critic input."""

    def __init__(self, method):
        super().__init__()
        base = ResidualQ()
        self.vehicle, self.trunk, self.difference = base.vehicle, base.trunk, base.difference
        self.graph = StopGraph() if method == LI else None

    def logits(self, x):
        local, vehicles, valid, phi, _, menu, _ = x
        nodes = self.graph(local, vehicles, valid) if self.graph is not None else vehicles
        # Identical sum and nearest pools to ResidualQ. Preserve physical ETA
        # for nearest selection regardless of the learned graph messages.
        embeds = self.vehicle(nodes).double()
        total = (embeds * valid.unsqueeze(-1)).sum(1)
        eta = vehicles[:, :, 0].masked_fill(~valid, torch.inf)
        nearest = (valid & (eta == eta.amin(1, keepdim=True))).unsqueeze(-1)
        pool = (embeds * nearest).sum(1) / nearest.sum(1).clamp_min(1)
        h = self.trunk(torch.cat((local, total.float(), pool.float()), dim=1))
        features = torch.cat((h[:, None].expand(-1, phi.size(1), -1), phi), dim=2)
        # Softmax cancels the additive reference term exactly.
        return (-self.difference(features)[:, :, 0]).masked_fill(menu < 0, -torch.inf)

    def probabilities(self, x):
        return self.logits(x).softmax(-1)


def build(arm):
    name = arm.rsplit("_", 1)[0] if arm.endswith(("_72", "_240")) else arm
    if name not in D3_NAMES:
        raise ValueError(f"Unknown transit comparator {arm}")
    return TransitActor(name.rsplit("_", 1)[0])


def _active_nodes(sim, obs, history):
    """Training-only state at the event, with one row per active bus.

    Only past actions are present. The current sampled hold has yet to be
    inserted. No capacity cap, nearest-neighbor truncation or future launches.
    """
    now, h, line = sim.now, obs["headway_s"], obs["line"]
    nodes = []
    for bus, launch in sim.launched.items():
        route = sim.trips[bus].line
        if route[-2:] != line[-2:]:
            continue
        t, a = history.get(bus, (now, 0))
        nodes.append((bus == obs["bus_id"], route != line,
                      (sim.position[bus] - obs["stop_index"]) / 10,
                      (now - launch) / h, len(sim.riders[bus]) / obs["capacity"],
                      bus in sim.visits, bus in history, a / 60, (now - t) / h))
    return torch.tensor(nodes, dtype=torch.float32)


class CentralValue(nn.Module):
    """Condition a local baseline on a joint-action or attention-pooled graph."""

    def __init__(self, method):
        super().__init__()
        self.local = mlp(21, 32)
        self.joint = method == PPO
        if self.joint:
            self.peers = mlp(4, 32)
        else:
            self.peers = mlp(9, 32)
            self.query = nn.Linear(32, 32)
        self.value = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, local, clock, nodes, valid):
        base = self.local(torch.cat((local, clock), 1))
        if self.joint:
            # Exclude the ego action from the joint tracker.
            peers = valid & ~nodes[:, :, 0].bool()
            history = self.peers(nodes[:, :, [1, 6, 7, 8]])
            context = (history.double() * peers.unsqueeze(-1)).sum(1).float()
        else:
            # Star edges link every active vehicle (including ego) to this
            # asynchronous decision. The ego node also provides a self-loop.
            history = self.peers(nodes)
            scores = (history * self.query(base)[:, None]).sum(-1) / 32 ** .5
            weights = scores.masked_fill(~valid, -torch.inf).double().softmax(1)
            context = (weights.unsqueeze(-1) * history.double()).sum(1).float()
        return self.value(torch.cat((base, context), 1)).squeeze(1)


def _pressure(sim, direction):
    """Compare carrier-specific queues, sharing flexible riders equally."""
    cfg = sim.manifest.config
    total = 0.
    for i in range(cfg.n_trunk_stops):
        stop = f"{direction}_trunk{i}"
        q = [0., 0.]
        for bus, _ in sim.blocked.get(stop, ()):
            q[int(sim.trips[bus].line.startswith("B"))] += 1
        for pid in sim.waiting.get(stop, ()):
            lines = sim.people[pid].eligible_lines
            for line in lines:
                q[int(line.startswith("B"))] += 1 / (len(lines) * cfg.bus_capacity)
        total += sum(q) + abs(q[0] - q[1])
    return total / cfg.n_trunk_stops


def _regularity(method, visits, pressure):
    """Charge each two-sided gap to the last decision that can affect it.

    On these single-berth tapes, a stop cannot admit another bus until the
    current one departs. Decisions elsewhere cannot change its local service.
    Endpoints use a nominal gap and need no decision beyond the service tail.
    """
    groups = defaultdict(list)
    rewards = np.zeros(len(visits), dtype=float)
    for i, visit in enumerate(visits):
        key = visit["stop_id"] if method == LI else (visit["line"], visit["stop_id"])
        groups[key].append(i)
    for indices in groups.values():
        indices.sort(key=lambda i: visits[i]["departure_time"])
        for j, i in enumerate(indices):
            visit = visits[i]
            h, t = visit["headway_s"], visit["departure_time"]
            if method == LI and visit["trunk"]:
                h /= 2
            f = t - visits[indices[j-1]]["departure_time"] if j else h
            b = visits[indices[j+1]]["departure_time"] - t if j+1 < len(indices) else h
            if method == PPO:
                rewards[i] -= .1 * visit["hold"] / 60
            elif method == ASYNC:
                rewards[i] -= (t - visit["arrival_time"]) / h
            else:
                # Sampled before the next directional action in _episode.
                next_queue = pressure[i+1] if i+1 < len(pressure) else 0.
                rewards[i] -= .1 * next_queue
            realize_idx = max(indices[max(0, j - 1):j + 2])
            rewards[realize_idx] += (-((f - b) / (2 * h)) ** 2 if method == ASYNC
                                     else -abs(f - b) / h)
    return rewards


def _welfare(labels):
    increments = labels.increments[1:]
    return -(increments[:, 0] + labels.n_bg / labels.n_core * increments[:, 1])


@dataclass
class Stream:
    rows: list
    nodes: list
    actions: list
    logp: list
    rewards: np.ndarray


@torch.no_grad()
def _episode(actor, name, day, cell, rng, ledger):
    method, reward = name.rsplit("_", 1)
    sim = AccountingSimulator(make_tape(day, cell))
    encode = Encoder(sim.tracker)
    history = {}
    records = defaultdict(list)
    while True:
        obs = sim.next_decision()
        if obs is None:
            break
        if obs["stop_index"] not in CONTROL_STOPS:
            sim.apply_hold(0)
            continue
        d = obs["line"][-2:]
        row = encode(obs, live=True)
        x = tuple(torch.as_tensor(t).unsqueeze(0) for t in row)
        p = actor.probabilities(x)[0].double().numpy()
        p /= p.sum()
        j = int(rng.choice(len(p), p=p))
        nodes = _active_nodes(sim, obs, history)
        q = _pressure(sim, d) if method == LI and reward == "faithful" else 0.
        hold = int(row[-2][j])
        history[obs["bus_id"]] = (sim.now, hold)
        sim.apply_hold(hold)
        records[d].append((row, nodes, j, np.log(p[j]), sim.log[-1], q))
    ledger.add("online", sim.bus_seconds, sum(map(len, records.values())))
    streams = []
    for d, labels in sim.intervals().items():
        rows, nodes, actions, logp, visits, queues = zip(*records[d])
        if len(rows) + 1 != len(labels.increments):
            raise AssertionError("Directional event clock mismatch")
        scores = (_welfare(labels) if reward == "welfare"
                  else _regularity(method, visits, queues))
        streams.append(Stream(rows, nodes, actions, logp, scores))
    return streams


def _gae(rewards, values, trace=.95):
    """Undiscounted event-time GAE. Each stream ends at physical drain."""
    advantages = np.empty_like(values)
    future = next_value = 0.
    for i in reversed(range(len(values))):
        future = rewards[i] + next_value - values[i] + trace * future
        advantages[i] = future
        next_value = values[i]
    return advantages


def _update(actor, critic, optimizer, streams, reward_scale, ledger):
    x = tensor_batch([row for s in streams for row in s.rows])
    graphs = [nodes for s in streams for nodes in s.nodes]
    nodes = pad_sequence(graphs, batch_first=True)
    valid = torch.arange(nodes.size(1))[None] < torch.tensor(list(map(len, graphs)))[:, None]
    actions = torch.tensor([a for s in streams for a in s.actions])
    old = torch.tensor([p for s in streams for p in s.logp], dtype=torch.float32)
    with torch.no_grad():
        values = critic(x[0], x[4], nodes, valid)
        chunks = values.split([len(s.rewards) for s in streams])
        advantages = torch.from_numpy(np.concatenate([
            _gae(s.rewards / reward_scale, v.numpy()) for s, v in zip(streams, chunks)]))
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    for _ in range(4):
        for indices in torch.randperm(len(actions)).split(256):
            batch = tuple(t.index_select(0, indices) for t in x)
            logp = actor.logits(batch).log_softmax(-1)
            entropy = -(logp.exp() * logp.masked_fill(batch[-2] < 0, 0.)).sum(1)
            chosen = logp.gather(1, actions[indices, None]).squeeze(1)
            ratio = (chosen - old[indices]).exp()
            adv = advantages[indices]
            surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
            value = critic(batch[0], batch[4], nodes[indices], valid[indices])
            loss = (.5 * (value - returns[indices]).square() - surrogate - .01 * entropy).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for network in (actor, critic):
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            ledger.updates += 1


def train(name, seed, *, prefix=None, stop_at_prefix=False):
    """Save the 72-episode prefix and continue the same on-policy fit to cap."""
    if name not in D3_NAMES:
        raise ValueError("Expected an uncapped D3 method name")
    setup(seed)
    ledger = Ledger()
    method, reward = name.rsplit("_", 1)
    actor, critic = build(name), CentralValue(method)
    optimizer = torch.optim.Adam([dict(params=actor.parameters(), lr=3e-4),
                                  dict(params=critic.parameters(), lr=1e-3)])
    rng = np.random.default_rng(seed)
    history, results = [], []
    best, stale = float("inf"), 0
    schedule = OFFLINE + ONLINE + MARL_EXTRA_TRAIN
    scale = 100. if reward == "welfare" else 1.
    reconstruction = None
    for end in range(4, len(schedule)+1, 4):
        streams = []
        for day, cell in schedule[end-4:end]:
            streams.extend(_episode(actor, name, day, cell, rng, ledger))
        _update(actor, critic, optimizer, streams, scale, ledger)
        if end not in CHECKS:
            continue
        if prefix and end <= 72:
            # The original deployment checkpoint contains no optimizer, critic
            # or RNG. Rebuild these states, reusing all validation rollouts.
            saved = prefix["details"]["history"][len(history)]
            if end != saved["episodes"]:
                raise ValueError("Unexpected prefix validation schedule")
            score = saved["validation"]
        else:
            score = validate(actor, ledger)
        actor.train()
        history.append(dict(episodes=end, validation=score))
        if score < best:
            best, best_at, best_actor, stale = score, end, deepcopy(actor).eval(), 0
        elif end > 72:
            stale += 1
        if prefix and end == 72:
            state = torch.load(ARTIFACTS / prefix["checkpoint"], weights_only=True,
                               map_location="cpu")
            resources = prefix["resources"]
            expected = best_actor.state_dict()
            if (state.keys() != expected.keys()
                    or any(not torch.equal(state[k], expected[k]) for k in state)
                    or best_at != prefix["details"]["best_episode"]
                    or best != prefix["details"]["validation"]
                    or ledger.stages["online"] != resources["stages"]["online"]
                    or ledger.updates != resources["gradient_updates"]):
                raise ValueError("Reconstructed training prefix differs from frozen checkpoint")
            ledger.stages["validation"] = dict(resources["stages"]["validation"])
            reconstruction = dict(episodes=end, gradient_updates=ledger.updates,
                                  wall_s=ledger.record()["wall_s"], verified=True,
                                  sha256=prefix["sha256"])
            results.append(prefix)
            print(seed, name, "verified saved prefix", flush=True)
            continue
        stop = stale >= 2
        if end == 72 or stop or end == len(schedule):
            cap = 72 if end == 72 else 240
            details = dict(validation=best, history=list(history), best_episode=best_at,
                           episodes=end, cap=cap, stopped_early=stop and end < cap,
                           patience_after_72=2, reward=REWARDS[method if reward == "faithful"
                                                           else reward], reward_scale=scale,
                           gae_lambda=.95, clip=.2, epochs=4, minibatch=256,
                           training="on-policy; the 240 row includes the shared 72-day prefix")
            if reconstruction:
                details["reconstruction"] = reconstruction
            if reward == "faithful":
                details["credit_assignment"] = FAITHFUL_CREDIT
            results.append(finish(f"{name}_{cap}", seed, best_actor, deepcopy(ledger), details))
            if cap == 240 or stop_at_prefix:
                break
    return results
