"""Discrete D4 controls on the same causal Pilot 1C encoder and actuator.

Q predicts reward, in units of minus 100 core passenger-seconds per rider.
The CQL term logsumexp(Q) - Q_data therefore has the specified cost sign.
Cal-QL floors the non-logged reward estimates by the matching MC return.
One optimizer step is one gradient update, even for a joint multi-head loss.
"""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bus_h2o.network_b_pilot1c.model import ResidualQ, mlp, tensor_batch
from bus_h2o.network_b_pilot1c.offline_data import collect
from .common import Ledger, finish, offline_data, setup, validate
from .protocol_rl import OFFLINE, ONLINE, make_tape


BC, IQL, CQL, CAL = OFFLINE_NAMES = (
    "Behavior_BC", "IQL_offline", "CQL_offline", "CalQL_offline")
SAC, SCRATCH, WSRL, RLPD, ENSEMBLE, QR = ONLINE_NAMES = (
    "SAC_online24", "SAC_scratch72", "WSRL_hybrid", "RLPD_hybrid",
    "Ensemble_SAC_hybrid", "Distributional_QR_hybrid")
STANDARD_NAMES = OFFLINE_NAMES + ONLINE_NAMES
SCALE, HORIZON = 100., 3600.
PRETRAIN, BATCH, UTD = 2000, 64, 4
N_QUANTILES, ENTROPY_FRACTION = 51, .8


class Replay:
    """Complete directional sequences. No return crosses a direction boundary."""

    def __init__(self):
        self.rows = ()

    def __len__(self):
        return len(self.rows[0]) if self.rows else 0

    def append(self, logs):
        xs = tensor_batch([pair[1] for t in logs for pair in t.observations])
        action = torch.from_numpy(np.concatenate([t.actions for t in logs]))
        labels = []
        for t in logs:
            reward = -t.costs[:, 0] / SCALE
            gamma = np.exp(-t.dt / HORIZON)
            gamma[-1] = 0.
            mc = reward.copy()
            for i in range(len(mc)-2, -1, -1):
                mc[i] += gamma[i] * mc[i+1]
            labels.append(np.stack((reward, gamma, mc), axis=1))
        new = (*xs, action, torch.tensor(np.concatenate(labels), dtype=torch.float32))
        self.rows = tuple(torch.cat(pair) for pair in zip(self.rows, new)) if self.rows else new

    def sample(self, prior=0):
        if prior:
            # RLPD uses two equal halves on every update, even as replay grows.
            j = torch.cat((torch.randint(prior, (BATCH//4,)),
                           torch.randint(prior, len(self), (BATCH//4,))))
        else:
            j = torch.randint(len(self), (BATCH,))
        *x, action, labels = (v.index_select(0, j) for v in self.rows)
        reward, gamma, mc = labels.unbind(1)
        nxt = j + (gamma > 0).long()
        future = tuple(v.index_select(0, nxt) for v in self.rows[:-2])
        return x, action, reward, gamma, mc, future


class ParallelLinear(nn.Module):
    """Independent ensemble weights and LayerNorm parameters, batched on CPU."""

    def __init__(self, count, inputs, outputs, norm=True):
        super().__init__()
        limit = inputs ** -.5
        self.weights = nn.Parameter(torch.empty(count, inputs, outputs).uniform_(-limit, limit))
        self.bias = nn.Parameter(torch.empty(count, 1, outputs).uniform_(-limit, limit))
        self.norm = norm
        if norm:
            self.gain = nn.Parameter(torch.ones(count, 1, outputs))
            self.offset = nn.Parameter(torch.zeros(count, 1, outputs))

    def forward(self, x, subset):
        def selected(t):
            return t if subset is None else t.index_select(0, subset)

        w = selected(self.weights)
        if x.ndim == 2:
            x = x.expand(len(w), -1, -1)
        y = torch.baddbmm(selected(self.bias), x, w)
        if self.norm:
            y = F.layer_norm(y, (y.size(-1),))
            y = F.silu(y * selected(self.gain) + selected(self.offset))
        return y


class Standard(nn.Module):
    """Shared ResidualQ token encoder, independent per-action and state heads."""

    def __init__(self, name):
        super().__init__()
        if name not in STANDARD_NAMES:
            raise ValueError(name)
        self.name = name
        base = ResidualQ()
        self.vehicle, self.trunk = base.vehicle, base.trunk
        self.has_actor = name not in (QR, CAL, CQL)
        if self.has_actor:
            self.actor = nn.Sequential(mlp(64+9, 64), nn.Linear(64, 1))
        if name in (WSRL, IQL):
            self.value = nn.Linear(64, 1)
        if name in ONLINE_NAMES and name != QR:
            self.log_temp = nn.Parameter(torch.tensor(math.log(.01)))
        if name != BC:
            self.count = 5 if name in (RLPD, ENSEMBLE) else 1 if name in (QR, CAL, CQL) else 2
            self.outputs = N_QUANTILES if name == QR else 1
            self.critics = nn.ModuleList((
                ParallelLinear(self.count, 64+9, 64),
                ParallelLinear(self.count, 64, 64),
                ParallelLinear(self.count, 64, self.outputs, norm=False)))

    def encode(self, x):
        # Identical masked sum and minimum-ETA tie pooling to ResidualQ.
        local, vehicles, valid = x[:3]
        embeds = self.vehicle(vehicles).double()
        total = (embeds * valid.unsqueeze(-1)).sum(1)
        eta = vehicles[:, :, 0].masked_fill(~valid, torch.inf)
        nearest = (valid & (eta == eta.amin(1, keepdim=True))).unsqueeze(-1)
        pooled = (embeds * nearest).sum(1) / nearest.sum(1).clamp_min(1)
        return self.trunk(torch.cat((local, total.float(), pooled.float()), dim=1))

    def q(self, features, subset=None):
        """Shape [critic, batch, action, quantile]."""
        y = features.flatten(0, 1)
        for layer in self.critics:
            y = layer(y, subset)
        return y.view(len(y), *features.shape[:2], self.outputs)

    def logits(self, features, menu):
        if self.has_actor:
            z = self.actor(features).squeeze(-1)
        else:
            z = self.q(features)[0].mean(-1)
        return z.masked_fill(menu < 0, -torch.inf)

    def probabilities(self, x):
        return self.logits(_join(self.encode(x), x[3]), x[-2]).softmax(1)


def build(name):
    return Standard(name)


def _join(state, phi):
    return torch.cat((state.unsqueeze(1).expand(-1, phi.size(1), -1), phi), dim=2)


def conservative(q, menu, action, mc=None):
    """Exact discrete CQL at unit temperature. Preserve the logged action."""
    data = q.gather(1, action[:, None])
    if mc is not None:
        q = torch.maximum(q, mc[:, None]).scatter(1, action[:, None], data)
    return (q.masked_fill(menu < 0, -torch.inf).logsumexp(1) - data[:, 0]).mean()


def quantile_loss(pred, target):
    """Pair each predicted quantile midpoint with all target atoms."""
    tau = (torch.arange(pred.size(-1), dtype=pred.dtype) + .5) / pred.size(-1)
    delta = target[:, None, :] - pred[:, :, None]
    abs_delta = delta.abs()
    clipped = abs_delta.clamp_max(1.)
    huber = clipped * (abs_delta - .5 * clipped)
    return ((tau[:, None] - (delta.detach() < 0).float()).abs() * huber).mean()


def _soft(logits):
    logs = F.log_softmax(logits, dim=1)
    return logs.exp(), logs.masked_fill(~torch.isfinite(logits), 0.)


def _loss(model, target, batch, method, coefficient, actor_step=True):
    x, a, reward, gamma, mc, future = batch
    h = model.encode(x)
    features = _join(h, x[3])
    menu = x[-2]
    if method == BC:
        return F.cross_entropy(model.logits(features, menu), a)

    i = torch.arange(len(a))
    logged = features[i, a].unsqueeze(1)
    with torch.no_grad():
        nh = target.encode(future)
        nfeat = _join(nh, future[3])
        nmenu = future[-2]
        if method == IQL:
            y = reward + gamma * target.value(nh).squeeze(1)
            old = _join(target.encode(x), x[3])[i, a].unsqueeze(1)
            old_q = target.q(old)[:, :, 0, 0].amin(0)
        elif method in (CQL, CAL, QR):
            atoms = target.q(nfeat)[0]
            best = atoms.mean(-1).masked_fill(nmenu < 0, -torch.inf).argmax(1)
            y = reward[:, None] + gamma[:, None] * atoms[i, best]
        else:
            subset = torch.randperm(model.count)[:2] if method == RLPD else None
            next_q = target.q(nfeat, subset).squeeze(-1).amin(0)
            pi, log_pi = _soft(model.logits(_join(model.encode(future), future[3]), nmenu))
            temperature = model.log_temp.exp()
            y = reward + gamma * (pi * (next_q - temperature * log_pi)).sum(1)

    if method in (CQL, CAL):
        q = model.q(features)[0, :, :, 0]
        return (F.mse_loss(q[i, a], y[:, 0]) +
                coefficient * conservative(q, menu, a, mc if method == CAL else None))
    if method == QR:
        return quantile_loss(model.q(logged)[0, :, 0], y)
    if method == IQL:
        v = model.value(h).squeeze(1)
        residual = old_q - v
        expectile = torch.where(residual >= 0, coefficient, 1 - coefficient)
        w = (3 * residual.detach()).clamp_max(math.log(100.)).exp()
        policy = F.cross_entropy(model.logits(features, menu), a, reduction="none")
        q = model.q(logged)[:, :, 0, 0]
        return ((q-y).square().mean() + (expectile * residual.square()).mean()
                + (w * policy).mean())

    if not actor_step:
        return (model.q(logged)[:, :, 0, 0] - y).square().mean()
    q = model.q(features).squeeze(-1)
    critic = (q[:, i, a] - y).square().mean()
    pi, log_pi = _soft(model.logits(features, menu))
    expected_q = q.detach().mean(0) if method == RLPD else q.detach().amin(0)
    policy = (pi * (temperature * log_pi - expected_q)).sum(1).mean()
    entropy = -(pi * log_pi).detach().sum(1)
    desired = ENTROPY_FRACTION * (menu >= 0).sum(1).float().log()
    return critic + policy + model.log_temp * (entropy - desired).mean()


class Optimizer:
    def __init__(self, model, method, coefficient=None):
        self.model, self.method, self.coefficient = model, method, coefficient
        self.target = deepcopy(model).requires_grad_(False)
        self.params = list(model.parameters())
        self.slow = list(self.target.parameters())
        self.adam = torch.optim.Adam(self.params, lr=3e-4, foreach=True)

    def fit(self, replay, count, ledger, prior=0):
        self.model.train()
        for k in range(count):
            loss = _loss(self.model, self.target, replay.sample(prior), self.method,
                         self.coefficient, self.method != RLPD or (k+1) % UTD == 0)
            self.adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            self.adam.step()
            if self.method != BC:
                with torch.no_grad():
                    torch._foreach_lerp_(self.slow, self.params, .01)
        ledger.updates += count
        return float(loss.detach())


def _rollout(model, assigned, rng, ledger):
    @torch.no_grad()
    def choose(obs, pair, feasible):
        x = tuple(torch.as_tensor(v).unsqueeze(0) for v in pair[1])
        p = model.probabilities(x)[0, :len(feasible)].numpy().astype(np.float64)
        if model.name == QR:
            best = p.argmax()
            p.fill(.1 / len(feasible))
            p[best] += .9
        p /= p.sum()
        return int(rng.choice(feasible, p=p)), p

    logs = []
    model.eval()
    for day, cell in assigned:
        trajectories = collect(make_tape(day, cell), choose)
        vehicle_seconds = round(sum(t.total[3] for t in trajectories) * 3600)
        ledger.add("online", vehicle_seconds, sum(len(t.actions) for t in trajectories))
        logs.extend(trajectories)
    return logs


def train(name, seed):
    """Select on VAL_P3 only, using a fresh online buffer after IQL for WSRL."""
    setup(seed)
    ledger = Ledger()
    replay = Replay()
    if name not in (SAC, SCRATCH):
        replay.append(offline_data(ledger))

    history = []
    best = None
    details = dict(history=history, reward_scale=SCALE, horizon_seconds=HORIZON)

    def compare(stage, **info):
        nonlocal best
        score = validate(model, ledger)
        row = dict(stage=stage, validation=score, updates=ledger.updates, **info)
        history.append(row)
        if best is None or score < details["selected"]["validation"]:
            best = deepcopy(model.state_dict())
            details["selected"] = row

    method = IQL if name == WSRL else name
    if name in OFFLINE_NAMES or name in (WSRL, QR, ENSEMBLE):
        grid = {IQL: (.7, .9), CQL: (.01, .05), CAL: (.01, .05)}.get(method, (None,))
        for coefficient in grid:
            setup(seed)
            model = build(name)
            learner = Optimizer(model, method, coefficient)
            if method == BC:
                loss = learner.fit(replay, PRETRAIN//2, ledger)
                compare("offline", steps=PRETRAIN//2, loss=loss)
            loss = learner.fit(replay, PRETRAIN//2 if method == BC else PRETRAIN, ledger)
            compare("offline", steps=PRETRAIN, loss=loss, coefficient=coefficient)
        model.load_state_dict(best)
    else:
        model = build(name)

    if name in ONLINE_NAMES:
        if name == WSRL:
            replay = Replay()
            details["pretrain_selected"] = details["selected"]
        prior = len(replay) if name == RLPD else 0
        schedule = OFFLINE + ONLINE if name == SCRATCH else ONLINE
        rng = np.random.default_rng(seed)
        learner = Optimizer(model, name)
        details.update(batch_size=BATCH//2 if prior else BATCH, block_days=4,
                       updates_per_decision=UTD if prior else .25)
        if name != QR:
            details.update(critics=model.count, entropy_fraction=ENTROPY_FRACTION)
        for start in range(0, len(schedule), 4):
            logs = _rollout(model, schedule[start:start+4], rng, ledger)
            replay.append(logs)
            n = sum(len(t.actions) for t in logs)
            steps = UTD*n if prior else n//4
            loss = learner.fit(replay, steps, ledger, prior)
            if (start+4) % (len(schedule)//3) == 0:
                compare("online", episodes=start+4, loss=loss)
        model.load_state_dict(best)
    details["validation"] = details["selected"]["validation"]
    return finish(name, seed, model.eval(), ledger, details)
