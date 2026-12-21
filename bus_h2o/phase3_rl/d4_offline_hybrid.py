"""Package D4. Pilot-matched intercept experiment and standard discrete controls."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bus_h2o.network_b_pilot1c import trainer as pilot
from bus_h2o.network_b_pilot1c.model import ResidualQ, tensor_batch
from .common import Ledger, finish, offline_data, setup, validate
from .protocol_rl import ONLINE

INTERCEPT_NAMES = ("ArchA_intercept_L0", "ArchA_intercept_L1")


class ArchAIntercept(ResidualQ):
    """Only the training regression uses b. Deployment inherits ResidualQ.advantages."""

    def __init__(self):
        super().__init__()
        # Keep pilot initialization and the subsequent sampling stream unchanged.
        with torch.random.fork_rng(devices=[]):
            self.b_psi = nn.Linear(64, 4)
        nn.init.zeros_(self.b_psi.weight)
        nn.init.zeros_(self.b_psi.bias)

    def regression(self, inputs):
        """Expose stationary differences and the nuisance shift from the same trunk."""
        local, vehicles, valid, phi, _, _, ref = inputs
        embeds = self.vehicle(vehicles).double()
        total = (embeds * valid.unsqueeze(-1)).sum(1)
        eta = vehicles[:, :, 0].masked_fill(~valid, torch.inf)
        nearest = (valid & (eta == eta.amin(1, keepdim=True))).unsqueeze(-1)
        pooled = (embeds * nearest).sum(1) / nearest.sum(1).clamp_min(1)
        h = self.trunk(torch.cat((local, total.float(), pooled.float()), dim=1))
        raw = self.difference(torch.cat((h[:, None].expand(-1, phi.size(1), -1), phi), dim=2))
        d = raw - raw.gather(1, ref[:, None, None].expand(-1, 1, 4))
        return d, self.b_psi(h)


def intercept_loss(model, inputs, chosen, targets, j, alpha=None):
    d, shift = model.regression(inputs)
    mean, lower = model.values(inputs[0], inputs[4])
    y_mean, y_lower, y_adv = targets
    loss = F.mse_loss(mean, y_mean[j]) + pilot.expectile_loss(lower, y_lower[j])
    loss = loss + F.mse_loss(shift + d[torch.arange(len(j)), chosen], y_adv[j])
    if alpha is not None:
        loss = loss + alpha * pilot.conservative(d, chosen, inputs[-2])
    return loss


def _update(model, optimizer, x, actions, targets, alpha=None):
    j = torch.randint(len(actions), (pilot.BATCH,))
    inputs = tuple(v.index_select(0, j) for v in x)
    loss = intercept_loss(model, inputs, actions[j], targets, j, alpha)
    pilot._step(loss, optimizer, model)


def _encode(data, live):
    return (tensor_batch([pair[int(live)] for t in data for pair in t.observations]),
            torch.from_numpy(np.concatenate([t.actions for t in data])))


def train_intercept(arm, seed):
    if arm not in INTERCEPT_NAMES:
        raise ValueError(arm)
    ledger = Ledger()
    live = arm.endswith("L1")
    data = offline_data(ledger)
    norm = pilot.normalization(data)
    x, actions = _encode(data, live)
    candidates = []
    best = float("inf")
    for alpha in pilot.ALPHAS:
        setup(seed)
        model = ArchAIntercept()
        model.mu.copy_(torch.as_tensor(norm[0]))
        model.sd.copy_(torch.as_tensor(norm[1]))
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        for step in range(pilot.OFFLINE_STEPS):
            if step % pilot.REFRESH == 0:
                targets = pilot._targets(model, x, data)
            _update(model, optimizer, x, actions, targets, alpha)
            ledger.updates += 1
        score = validate(model, ledger, live)
        candidates.append(dict(alpha=alpha, validation=score,
                               **pilot._reference_check(model, x, data)))
        print(seed, arm, alpha, score, flush=True)
        if score < best:
            best, selected, weights = score, alpha, deepcopy(model.state_dict())

    # Reproduce the pilot's online restart, including the model constructor draw.
    setup(seed)
    model = ArchAIntercept()
    model.load_state_dict(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best = validate(model, ledger, live)
    history = [dict(batch=0, validation=best)]
    best_batch = 0
    replay = []
    name = "RL1_hybrid" if live else "RL0_hybrid"
    for batch, eps in enumerate(np.linspace(.10, .02, len(ONLINE) // 4)):
        start = len(replay)
        for day, cell in ONLINE[4*batch:4*batch+4]:
            logs = pilot._rollout(model, name, rng, day, cell, eps)
            ledger.add("online", 3600 * sum(t.total[3] for t, _ in logs),
                       sum(len(t.actions) for t, _ in logs))
            replay.extend(t for t, _ in logs)
        x, actions = _encode(replay, live)
        targets = pilot._targets(model, x, replay, new_start=start)
        for _ in range(pilot.ONLINE_STEPS):
            _update(model, optimizer, x, actions, targets)
            ledger.updates += 1
        score = validate(model, ledger, live)
        history.append(dict(batch=batch+1, validation=score, epsilon=float(eps),
                            days=[t.day for t in replay[start::2]]))
        if score < best:
            best, best_batch, weights = score, batch+1, deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return finish(arm, seed, model, ledger,
                  dict(validation=best, selected_alpha=selected, best_batch=best_batch,
                       offline=candidates, history=history, normalization=norm))


def train(arm, seed):
    if arm in INTERCEPT_NAMES:
        return train_intercept(arm, seed)
    from .standard import train as train_standard
    return train_standard(arm, seed)
