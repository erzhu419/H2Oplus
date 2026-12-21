"""Shared stationary action differences and clock-aware state values."""

import numpy as np
import torch
from torch import nn

from .features import ACTOR_LOCAL, Encoder, LOCAL


def mlp(inputs, width):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.LayerNorm(width), nn.SiLU(),
        nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
    )


class ResidualQ(nn.Module):
    def __init__(self, use_quad_prior=True):
        super().__init__()
        self.use_quad_prior = use_quad_prior
        self.reference_only = False
        self.vehicle = mlp(7, 32)
        self.trunk = mlp(ACTOR_LOCAL + 64, 64)
        self.mean = nn.Linear(64, 4)
        self.difference = nn.Sequential(mlp(64 + (9 if use_quad_prior else 8), 64), nn.Linear(64, 4))
        # Independent critic parameters keep value gradients out of the actor.
        # Keep the existing actor initialization and minibatch RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.critic = mlp(LOCAL + 2, 64)
            self.expectile = nn.Linear(64, 4)
        for name, initial in (("mu", 0.), ("sd", 1.), ("sd_A", 1.)):
            self.register_buffer(name, torch.full((4,), initial))

    def values(self, local, clock):
        """Return standardized mean and lower-expectile costs."""
        h = self.critic(torch.cat((local, clock), dim=1))
        return self.mean(h), self.expectile(h)

    def advantages(self, local, vehicles, valid, phi, ref):
        """Stationary, reference-centered scores in advantage units."""
        if self.reference_only:
            # A cold batch-zero checkpoint deploys the reference via the tie rule.
            return local.new_zeros((len(local), phi.size(1), 4))
        # Double accumulation makes floating point permutation error negligible.
        embeds = self.vehicle(vehicles).double()
        total = (embeds * valid.unsqueeze(-1)).sum(1)
        eta = vehicles[:, :, 0].masked_fill(~valid, torch.inf)
        nearest = (valid & (eta == eta.amin(1, keepdim=True))).unsqueeze(-1)
        pooled = (embeds * nearest).sum(1) / nearest.sum(1).clamp_min(1)
        h = self.trunk(torch.cat((local, total.float(), pooled.float()), dim=1))
        if not self.use_quad_prior:
            phi = phi[:, :, :8]
        delta = self.difference(torch.cat((h[:, None, :].expand(-1, phi.size(1), -1), phi), dim=2))
        return delta - delta.gather(1, ref[:, None, None].expand(-1, 1, 4))

    def forward(self, local, vehicles, valid, phi, clock, actions, ref):
        """Reconstruct physical Q for every menu slot. Padding is masked at selection."""
        mean, _ = self.values(local, clock)
        d = self.advantages(local, vehicles, valid, phi, ref)
        return (self.mu + self.sd * mean)[:, None, :].double() + self.sd_A * d.double()


def tensor_batch(rows):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*rows))


@torch.no_grad()
def predict(model, encoded, *, scores_only=False):
    """Choose on differences alone, without adding a possibly large baseline."""
    local, vehicles, valid, phi, clock, _, ref = (torch.as_tensor(x).unsqueeze(0) for x in encoded)
    d = model.advantages(local, vehicles, valid, phi, ref)[0].numpy()
    actions, ref = encoded[-2:]
    j = int(np.argmin(np.where(actions >= 0, d[:, 0], np.inf)))
    if d[ref, 0] == d[j, 0]:
        j = int(ref)
    if scores_only:
        return j, d
    mean, _ = model.values(local, clock)
    value = (model.mu + model.sd * mean)[0].numpy()
    return j, value + model.sd_A.numpy() * d.astype(np.float64)


class Actor:
    def __init__(self, tracker, model, live, donor=None):
        self.encoder = Encoder(tracker)
        self.model = model
        self.live = live
        self.donor = donor
        self.first = {}

    def __call__(self, obs):
        if not 2 <= obs["stop_index"] <= 5:
            return 0
        tracker = self.encoder.tracker
        if self.live and self.donor is not None:
            obs, tracker = self.donor(obs, tracker)
        row = self.encoder(obs, self.live, tracker=tracker)
        direction = obs["line"][-2:]
        j, scores = predict(self.model, row, scores_only=direction in self.first)
        if direction not in self.first:
            # At the reference the residual is exactly zero, so this is V_mean.
            self.first[direction] = scores[row[-1]].copy()
        return int(row[-2][j])
