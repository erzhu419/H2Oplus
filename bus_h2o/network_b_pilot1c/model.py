"""Architecture A, in standardized cost units. The first head prices core welfare."""

import numpy as np
import torch
from torch import nn

from .features import Encoder, LOCAL


def mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())


class ResidualQ(nn.Module):
    def __init__(self, use_quad_prior=True):
        super().__init__()
        self.use_quad_prior = use_quad_prior
        self.vehicle = mlp(7, 32)
        self.trunk = mlp(LOCAL + 64, 64)
        self.value = nn.Linear(64, 4)
        self.difference = nn.Sequential(mlp(64 + (9 if use_quad_prior else 8), 64), nn.Linear(64, 4))
        nn.init.zeros_(self.difference[-1].weight)
        nn.init.zeros_(self.difference[-1].bias)

    def forward(self, local, vehicles, valid, phi, actions, ref):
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
        anchor = delta.gather(1, ref[:, None, None].expand(-1, 1, 4))
        return self.value(h)[:, None, :] + (delta - anchor)


def tensor_batch(rows):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*rows))


@torch.no_grad()
def predict(model, encoded):
    """One real request, with invalid menu slots excluded even for exact ties."""
    inputs = tuple(torch.as_tensor(x).unsqueeze(0) for x in encoded)
    q = model(*inputs)[0].numpy()
    actions, ref = encoded[-2:]
    j = int(np.argmin(np.where(actions >= 0, q[:, 0], np.inf)))
    return int(ref if q[ref, 0] == q[j, 0] else j), q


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
        if self.donor is not None:
            obs, tracker = self.donor(obs, tracker)
        row = self.encoder(obs, self.live, tracker=tracker)
        j, q = predict(self.model, row)
        self.first.setdefault(obs["line"][-2:], q[j].copy())
        return int(row[-2][j])
