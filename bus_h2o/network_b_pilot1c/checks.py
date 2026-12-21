"""Executable information-set and initialization checks, independent of fresh outcomes."""

from dataclasses import replace

import numpy as np
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest, ServiceTracker, Trip
from .features import Encoder
from .model import Actor, ResidualQ, tensor_batch
from .protocol import OFFLINE, make_tape, own_skip6


def prefix_checks():
    tape = make_tape(*OFFLINE[0])
    cfg = tape.config
    own = Trip("own", "A_EB", 0, cfg.route("A_EB"))
    rival = Trip("other", "B_EB", 180, cfg.route("B_EB"))
    before, after = [], []
    for elapsed in (70, 190):
        other = replace(rival, delay_s=2*(elapsed-115))
        tracker = ServiceTracker(NetworkBManifest(cfg, (own, other), ()), forecast_mode="link_one")
        encoder = Encoder(tracker)
        tracker.launch(other, 180)
        tracker.arrive(other, 0, 186)
        tracker.depart(other, 0, 190, 4)

        def encode(t):
            obs = tracker.observe(own, 2, t, 13, 0)
            return [b"".join(v.tobytes() for v in encoder(obs, live)) for live in (False, True)]

        before.append(encode(255))
        tracker.arrive(other, 1, 190+elapsed, 4)
        after.append(encode(385))
    return dict(future_prefix=before[0] == before[1], restricted=after[0][0] == after[1][0],
                live_responds=after[0][1] != after[1][1])


@torch.no_grad()
def invariants(model):
    tape = make_tape(*OFFLINE[0])
    sim = FastSimulator(tape, forecast_mode="link_one")
    base = sim.run(own_skip6)
    twin = FastSimulator(tape, forecast_mode="link_one")
    fallback = ResidualQ()
    fallback.reference_only = True
    log = twin.run(Actor(twin.tracker, fallback, True))
    rows = []
    sim = FastSimulator(tape, forecast_mode="link_one")
    encoder = Encoder(sim.tracker)

    def trap(obs, tracker):
        raise AssertionError("A restricted actor called the placebo donor")

    guarded = Actor(sim.tracker, model, live=False, donor=trap)
    same_local = True
    while len(rows) < 32:
        obs = sim.next_decision()
        if 2 <= obs["stop_index"] <= 5:
            guarded(obs)
            restricted, live = encoder(obs, False), encoder(obs, True)
            same_local &= restricted[0].tobytes() == live[0].tobytes()
            rows.append(live)
        sim.apply_hold(own_skip6(obs))
    x = tensor_batch(rows)
    reverse = tuple(v.flip(1) if i in (1, 2) else v for i, v in enumerate(x))
    return dict(prefix_checks(), identical_local=same_local, restricted_donor_guard=bool(guarded.first),
                permutation=torch.equal(model(*x), model(*reverse)),
                trace_identity=base == log and sim.manifest == tape)
