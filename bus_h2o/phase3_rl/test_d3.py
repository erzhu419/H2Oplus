"""Regression tests for graph boundaries, masks and directional rewards."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import d3_transit_marl as d3


@pytest.fixture
def batch():
    d3.setup(42)
    local, nodes, phi = torch.randn(3, 19), torch.randn(3, 8, 7), torch.randn(3, 7, 9)
    nodes[:, :4, 2], nodes[:, 4:, 2] = 0., 1.
    nodes[:, 1, 0] = nodes[:, 0, 0] = -5.
    valid = torch.tensor([[True] * 8, [True] * 3 + [False] * 5, [False] * 8])
    menu = torch.tensor([[0, 7, 15, 30, 32, 45, 60],
                         [0, 15, 30, 45, 60, -1, -1],
                         [0, 15, 30, 45, 60, -1, -1]])
    return local, nodes, valid, phi, torch.rand(3, 2), menu, torch.tensor([2, 4, 0])


@pytest.mark.parametrize("name", d3.D3_NAMES)
@torch.no_grad()
def test_deployed_actor_is_permutation_invariant_and_causal(name, batch):
    model = d3.build(name + "_72").eval()
    local, nodes, valid, phi, clock, menu, ref = batch
    p = model.probabilities(batch)
    assert torch.isfinite(p).all() and torch.allclose(p.sum(-1), torch.ones(3))
    assert torch.all(p[menu < 0] == 0.)
    assert torch.all(p[menu >= 0] > 0.)
    order = torch.tensor([6, 3, 0, 7, 1, 2, 4, 5])
    shuffled = model.probabilities((local, nodes[:, order], valid[:, order],
                                    phi, clock, menu, ref))
    assert (shuffled - p).abs().max() < 1e-6
    # No deployment path from the critic clock, invalid tokens or padded actions.
    altered = (local, nodes.masked_fill(~valid.unsqueeze(-1), 200.),
               valid, phi.masked_fill((menu < 0).unsqueeze(-1), 200.),
               torch.full_like(clock, torch.nan), menu, ref)
    assert torch.equal(model.probabilities(altered), p)


def test_critic_includes_every_active_bus_in_one_direction(batch):
    buses = [f"A_EB_{i}" for i in range(6)] + [f"B_EB_{i}" for i in range(7)] + ["B_WB_1"]
    sim = SimpleNamespace(
        now=300., launched=dict.fromkeys(buses, 1.),
        trips={b: SimpleNamespace(line=b[:4]) for b in buses},
        position=dict.fromkeys(buses, 4), riders=dict.fromkeys(buses, ()), visits={})
    obs = dict(bus_id=buses[0], headway_s=360, line="A_EB", stop_index=3, capacity=50)
    nodes = d3._active_nodes(sim, obs, {buses[10]: (280., 30)})
    assert len(nodes) == 13 and nodes[:, 0].sum() == 1 and nodes[:, 1].sum() == 7
    assert nodes[10, 7] == .5
    local, clock = batch[0][:1], batch[4][:1]
    critic = d3.CentralValue(d3.ASYNC)
    mask = torch.ones(1, len(nodes), dtype=torch.bool)
    nodes.requires_grad_()
    v = critic(local, clock, nodes[None], mask)
    v.backward()
    assert torch.all(nodes.grad.abs().sum(-1) > 0.)
    assert torch.allclose(v, critic(local, clock, nodes.flip(0)[None], mask), atol=1e-6)


def test_directional_returns_keep_the_tail_and_price_every_passenger():
    labels = SimpleNamespace(n_core=2, n_bg=6,
                             increments=np.array([[9., 99.], [10., 1.], [2., 5.]]))
    r = d3._welfare(labels)
    np.testing.assert_array_equal(r, [-13., -17.])
    v = np.array([-20., -14.])
    np.testing.assert_array_equal(d3._gae(r, v, trace=1.) + v, [-30., -17.])
    np.testing.assert_array_equal(d3._gae(r, v, trace=0.) + v, [-27., -17.])


def test_regularization_rewards_use_actual_departure_gaps():
    visits = [dict(departure_time=t, arrival_time=t - 30, line="A_EB",
                   headway_s=360, trunk=True, stop_id="EB_trunk0", hold=15)
              for t in (0, 360, 540)]
    q = (0., .2, .3)
    assert d3._regularity(d3.PPO, visits, q)[1] == pytest.approx(-.525)
    assert d3._regularity(d3.ASYNC, visits, q)[1] == pytest.approx(-.0625 - 30/360)
    assert d3._regularity(d3.LI, visits, q)[1] == pytest.approx(-1.03)


@torch.no_grad()
def test_hidden_future_link_delays_cannot_reach_graph_actors():
    d3.setup(42)
    tape = d3.make_tape(*d3.OFFLINE[0])
    changed = replace(tape, trips=tuple(
        replace(t, delay_s=150.) if t.depart_time >= 1000 else t for t in tape.trips))

    def first_event(manifest):
        sim = d3.AccountingSimulator(manifest)
        encoder = d3.Encoder(sim.tracker)
        while True:
            obs = sim.next_decision()
            if obs["stop_index"] in d3.CONTROL_STOPS:
                assert obs["time"] < 1000
                return d3.tensor_batch([encoder(obs, live=True)])
            sim.apply_hold(0)

    x, y = first_event(tape), first_event(changed)
    for method in (d3.ASYNC, d3.LI):
        model = d3.build(method + "_faithful")
        assert torch.equal(model.probabilities(x), model.probabilities(y))


@pytest.mark.parametrize("scores,expected", [([1.] * 5, 168), (list(range(7, 0, -1)), 240)])
def test_cap_and_early_stopping_reuse_the_same_prefix(monkeypatch, scores, expected):
    days = []
    scores = iter(scores)

    def episode(actor, name, day, cell, rng, ledger):
        days.append((day, cell))
        return []

    monkeypatch.setattr(d3, "_episode", episode)
    monkeypatch.setattr(d3, "_update", lambda *args: None)
    monkeypatch.setattr(d3, "validate", lambda *args: next(scores))
    monkeypatch.setattr(d3, "finish", lambda *args: args[-1])
    prefix, extended = d3.train(d3.D3_NAMES[0], 42)
    assert tuple(days) == (d3.OFFLINE + d3.ONLINE + d3.MARL_EXTRA_TRAIN)[:expected]
    assert prefix["episodes"] == 72 and extended["episodes"] == expected
    assert extended["stopped_early"] == (expected < 240)
    assert prefix["history"] == extended["history"][:3]
