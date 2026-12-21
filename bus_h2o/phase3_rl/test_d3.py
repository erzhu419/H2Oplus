"""Regression tests for graph boundaries, masks and directional rewards."""

from collections import defaultdict
from dataclasses import replace
from math import fsum
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bus_h2o.network_b_pilot1c.arch_b import _directions
from bus_h2o.network_b_pilot1c.protocol import GRID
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
    np.testing.assert_allclose(d3._regularity(d3.PPO, visits, q), [-.025, -.025, -1.025])
    np.testing.assert_allclose(d3._regularity(d3.ASYNC, visits, q),
                               [-30/360, -30/360, -30/360 - .125])
    np.testing.assert_allclose(d3._regularity(d3.LI, visits, q), [-.02, -1.03, -1.])


def _retrospective(method, visits, pressure):
    """Independent pre-fix objective, including the two nominal boundary gaps."""
    groups = defaultdict(list)
    for i, visit in enumerate(visits):
        line = None if method == d3.LI else visit["line"]
        groups[line, visit["stop_id"]].append(i)
    scores = np.empty(len(visits))
    for indices in groups.values():
        # The one berth at each stop precludes passing during service.
        times = np.array([visits[i]["departure_time"] for i in indices])
        assert np.all(np.diff(times) > 0)
        first = visits[indices[0]]
        h = first["headway_s"] / (2 if method == d3.LI and first["trunk"] else 1)
        imbalance = np.diff(np.r_[h, np.diff(times), h]) / h
        if method == d3.ASYNC:
            dwell = times - [visits[i]["arrival_time"] for i in indices]
            scores[indices] = -(imbalance / 2) ** 2 - dwell / h
        else:
            scores[indices] = -np.abs(imbalance)
    if method == d3.PPO:
        scores -= .1 * np.array([v["hold"] for v in visits]) / 60
    if method == d3.LI:
        scores[:-1] -= .1 * np.array(pressure[1:])
    return scores


def _replay(tape, holds):
    """Keep each bus's commands fixed even when a fork changes visit order."""
    sim = d3.AccountingSimulator(tape)
    visits, pressure = [], []
    while (obs := sim.next_decision()) is not None:
        if obs["stop_index"] not in d3.CONTROL_STOPS:
            sim.apply_hold(0)
            continue
        pressure.append(d3._pressure(sim, obs["line"][-2:]))
        sim.apply_hold(holds[obs["bus_id"], obs["stop_index"]])
        visits.append(sim.log[-1])
    return visits, pressure


def _check_fork(method, base, changed, m):
    r, alt = (d3._regularity(method, *run) for run in (base, changed))
    for run, scores in ((base, r), (changed, alt)):
        assert abs(fsum(scores) - fsum(_retrospective(method, *run))) <= 1e-12
    np.testing.assert_array_equal(alt[:m], r[:m])
    if m == len(r) - 1:
        # The critic sees the same state before the terminal hold in both runs.
        values = np.full_like(r, -.25)
        scale = 1.  # All three faithful fits use this reward scale.
        delta = d3._gae(alt / scale, values)[m] - d3._gae(r / scale, values)[m]
        assert abs(delta - (fsum(alt) - fsum(r)) / scale) <= 1e-12
        return delta


def test_seed_44_terminal_hold_credits_both_affected_gaps(monkeypatch):
    d3.setup(44)
    day, cell = d3.OFFLINE[0]
    assert day == 11001
    name = d3.PPO + "_faithful"
    episodes = {}
    regularity = d3._regularity

    def capture(method, visits, pressure):
        episodes[visits[0]["line"][-2:]] = visits, pressure
        return regularity(method, visits, pressure)

    with monkeypatch.context() as patch:
        patch.setattr(d3, "_regularity", capture)
        d3._episode(d3.build(name), name, day, cell, np.random.default_rng(44), d3.Ledger())
    base = episodes["EB"]
    visits, _ = base
    last = visits[-1]
    assert (len(visits) - 1, last["bus_id"], last["decision_time"], last["hold"]) == (
        279, "B_EB_034", 12968, 45)
    holds = {(v["bus_id"], v["stop_index"]): v["hold"] for v in visits}
    holds[last["bus_id"], last["stop_index"]] = 0
    east = dict(_directions(d3.make_tape(day, cell)))["EB"]
    changed = _replay(east, holds)
    assert list(visits[:-1]) == changed[0][:-1]
    old_delta = _retrospective(d3.PPO, *changed) - _retrospective(d3.PPO, *base)
    np.testing.assert_array_equal(np.flatnonzero(old_delta), [273, 279])
    np.testing.assert_allclose(old_delta[[273, 279]], [.125, -.05], rtol=0, atol=1e-12)
    assert _check_fork(d3.PPO, base, changed, 279) == pytest.approx(.075, abs=1e-12)


def test_li_episode_samples_pressure_before_applying_each_hold(monkeypatch):
    d3.setup(44)
    name = d3.LI + "_faithful"
    pressure, regularity = d3._pressure, d3._regularity
    pending = defaultdict(list)

    def sample(sim, direction):
        bus, obs = sim.pending
        assert obs["line"].endswith(direction)
        value = pressure(sim, direction)
        pending[direction].append((bus, sim.now, value))
        return value

    def check(method, visits, queues):
        direction = visits[0]["line"][-2:]
        assert pending.pop(direction) == [(v["bus_id"], v["decision_time"], q)
                                          for v, q in zip(visits, queues)]
        return regularity(method, visits, queues)

    monkeypatch.setattr(d3, "_pressure", sample)
    monkeypatch.setattr(d3, "_regularity", check)
    d3._episode(d3.build(name), name, *d3.OFFLINE[0], np.random.default_rng(44), d3.Ledger())
    assert not pending


@pytest.mark.parametrize("day,cell", d3.OFFLINE)
def test_faithful_credit_is_causal_on_offline_day(day, cell):
    rng = np.random.default_rng(day)
    for direction, tape in _directions(d3.make_tape(day, cell)):
        assert tape.config.berths_per_lane == 1
        holds = {(t.bus_id, stop): int(rng.choice(GRID))
                 for t in tape.trips for stop in d3.CONTROL_STOPS}
        base = _replay(tape, holds)
        visits, pressure = base
        n = len(visits)
        assert n == len(holds)
        # Also target the largest service overlap among the remaining decisions.
        forks = {n // 4, n // 2, n - 1}
        forks.add(max((i for i in range(1, n) if i not in forks),
                      key=lambda i: visits[i - 1]["departure_time"] - visits[i]["decision_time"]))
        for m in sorted(forks):
            visit = visits[m]
            key = visit["bus_id"], visit["stop_index"]
            changed = _replay(tape, {**holds, key: 0 if holds[key] else 60})
            other, queues = changed
            assert len(other) == n and other[m]["hold"] != visit["hold"]
            assert (other[m]["bus_id"], other[m]["stop_index"]) == key
            assert other[:m] == visits[:m], (day, direction, m)
            # Includes pressure[m], which is Li's penalty input at m - 1.
            assert queues[:m+1] == pressure[:m+1]
            for method in (d3.PPO, d3.ASYNC, d3.LI):
                _check_fork(method, base, changed, m)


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
