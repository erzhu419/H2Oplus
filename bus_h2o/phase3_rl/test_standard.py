"""Numerical checks for the discrete offline and hybrid objectives."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from . import standard as rl


@pytest.fixture(scope="module")
def directions():
    rl.setup(42)
    return rl.offline_data(rl.Ledger())[:2]


def test_directional_physical_time_and_symmetric_replay(directions):
    replay = rl.Replay()
    east, west = deepcopy(directions)
    for direction, mark in ((east, 1.), (west, 2.)):
        for _, live in direction.observations:
            live[0][0] = mark
    replay.append([east])
    prior = len(replay)
    replay.append([west])
    reward, gamma, mc = replay.rows[-1].T.numpy()
    np.testing.assert_allclose(gamma[:prior-1], np.exp(-east.dt[:-1] / rl.HORIZON))
    for boundary in (prior - 1, len(replay) - 1):
        assert gamma[boundary] == 0 and mc[boundary] == reward[boundary]
    elapsed = np.cumsum(np.r_[0, east.dt[:-1]])
    expected = np.sum(-east.costs[:, 0] / rl.SCALE * np.exp(-elapsed / rl.HORIZON))
    assert mc[0] == pytest.approx(expected)
    current, _, _, _, _, successor = replay.sample(prior)
    assert current[0][:, 0].tolist() == [1.] * 16 + [2.] * 16
    assert torch.equal(current[0][:, 0], successor[0][:, 0])


def test_conservative_cost_sign_mc_floor_and_padding():
    q = torch.tensor([[-5., -3., -1., 1000.]], requires_grad=True)
    menu, action = torch.tensor([[0, 15, 30, -1]]), torch.tensor([0])
    plain = rl.conservative(q, menu, action)
    plain.backward()
    assert plain.item() == pytest.approx(np.log(1 + np.exp(2) + np.exp(4)))
    assert q.grad[0, 0] < 0 < q.grad[0, 1] and q.grad[0, 3] == 0
    q.grad = None
    calibrated = rl.conservative(q, menu, action, torch.tensor([-2.]))
    calibrated.backward()
    assert calibrated.item() == pytest.approx(np.log(1 + np.exp(3) + np.exp(4)))
    assert q.grad[0, 0] < 0 < q.grad[0, 2]
    assert q.grad[0, 1] == q.grad[0, 3] == 0


def test_quantile_huber_asymmetry():
    pred = torch.zeros(1, 51, requires_grad=True)
    loss = rl.quantile_loss(pred, torch.full_like(pred, 2.))
    assert loss.item() == pytest.approx(.75)
    loss.backward()
    assert pred.grad[0, -1] < pred.grad[0, 0] < 0
    assert pred.grad[0, -1] / pred.grad[0, 0] == pytest.approx(101.)


def test_vectorized_ensemble_subset():
    rl.setup(42)
    model = rl.build(rl.RLPD)
    features = torch.randn(5, 7, 73)
    all_q = model.q(features)
    subset = torch.tensor([4, 1])
    assert all_q.shape == (5, 5, 7, 1)
    assert not torch.equal(all_q[1], all_q[4])
    torch.testing.assert_close(model.q(features, subset), all_q[subset])


@pytest.mark.parametrize("name", rl.STANDARD_NAMES)
def test_objectives_train_on_real_causal_decisions(name, directions):
    rl.setup(42)
    replay = rl.Replay()
    replay.append(directions)
    batch = replay.sample()
    x = batch[0]
    model = rl.build(name)
    target = deepcopy(model).requires_grad_(False)
    loss = rl._loss(model, target, batch, name, .7 if name == rl.IQL else .01)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.vehicle[0].weight.grad.norm() > 0
    with torch.no_grad():
        probs = model.probabilities(x)
        assert (x[-2] < 0).any()
        assert not probs[x[-2] < 0].any()
        torch.testing.assert_close(probs.sum(1), torch.ones(len(probs)))
        # Critic-only clocks and dummy token contents must never affect deployment.
        x[4].fill_(float("nan"))
        x[1][~x[2]] = 123.
        torch.testing.assert_close(model.probabilities(x), probs, atol=0., rtol=0.)


@pytest.mark.parametrize("name", rl.STANDARD_NAMES)
def test_budget_selection_and_replay_sources(name, directions, monkeypatch):
    """Exercise full schedules with in-memory doubles for expensive operations."""
    prior_reads, schedule, updates, validations = [], [], [], []

    def archive(ledger):
        prior_reads.append(1)
        return directions

    def rollout(model, assigned, rng, ledger):
        schedule.extend(assigned)
        return directions

    def fit(learner, replay, count, ledger, prior=0):
        updates.append((learner.method, len(replay), count, prior))
        ledger.updates += count
        return 1.

    def validate(model, ledger):
        validations.append(len(validations))
        return float(validations[-1])

    monkeypatch.setattr(rl, "offline_data", archive)
    monkeypatch.setattr(rl, "_rollout", rollout)
    monkeypatch.setattr(rl.Optimizer, "fit", fit)
    monkeypatch.setattr(rl, "validate", validate)
    monkeypatch.setattr(rl, "finish", lambda name, seed, model, ledger, details: details)
    details = rl.train(name, 42)
    assert details["validation"] == min(validations)
    assert len(prior_reads) == int(name not in (rl.SAC, rl.SCRATCH))
    expected = rl.OFFLINE + rl.ONLINE if name == rl.SCRATCH else rl.ONLINE
    assert tuple(schedule) == (expected if name in rl.ONLINE_NAMES else ())
    size = sum(len(t.actions) for t in directions)
    if name == rl.RLPD:
        assert all(count == 4 * size and prior == size for _, _, count, prior in updates)
    if name == rl.WSRL:
        methods = [row[0] for row in updates]
        assert methods[:2] == [rl.IQL, rl.IQL]
        assert methods[2:] == [rl.WSRL] * 6
        assert updates[2][1] == size
        assert updates[-1][1] == size * 6
