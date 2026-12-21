"""Tests for the learned controller, direction returns and the locked study contract."""

from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from . import protocol as p
from .checks import invariants
from .features import Encoder
from .model import ResidualQ, predict, tensor_batch
from .trainer import behavior_targets, conservative, exploratory, returns


def test_locked_partitions_and_rotation():
    p.validate_partitions()
    with pytest.raises(ValueError, match="overlap"):
        p.validate_partitions((1, 2), (2, 3))
    assert len(p.CELLS) == 16
    assert Counter(cell for _, cell in p.OFFLINE) == {cell: 3 for cell in p.CELLS}
    assert tuple(d for d, _ in p.OFFLINE) == tuple(range(11001, 11049))
    assert tuple(d for d, _ in p.ONLINE) == tuple(range(11101, 11125))
    assert tuple(d for d, _ in p.VALIDATION) == tuple(range(11201, 11209))
    assert tuple(map(len, (p.FRESH_PANEL_A, p.FRESH_PANEL_B, p.PLACEBO_DONOR_SEEDS))) == (4, 4, 8)
    factorial = set(product((360, 600), (.5, 2.), (.6, 1.)))
    for schedule in (p.VALIDATION, p.ONLINE[:8], p.ONLINE[8:16], p.ONLINE[16:]):
        assert {(h, rho, pressure) for _, (h, _, rho, pressure) in schedule} == factorial
    assert all(a[1][1] != b[1][1] for a, b in zip(p.ONLINE, p.ONLINE[8:]))


def _state(layout="coupled"):
    tape = p.make_tape(*p.OFFLINE[0], layout=layout)
    sim = FastSimulator(tape, forecast_mode="link_one")
    encoder = Encoder(sim.tracker)
    while True:
        obs = sim.next_decision()
        if obs["stop_index"] == 3 and obs["time"] > 2300:
            return sim, encoder, obs
        sim.apply_hold(0)


@pytest.mark.parametrize("layout", ["fixed", "split", "coupled"])
def test_rival_tokens_enabled_and_no_own_contamination(layout):
    sim, encoder, obs = _state(layout)
    assert sim.manifest.config.independent_lanes == (layout == "split")
    if layout != "coupled":
        assert sim.tracker.config.berth_capacity == 4
        assert sim.tracker.config.flexible_share == 0
    masked, live = encoder(obs, False), encoder(obs, True)
    other = ("B" if obs["line"][0] == "A" else "A") + obs["line"][1:]
    for vehicle in sim.tracker.by_line[other]:
        if 3 in sim.tracker.eta[vehicle]:
            sim.tracker.eta[vehicle][3] += 43
    assert (live[1][live[2], 2] == 1).any()
    assert all(np.array_equal(a, b) for a, b in zip(masked, encoder(obs, False)))
    changed = encoder(obs, True)
    np.testing.assert_array_equal(changed[0], live[0])
    assert not np.array_equal(changed[1], live[1])


def test_feature_bytes_hide_hidden_labels_and_future_delays():
    sim, encoder, obs = _state()
    row = encoder(obs, True)
    sim.tracker.config = replace(sim.tracker.config, pressure_multiplier=.2, seed=100)
    other = encoder(dict(obs, delay_s=200, seed=123, regime="unknown", pressure=5), True)
    assert all(v.tobytes() == w.tobytes() for v, w in zip(row, other))


@pytest.mark.parametrize("prior", [True, False])
def test_zero_initial_residual_and_masked_permutation(prior):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ResidualQ(prior)
    sim, encoder, obs = _state()
    row = encoder(obs, True)
    j, q = predict(model, row)
    assert j == row[-1] and row[-2][j] == p.own_skip6(obs)
    assert np.all(q == q[j])
    assert row[3][j, -1] == 0
    torch.nn.init.normal_(model.difference[-1].weight)
    assert all(invariants(model).values())
    x = tensor_batch([row])
    x[2][:, 2:] = False
    q = model(*x)
    x[1][:, 2:] = -54
    torch.testing.assert_close(q, model(*x), rtol=0, atol=0)
    x[3][:, :, -1] += 3
    assert torch.equal(q, model(*x)) == (not prior)


def test_continuation_normalization_and_cql_sign():
    q = torch.tensor([[[1.], [2.], [-100.]], [[3.], [4.], [-50.]]])
    probs = torch.tensor([[.5, .5, 0], [.75, .25, 0]])
    target = behavior_targets(q, probs, torch.tensor([[2.], [6.]]),
                              torch.tensor([False, True]), ([10.], [2.]))
    torch.testing.assert_close(target, torch.tensor([[4.25], [-2.]]))
    menu = torch.tensor([[0, 1, -1], [0, 1, -1]])
    observed = torch.tensor([0, 0])
    assert conservative(q, observed, menu).item() == pytest.approx(np.log1p(np.exp(-1)))
    np.testing.assert_allclose(exploratory(1, 4, .1), [.025, .925, .025, .025])


def test_physical_clock_and_terminal_return():
    c = np.array([[1.], [2.], [8.]])
    q = np.array([[500.], [100.], [40.]])
    trace, mc = returns(c, [0, 600, 999], q)
    y = 2 + 40 * (1-np.exp(-1)) + 8 * np.exp(-1)
    np.testing.assert_allclose(trace[:, 0], [1+y, y, 8])
    np.testing.assert_array_equal(mc[:, 0], [11, 10, 8])


def test_day_pairing_uses_one_observation_per_independent_day():
    from .report import estimate

    rows = [dict(day=day, arms={"cost": value}) for day, value in
            [(2, 3), (1, 4), (1, 6), (2, 1), (1, 5)]]
    result = estimate(rows, lambda a: a["cost"])
    assert result["days"] == [5, 2]
    assert result["mean"] == 3.5
    # The t interval has one degree of freedom despite the five cell rows.
    np.testing.assert_allclose(result["ci95"], [3.5 - 1.5*12.70620474, 3.5 + 1.5*12.70620474])


def test_delivered_frozen_report():
    import json
    from pathlib import Path
    from .native import ARMS
    from .scorecard import render_markdown
    from .trainer import WARM

    base = Path(__file__).with_name("diagnostics") / "pilot1c_report"
    report = json.loads(base.with_suffix(".json").read_text())
    assert render_markdown(report) == base.with_suffix(".md").read_text()
    assert report["prices"]["episodes"] == 384
    assert set(report["seed_hashes"]) == {
        "CLOSED_DEV_SEEDS", "OFFLINE_TRAIN_SEEDS", "ONLINE_TRAIN_SEEDS", "VAL_SEEDS",
        "FRESH_PANEL_A", "FRESH_PANEL_B", "PLACEBO_DONOR_SEEDS", "SEALED_CONFIRM_SEEDS",
    }
    for name in ("matched", "L0", "L"):
        grid, scores = report["prices"]["grid"], report["prices"]["costs"][name]
        assert report["prices"][name] == grid[scores.index(min(scores))]
    for archive in report["archives"].values():
        assert archive["days"] == 48 and archive["decisions"] == 21504
    for training, run in zip(report["training"], report["trials"]):
        assert training["seed"] == run["seed"]
        for name in WARM:
            grid = [r for r in training["offline"] if r["arm"] == name]
            assert {r["alpha"] for r in grid} == {.05, .2}
            best = min(grid, key=lambda r: r["validation"])
            assert training["selected_alpha"][name] == best["alpha"]
            if name == "RL1_hybrid":
                assert best["checkpoint"] == training["checkpoints"]["RL1_offline_only"]
        for record in training["online"]:
            batches = record["batches"]
            expected = p.ONLINE_TRAIN_SEEDS
            if record["arm"] == "RL1_scratch72":
                expected = p.OFFLINE_TRAIN_SEEDS + expected
            assert tuple(day for batch in batches for day in batch["days"]) == expected
            assert record["steps"] == len(batches) * 500
            assert record["best_batch"] == min(batches, key=lambda b: b["validation"])["batch"]
            np.testing.assert_allclose([b["eps"] for b in batches], np.linspace(.1, .02, len(batches)))
        primary = [r for r in run["fast"] if r["condition"] == "primary"]
        assert len(primary) == 128
        assert {(r["day"], tuple(r["cell"])) for r in primary} == set(
            product(p.FRESH_PANEL_A + p.FRESH_PANEL_B, p.CELLS))
        for row in primary:
            assert len(row["arms"]) == 19
            for a in ("L", "L0"):
                if report["prices"][a] == report["prices"]["matched"]:
                    assert row["arms"][a+"_MPC_tuned"] == row["arms"][a+"_MPC_matched"]
        shuffle = [r for r in run["fast"] if r["condition"] == "shuffle"]
        assert Counter(r["donor"] for r in shuffle) == {s: 2 for s in p.PLACEBO_DONOR_SEEDS}
        live = run["native"]["trials"]
        assert {(r["day"], tuple(r["cell"]), r["arm"]) for r in live} == set(
            product(p.FRESH_PANEL_A, p.HIGHLIGHTS, ARMS))
        assert len(live) == 48 and run["native"]["summary"]["passed"]
        for row in live:
            assert row["fast_passenger_sha256"] == row["sumo_passenger_sha256"]
            assert row["fast"] == row["sumo"] and row["different_visits"] == 0
        assert run["audit"]["forks"] == 128
        assert all(r["n"] == 1000 for r in run["latency"]["arms"].values())
        assert all(g["status"] in ("PASS", "FAIL") for g in run["summary"]["gates"].values())
