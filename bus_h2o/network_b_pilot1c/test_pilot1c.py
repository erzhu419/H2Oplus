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
from .trainer import _targets, behavior_targets, conservative, expectile_loss, exploratory, returns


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


def test_archive_day_guard_precedes_estimation_of_return_scales(monkeypatch):
    from types import SimpleNamespace
    from . import trainer

    data = [SimpleNamespace(day=day) for day in p.OFFLINE_TRAIN_SEEDS for _ in range(2)]
    data[-1].day = p.VAL_SEEDS[0]
    monkeypatch.setattr(trainer, "load_archive", lambda _: data)
    with pytest.raises(ValueError, match="offline training days"):
        trainer.train(42, workers=1)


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


@pytest.mark.parametrize("live", [False, True])
def test_critic_clock_and_stationary_action_differences(live):
    torch.manual_seed(43)
    sim, encoder, obs = _state()
    cfg = sim.tracker.config
    row = encoder(obs, live)
    end = cfg.warmup_seconds + cfg.core_window_seconds
    for now, frac in ((0, 1.), (cfg.warmup_seconds, 1.), (end-cfg.core_window_seconds/2, .5),
                      (end, 0.), (cfg.horizon_s, 0.)):
        clock = encoder(dict(obs, time=now), live)[4]
        np.testing.assert_allclose(clock, [now/cfg.horizon_s, frac])

    # Change the absolute clock alone, preserving relative ETAs, feeder phase,
    # commands and all other causal observations for this decision.
    shifted = (*row[:4], clock, *row[5:])
    model = ResidualQ()
    torch.nn.init.normal_(model.difference[-1].weight)
    model.sd_A.copy_(torch.tensor([12., 6., .01, .5]))
    model.mu.fill_(350.)
    model.sd.fill_(260.)
    x = tensor_batch([row, shifted])
    mean, lower = model.values(x[0], x[4])
    assert not torch.equal(mean[0], mean[1])
    assert not torch.equal(lower[0], lower[1])
    first, d = predict(model, row, scores_only=True)
    second, shifted_d = predict(model, shifted, scores_only=True)
    assert first == second
    np.testing.assert_array_equal(d, shifted_d)
    assert np.any(d[:, 0] != 0)
    q = model(*x)
    v = (model.mu + model.sd * mean).double()
    torch.testing.assert_close(q[:, row[-1]], v, rtol=0, atol=0)
    torch.testing.assert_close(q[0]-v[0], q[1]-v[1], rtol=0, atol=1e-12)
    torch.testing.assert_close(q[0]-v[0], torch.tensor(d).double()*model.sd_A,
                               rtol=1e-5, atol=1e-5)


def test_frozen_expectile_and_replay_targets_in_physical_units():
    from types import SimpleNamespace

    # Negative cost residuals receive more weight for the lower expectile.
    assert expectile_loss(torch.tensor([0.]), torch.tensor([-2.])).item() == 3.
    assert expectile_loss(torch.tensor([0.]), torch.tensor([2.])).item() == 1.
    model = ResidualQ()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.mu.fill_(10.)
        model.sd.fill_(2.)
        model.expectile.bias.fill_(-2.)  # mean = 10, lower expectile = 6
    _, encoder, obs = _state()
    x = tensor_batch([encoder(obs, True)] * 4)
    logs = [SimpleNamespace(costs=np.repeat(np.array(costs)[:, None], 4, axis=1),
                            dt=[600., 1.], actions=[0, 0])
            for costs in ([1., 20.], [2., 4.])]
    decay = np.exp(-1.)
    mc, lower, adv = _targets(model, x, logs)
    np.testing.assert_allclose(mc[:, 0]*2+10, [21., 20., 6., 4.])
    expected = np.array([1+6*(1-decay)+20*decay, 20., 2+6*(1-decay)+4*decay, 4.])
    np.testing.assert_allclose(lower[:, 0]*2+10, expected)
    np.testing.assert_allclose(model.sd_A, expected.std())
    np.testing.assert_allclose(adv[:, 0], (expected-10)/expected.std())
    # Only the new trajectory uses an on-policy trace. The old trajectory
    # uses fresh next-state values, with no bootstrap at either terminal.
    mean, lower, adv = _targets(model, x, logs, new_start=1)
    expected = np.array([7., 20., 2+10*(1-decay)+4*decay, 4.])
    np.testing.assert_allclose(mean[:, 0]*2+10, [11., 20., 6., 4.])
    np.testing.assert_allclose(lower[:, 0]*2+10, expected)
    np.testing.assert_allclose(adv[:, 0] * model.sd_A[0], expected-10)


def test_degraded_online_batches_restore_complete_warm_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from . import trainer

    _, encoder, obs = _state()
    pair = (encoder(obs, False), encoder(obs, True))
    warm = ResidualQ()
    warm.sd_A.fill_(23.)
    path = trainer._checkpoint(warm, tmp_path / "initial.pt")
    scores = iter([7., 10., 9.])
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(trainer, "ONLINE", p.ONLINE[:8])
    monkeypatch.setattr(trainer, "ONLINE_STEPS", 1)
    monkeypatch.setattr(trainer, "_score", lambda *_: next(scores))

    def collect_day(model, name, rng, day, cell, eps):
        assert day in p.ONLINE_TRAIN_SEEDS
        probs = np.zeros((1, 7))
        probs[0, 0] = 1.
        return [(SimpleNamespace(day=day, direction=direction, dt=[1.], observations=[pair],
                                 actions=np.array([0]), costs=np.ones((1, 4)), probs=probs,
                                 total=np.ones(4)), [1]) for direction in ("EB", "WB")]

    monkeypatch.setattr(trainer, "_rollout", collect_day)
    result = trainer._online(("RL1_hybrid", 42, path, None))
    assert result["best_batch"] == 0 and result["validation"] == 7.
    assert [b["replay_decisions"] for b in result["batches"]] == [8, 16]
    restored = trainer._load(result["checkpoint"])
    for key, value in warm.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])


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


def test_fixed_comparisons_require_identical_tapes_and_rerun_learners(monkeypatch):
    from . import evaluate
    day, cell = p.OFFLINE[0]
    monkeypatch.setattr(evaluate.opponents, "ARMS", ("own_skip6",))
    monkeypatch.setattr(evaluate, "_models", {"RL1_hybrid": (ResidualQ(), True)}, raising=False)
    monkeypatch.setattr(evaluate, "_prices", {}, raising=False)
    first = evaluate._trial((day, cell, "primary", None))
    first["arms"]["RL1_hybrid"] = None
    repeated = evaluate._trial((day, cell, "primary", first))
    assert repeated["arms"]["RL1_hybrid"] == first["arms"]["own_skip6"]
    with pytest.raises(ValueError, match="comparator inputs"):
        evaluate._trial((day, cell, "split", first))


def test_delivered_frozen_report():
    import json
    from pathlib import Path
    from .native import ARMS, L0_STUDENT
    from .scorecard import render_markdown
    from .trainer import WARM

    base = Path(__file__).with_name("diagnostics") / "pilot1c_report"
    report = json.loads(base.with_suffix(".json").read_text())
    assert render_markdown(report) == base.with_suffix(".md").read_text()
    assert [t["seed"] for t in report["training"]] == [t["seed"] for t in report["trials"]]
    assert report["aggregate"]["seeds"] in ([42], [42, 43, 44])
    assert report["prices"]["episodes"] == 384
    assert set(report["seed_hashes"]) == {
        "CLOSED_DEV_SEEDS", "OFFLINE_TRAIN_SEEDS", "ONLINE_TRAIN_SEEDS", "VAL_SEEDS",
        "FRESH_PANEL_A", "FRESH_PANEL_B", "PLACEBO_DONOR_SEEDS", "SEALED_CONFIRM_SEEDS",
    }
    for name in ("matched", "L0", "L"):
        grid, scores = report["prices"]["grid"], report["prices"]["costs"][name]
        assert report["prices"][name] == grid[scores.index(min(scores))]
    assert set(report["archives"]) == {"offline", "teacher", "teacher_L0"}
    for archive in report["archives"].values():
        assert archive["days"] == 48 and archive["decisions"] == 21504
    for key, sensor in (("teacher", "L"), ("teacher_L0", "L0")):
        teacher = report["archives"][key]
        assert tuple(x["day"] for x in teacher["days_Y_core"]) == p.OFFLINE_TRAIN_SEEDS
        index = report["prices"]["grid"].index(report["prices"]["matched"])
        assert teacher["Y_core"] == report["prices"]["costs"][sensor][index]
    for training, run in zip(report["training"], report["trials"]):
        assert training["seed"] == run["seed"]
        assert not run["summary"]["fast_violations"]
        assert all(run["summary"]["checks"].values())
        assert all(run["summary"]["bc_checks"].values())
        check = run["summary"]["offline_residuals"]
        assert check["n"] == report["archives"]["offline"]["decisions"]
        fraction = check["n_reference"] / check["n"]
        assert 0 < fraction < 1
        assert check["mean"] == pytest.approx(fraction * check["reference_mean"]
                                              + (1-fraction) * check["other_mean"])
        for name in WARM:
            grid = [r for r in training["offline"] if r["arm"] == name]
            assert {r["alpha"] for r in grid} == {.01, .05}
            assert all(r["steps"] == 10000 and min(r["sd_A"]) > 0 for r in grid)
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
            assert record["steps"] == len(batches) * 150
            np.testing.assert_array_equal([b["replay_decisions"] for b in batches],
                                          np.cumsum([b["decisions"] for b in batches]))
            assert batches[-1]["replay_decisions"] == record["decisions"]
            scores = [record["initial_validation"]] + [b["validation"] for b in batches]
            assert record["best_batch"] == np.argmin(scores)
            assert record["validation"] == min(scores)
            if record["arm"] in WARM:
                assert scores[0] == min(r["validation"] for r in training["offline"]
                                        if r["arm"] == record["arm"])
            np.testing.assert_allclose([b["eps"] for b in batches], np.linspace(.1, .02, len(batches)))
        primary = [r for r in run["fast"] if r["condition"] == "primary"]
        assert len(primary) == 128
        assert {(r["day"], tuple(r["cell"])) for r in primary} == set(
            product(p.FRESH_PANEL_A + p.FRESH_PANEL_B, p.CELLS))
        for row in primary:
            assert len(row["arms"]) == 20
            assert {"BC_MPC_student", "BC_MPC_student_L0"} <= row["arms"].keys()
            for a in ("L", "L0"):
                if report["prices"][a] == report["prices"]["matched"]:
                    assert row["arms"][a+"_MPC_tuned"] == row["arms"][a+"_MPC_matched"]
        shuffle = [r for r in run["fast"] if r["condition"] == "shuffle"]
        assert Counter(r["donor"] for r in shuffle) == {s: 2 for s in p.PLACEBO_DONOR_SEEDS}
        live = run["native"]["trials"]
        assert {(r["day"], tuple(r["cell"]), r["arm"]) for r in live} == set(
            product(p.FRESH_PANEL_A, p.HIGHLIGHTS, ARMS))
        assert len(live) == 48 and run["native"]["summary"]["passed"]
        restricted = run["native_l0"]["trials"]
        assert {(r["day"], tuple(r["cell"]), r["arm"]) for r in restricted} == set(
            product(p.FRESH_PANEL_A, p.HIGHLIGHTS, L0_STUDENT))
        assert len(restricted) == 8 and run["native_l0"]["summary"]["passed"]
        for row in live + restricted:
            assert row["fast_passenger_sha256"] == row["sumo_passenger_sha256"]
            assert row["fast"] == row["sumo"] and row["different_visits"] == 0
        assert run["audit"]["forks"] == 128
        assert all(r["n"] == 1000 for r in run["latency"]["arms"].values())
        for key in ("gates", "bc_gates"):
            assert all(g["status"] in ("PASS", "FAIL") for g in run["summary"][key].values())
        for key in ("Broad", "Stressed", "fixed", "split"):
            group = run["summary"]["groups"][key]
            gain = group["arms"]["BC_MPC_student_L0"]["Y_core"] - group["arms"]["BC_MPC_student"]["Y_core"]
            assert group["contrasts"]["BC live"]["mean"] == pytest.approx(gain)
    trials = report["trials"]
    assert report["aggregate"]["seeds"] == [t["seed"] for t in trials]
    for key in ("gates", "bc_gates"):
        for label, gate in report["aggregate"][key].items():
            statuses = [t["summary"][key][label]["status"] for t in trials]
            assert gate["per_seed"] == statuses
            assert gate["status"] == ("PASS" if all(x == "PASS" for x in statuses) else "FAIL")
    for arm, metrics in report["aggregate"]["groups"]["Broad"]["arms"].items():
        y = [r["summary"]["groups"]["Broad"]["arms"][arm]["Y_core"] for r in trials]
        assert metrics["Y_core"]["mean"] == pytest.approx(np.mean(y))
        if len(trials) > 1:
            assert metrics["Y_core"]["sd"] == pytest.approx(np.std(y, ddof=1))
