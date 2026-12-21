"""Tests for the learned controller, direction returns and the locked study contract."""

import json
from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from . import checks
from . import protocol as p
from .checks import invariants
from .features import ACTOR_LOCAL, Encoder, K, K_OWN, LOCAL
from .model import ResidualQ, predict, tensor_batch
from .trainer import _targets, behavior_targets, conservative, expectile_loss, exploratory, returns


@pytest.fixture
def bound_manifest():
    return checks.bind_training(dict(training=[dict(seed=42, normalization=[[0.] * 4, [1.] * 4])]))


def _reject_rehashed(tmp_path, manifest):
    """An internally consistent old fingerprint is still incompatible with the running code."""
    manifest["contract_sha256"] = checks._digest(manifest["encoder_contract"])
    del manifest["training_sha256"]
    manifest["training_sha256"] = checks._digest(manifest)
    path = tmp_path / "training.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incompatible encoder contract"):
        checks.verify_training(path)


def test_encoder_contract_valid_round_trip(tmp_path, bound_manifest):
    path = tmp_path / "training.json"
    path.write_text(json.dumps(bound_manifest, indent=2))
    assert checks.verify_training(path) == bound_manifest
    contract = checks.canonical_encoder_contract()["encoder_contract"]
    assert len(contract["local_fields"]) == 19 and len(contract["token_fields"]) == 7
    assert contract["fixture"]["day"] == 11001
    assert contract["fixture"]["masks"] == ["restricted", "live"]
    assert contract["slots"]["own"] == [0, 4] and contract["slots"]["rival"] == [4, 8]
    assert checks._digest(contract) == bound_manifest["contract_sha256"]


def test_encoder_contract_rejects_historical_mixed_slots(tmp_path, bound_manifest):
    bound_manifest["encoder_contract"]["slots"] = dict(K=8, order="joint top-k by absolute ETA")
    _reject_rehashed(tmp_path, bound_manifest)


def test_encoder_contract_rejects_same_shape_field_reordering(tmp_path, bound_manifest):
    fields = bound_manifest["encoder_contract"]["local_fields"]
    fields[0], fields[1] = fields[1], fields[0]
    _reject_rehashed(tmp_path, bound_manifest)


def test_encoder_contract_rejects_changed_normalization(tmp_path, bound_manifest):
    bound_manifest["encoder_contract"]["normalization"]["sd_floor"] = 1e-4
    _reject_rehashed(tmp_path, bound_manifest)


def test_encoder_contract_rejects_changed_menu(tmp_path, bound_manifest):
    bound_manifest["encoder_contract"]["menu"]["grid"][1] = 10
    _reject_rehashed(tmp_path, bound_manifest)


def test_encoder_contract_rejects_missing_fingerprint_before_loading(tmp_path, bound_manifest, monkeypatch):
    from . import run_pilot1c

    del bound_manifest["contract_sha256"]
    (tmp_path / "training.json").write_text(json.dumps(bound_manifest))
    monkeypatch.setattr(run_pilot1c, "ARTIFACTS", tmp_path)
    monkeypatch.setattr("sys.argv", ["run_pilot1c", "--evaluate-only"])
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("read weights before verification"))
    monkeypatch.setattr(p, "make_tape", lambda *a, **k: pytest.fail("opened evaluation tape"))
    with pytest.raises(ValueError, match="missing or incompatible encoder contract"):
        run_pilot1c.main()


def test_encoder_contract_rejects_modified_digest(tmp_path, bound_manifest):
    bound_manifest["contract_sha256"] = "0" * 64
    path = tmp_path / "training.json"
    path.write_text(json.dumps(bound_manifest))
    with pytest.raises(ValueError, match="incompatible encoder contract"):
        checks.verify_training(path)


def test_encoder_contract_rejects_changed_fitted_scales(tmp_path, bound_manifest):
    bound_manifest["training"][0]["normalization"][1][0] *= 2
    path = tmp_path / "training.json"
    path.write_text(json.dumps(bound_manifest))
    with pytest.raises(ValueError, match="binding"):
        checks.verify_training(path)


@pytest.mark.parametrize("bad", ["{", "null", '{"training":[{}],"encoder_contract":[]}',
                                 '{"training":[{}],"training":[{}]}'])
def test_encoder_contract_rejects_malformed_manifest(tmp_path, bad):
    path = tmp_path / "training.json"
    path.write_text(bad)
    with pytest.raises(ValueError, match="encoder contract"):
        checks.verify_training(path)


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


def test_absolute_selection_then_signed_pooling_with_ties_and_padding():
    sim, encoder, obs = _state()
    tr = sim.tracker
    i, now = obs["stop_index"], obs["time"]
    line = obs["line"]
    other = ("A" if line[0] == "B" else "B") + line[1:]
    for route, offsets in ((line, [5, 10, 10, 15, 20]), (other, [1])):
        tr.last[route, i] = now - 10
        buses = [b for b in tr.by_line[route] if b != obs["bus_id"]]
        for b in buses:
            tr.eta[b].pop(i, None)
        for b, offset in zip(buses, offsets):
            tr.eta[b][i] = now + offset
    row = encoder(obs, True)
    np.testing.assert_allclose(row[1][:, 0] * obs["headway_s"], [5, -10, 10, 10, 1, -10, 0, 0])
    np.testing.assert_array_equal(row[2], [True] * 6 + [False] * 2)
    np.testing.assert_array_equal(row[1][6:], 0.)
    model = ResidualQ().eval()
    x = tensor_batch([row])
    x[1][0, 6:, 0] = -1.  # A more negative invalid offset cannot enter either statistic.
    captured = []
    model.trunk.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    with torch.no_grad():
        model.advantages(*x[:4], x[-1])
        embeds = model.vehicle(x[1]).double()
        total = embeds[:, :6].sum(1).float()
        signed_min = embeds[:, [1, 5]].mean(1).float()
    expected = torch.cat([x[0], total, signed_min], dim=1)
    torch.testing.assert_close(captured[0], expected, rtol=0., atol=0.)


@pytest.mark.parametrize("layout", ["fixed", "split", "coupled"])
def test_rival_tokens_enabled_and_no_own_contamination(layout):
    sim, encoder, obs = _state(layout)
    assert sim.manifest.config.independent_lanes == (layout == "split")
    if layout != "coupled":
        assert sim.tracker.config.berth_capacity == 4
        assert sim.tracker.config.flexible_share == 0
    masked, live = encoder(obs, False), encoder(obs, True)
    assert masked[0].shape == (19,) and masked[0].tobytes() == live[0].tobytes()
    h, cap = obs["headway_s"], obs["capacity"]
    expected = [sum(sim.tracker.local_rates) * h / (2 * cap),
                obs["captive_rate"] * h / cap, obs["arrival_rate"] * h / cap]
    np.testing.assert_array_equal(live[0][16:], np.asarray(expected, dtype=np.float32))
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
    # Keep each row in the same float32 kernel position while varying only
    # the clock. Different batch positions can use different SIMD reductions.
    swapped = (*x[:4], x[4].flip(0), *x[5:])
    swapped_q = model(*swapped)
    residual = q - v[:, None]
    torch.testing.assert_close(residual, swapped_q - swapped_q[:, [row[-1]]], rtol=0, atol=1e-12)
    advantage = model.advantages(*x[:4], x[-1])
    torch.testing.assert_close(residual, advantage.double()*model.sd_A, rtol=0, atol=1e-12)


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
    np.testing.assert_allclose(adv[:, 0], (expected-6)/expected.std(), rtol=2e-7)
    # Only the new trajectory uses an on-policy trace. The old trajectory
    # uses fresh next-state values, with no bootstrap at either terminal.
    mean, lower, adv = _targets(model, x, logs, new_start=1)
    expected = np.array([7., 20., 2+10*(1-decay)+4*decay, 4.])
    np.testing.assert_allclose(mean[:, 0]*2+10, [11., 20., 6., 4.])
    np.testing.assert_allclose(lower[:, 0]*2+10, expected)
    centered = expected - [6., 6., 10., 10.]
    np.testing.assert_allclose(model.sd_A, centered.std())
    np.testing.assert_allclose(adv[:, 0] * model.sd_A[0], centered)


@pytest.mark.parametrize("new_start", [None, 0, 1])
def test_matching_continuation_removes_reference_offset(new_start):
    from types import SimpleNamespace
    from .trainer import _reference_check

    _, encoder, obs = _state()
    row = encoder(obs, True)
    x = tensor_batch([row] * 4)
    model = ResidualQ()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.mean.bias.fill_(48.)
        model.expectile.bias.fill_(20.)
    # The sole cost arrives at the terminal. At the first decision the
    # continuation and terminal cost agree. Use an exactly representable
    # 50/50 mixture to isolate centering from float32 rounding.
    logs = []
    for i in range(2):
        cost = 20. if new_start is None or i < new_start else 48.
        logs.append(SimpleNamespace(actions=np.repeat(row[-1], 2), dt=[600.*np.log(2), 1.],
                                    costs=np.array([[0.] * 4, [cost] * 4])))
    advantage = _targets(model, x, logs, new_start=new_start)[2]
    np.testing.assert_allclose(advantage, 0., atol=1e-8)
    check = _reference_check(model, x, logs, new_start=new_start)
    assert check["n_reference"] == 4
    assert check["reference_mean"] == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize("arm", ["BC_MPC_student", "BC_MPC_student_L0"])
def test_student_validation_selects_earlier_weights_without_stopping(tmp_path, monkeypatch, arm):
    from copy import deepcopy
    from types import SimpleNamespace
    from . import trainer

    _, encoder, obs = _state()
    pair = (encoder(obs, False), encoder(obs, True))
    logs = [SimpleNamespace(observations=[pair], actions=np.array([1]))]
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(trainer, "_training_archive", lambda path: logs)
    monkeypatch.setattr(trainer, "OFFLINE_STEPS", 10)
    monkeypatch.setattr(trainer, "STUDENT_EVERY", 2)
    scores = iter([5., 3., 6., 4., 7.])
    snapshots = []

    def score(model, name):
        assert name == arm
        snapshots.append(deepcopy(model.state_dict()))
        return next(scores)

    monkeypatch.setattr(trainer, "_score", score)
    result = trainer._offline((arm, 42, None, None, ([0.] * 4, [1.] * 4)))
    assert result["steps"] == 10 and result["best_step"] == 4
    assert result["validation"] == 3.
    history = result["validation_history"]
    assert [row["step"] for row in history] == [2, 4, 6, 8, 10]
    assert np.all(np.diff([row["lr"] for row in history]) < 0)
    assert history[-1]["lr"] == pytest.approx(1e-4)
    assert result["ce"] > 0 and 0 <= result["train_acc"] <= 1
    assert sum(result["train_command_counts"].values()) == 1
    restored = trainer._load(result["checkpoint"])
    for key, value in snapshots[1].items():
        assert torch.equal(value, restored.state_dict()[key])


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


@pytest.mark.parametrize("name", ["RL1_online24", "RL1_scratch72"])
def test_cold_initial_rollouts_and_fallback_are_reference_policy(tmp_path, monkeypatch, name):
    from . import trainer
    from .model import Actor

    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(trainer, "OFFLINE", ())
    monkeypatch.setattr(trainer, "ONLINE", p.ONLINE[:4])
    monkeypatch.setattr(trainer, "ONLINE_STEPS", 1)
    monkeypatch.setattr(trainer, "VALIDATION", p.VALIDATION[:1])
    tape = p.make_tape(*p.VALIDATION[0])
    expected = FastSimulator(tape, forecast_mode="link_one").run(p.own_skip6)
    score = trainer._score
    monkeypatch.setattr(trainer, "_score", lambda m, a: score(None, a) if m is None else 1e6)
    result = trainer._online((name, 42, None, ([0.] * 4, [1.] * 4)))
    assert result["initial_validation"] == result["validation"] == expected["Y_core"]
    assert result["reference_only"] and result["best_batch"] == 0
    model = trainer._load(result["checkpoint"])
    sim = FastSimulator(tape, forecast_mode="link_one")
    assert sim.run(Actor(sim.tracker, model, True)) == expected
    data = trainer._rollout(None, name, np.random.default_rng(42), *p.ONLINE[0], .1)
    for trajectory, _ in data:
        for (_, row), probs in zip(trajectory.observations, trajectory.probs):
            n = (row[-2] >= 0).sum()
            np.testing.assert_array_equal(probs[:n], exploratory(row[-1], n, .1))


@pytest.mark.parametrize("prior", [True, False])
def test_standard_initialization_and_masked_permutation(prior):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ResidualQ(prior)
    assert LOCAL == ACTOR_LOCAL == 19
    assert model.trunk[0].in_features == 83 and model.critic[0].in_features == 21
    for block in (model.vehicle, model.trunk, model.difference[0], model.critic):
        assert [type(layer) for layer in block] == [torch.nn.Linear, torch.nn.LayerNorm, torch.nn.SiLU]*2
    _, encoder, obs = _state()
    row = encoder(obs, True)
    received = []
    hook = model.trunk.register_forward_pre_hook(lambda _, args: received.append(args[0][0].numpy()))
    try:
        _, d = predict(model, row, scores_only=True)
    finally:
        hook.remove()
    np.testing.assert_array_equal(received[0][:19], row[0])
    assert np.all(d[row[-1]] == 0.) and np.any(d[:, 0] != 0.)
    assert row[3][row[-1], -1] == 0
    assert all(invariants(model).values())
    assert K == 8 and row[1].shape == (K, 7) and row[2].all()
    batch = tensor_batch([row] * 64)
    # Rotate every token through every slot, then shuffle rows with holes in both halves.
    batch[2][K:, [K_OWN-1, K-1]] = False
    batch[1][:, :2, 0] = -100.
    perm = torch.rand(len(batch[0]), K).argsort(1)
    perm[:K] = (torch.arange(K)[:, None] + torch.arange(K)) % K
    idx = torch.arange(len(perm))[:, None]
    shuffled = (batch[0], batch[1][idx, perm], batch[2][idx, perm], *batch[3:])
    assert (model(*batch) - model(*shuffled)).abs().max().item() < 1e-12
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


@pytest.mark.parametrize("weak_stratum", ["Stressed", "H360", "H600"])
def test_retention_gate_rejects_weak_restricted_twin(weak_stratum):
    from .report import M0, M1, STRATA, TWINS, _retention_gate, summarize

    def summary(restricted_y, live_y):
        costs = {M0: 100., M1: 90.}
        for restricted, live in TWINS.values():
            costs[restricted], costs[live] = restricted_y, live_y
        arms = {arm: dict(Y_core=y, equal_weight=y) for arm, y in costs.items()}
        return summarize([dict(day=day, arms=arms) for day in (1, 2)])

    # A raw gain of 12 against MPC's 10 passes with an anchored gain of exactly 8.
    summaries = dict.fromkeys(STRATA, summary(104., 92.))
    for name in TWINS:
        assert _retention_gate(name, summaries)["status"] == "PASS"
    # Moving both learned costs up one preserves 120% raw retention but leaves only 70% anchored.
    summaries[weak_stratum] = summary(105., 93.)
    for name in TWINS:
        gate = _retention_gate(name, summaries)
        assert gate["status"] == "FAIL"
        assert "raw +4.000000 / +4.000000 / +4.000000" in gate["evidence"]
        assert "anchored" in gate["evidence"] and "-1.000000" in gate["evidence"]


def test_arch_b_rejects_nontraining_jobs_before_sampling(monkeypatch):
    from . import arch_b

    batches = arch_b.schedule()
    assert len(batches) == 3 and all(len(batch) == 8 for batch in batches)
    for batch in batches:
        assert {(h, r, p) for _, (h, _, r, p) in batch} == set(product((360, 600), (.5, 2.), (.6, 1.)))
    assert tuple(job for batch in batches for job in batch) == p.ONLINE
    monkeypatch.setattr(arch_b, "make_tape", lambda *a: pytest.fail("Read an unassigned tape"))
    for day in (*p.FRESH_PANEL_A, *p.FRESH_PANEL_B, *p.VAL_SEEDS, p.OFFLINE[0][0],
                *p.PLACEBO_DONOR_SEEDS):
        with pytest.raises(ValueError, match="assigned ONLINE"):
            arch_b._collect(None, "ArchB_L1", 42, (day, p.ONLINE[0][1]))
    with pytest.raises(ValueError, match="assigned ONLINE"):
        arch_b._collect(None, "ArchB_L1", 42, (p.ONLINE[0][0], p.ONLINE[1][1]))
    monkeypatch.setattr(arch_b, "ONLINE", p.ONLINE[:-1] + p.VALIDATION[:1])
    with pytest.raises(ValueError, match="unique assigned"):
        arch_b.schedule()


def test_all_online_days_cover_64_core_strata():
    from .arch_b import STRATA

    assert STRATA == 8
    expected = set(product(("EB", "WB"), p.CONTROL_STOPS, range(STRATA)))
    for job in p.ONLINE:
        tape = p.make_tape(*job)
        cfg = tape.config
        sim = FastSimulator(tape, forecast_mode="link_one")
        sim.run(p.own_skip6)
        counts = Counter()
        for visit in sim.log:
            slot = int((visit["decision_time"] - cfg.warmup_seconds) * STRATA // cfg.core_window_seconds)
            if 0 <= slot < STRATA and visit["stop_index"] in p.CONTROL_STOPS:
                counts[visit["line"][-2:], visit["stop_index"], slot] += 1
        assert set(counts) == expected and min(counts.values()) >= 2, job


def test_stationary_targets_price_background_and_preserve_exact_reference_and_interior():
    from .arch_b import stationary_targets

    delta = np.array([[[0., 0., 0., 0.], [-2., 9., 0., .02], [-.25, 0., 0., -.1]],
                      [[-1., 0., 0., .03], [0., 0., 0., 0.], [-1., -2., 0., .1]]])
    physical = delta.copy()
    target = stationary_targets(delta, [.5, 2.])
    np.testing.assert_array_equal(delta, physical)
    np.testing.assert_array_equal(target[:, :, 1:], delta[:, :, 1:])
    np.testing.assert_array_equal(target[:, :, 0], [[0., 2.5, -.25], [-1., 0., -5.]])
    np.testing.assert_array_equal(target[[0, 1], [0, 1]], 0.)
    interior = delta[:, :, 1] == 0
    np.testing.assert_array_equal(target[interior], delta[interior])


def test_arch_b_reference_identity_direction_factorization_and_determinism(monkeypatch):
    from . import arch_b
    from .accounting import AccountingSimulator

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ResidualQ()
    torch.nn.init.normal_(model.difference[-1].weight)
    tape = p.make_tape(*p.ONLINE[3])

    def sample(manifest):
        sim = AccountingSimulator(manifest)
        actor = arch_b._Frozen(model, "ArchB_drop", tape, 42, iteration=2)
        encoder = Encoder(sim.tracker)
        while True:
            obs = sim.next_decision()
            if obs["line"].endswith("EB") and obs["stop_index"] == 4 and sim.now >= 6200:
                break
            sim.apply_hold(actor.continuation(encoder, obs))
        row = encoder(obs, actor.live(obs))
        before = len(sim.log), sim.now
        delta, costs, seconds, steps, ratio, prefix = arch_b._fork(sim, encoder, actor, row, "EB")
        assert prefix == sim.bus_seconds + sum(sim.now - t for t in sim.launched.values())
        assert ratio > 0 and np.all(arch_b.stationary_targets(delta, ratio)[row[-1]] == 0.)
        assert before == (len(sim.log), sim.now) and sim.next_decision() == obs
        assert len(costs) == len(p.menu(obs)) == len(seconds) == len(steps)
        assert min(seconds) > 0 and min(steps) > 0
        assert np.all(delta[row[-1]] == 0.)
        assert row[-2][row[-1]] == p.own_skip6(obs)
        np.testing.assert_array_equal(delta[:len(costs)], np.asarray(costs) - costs[row[-1]])
        return row, delta, costs, seconds, steps

    east = dict(arch_b._directions(tape))["EB"]
    joint, first, second = sample(tape), sample(east), sample(east)
    for other in (joint, second):
        for a, b in zip(first[0], other[0]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(first[1], other[1])
        np.testing.assert_array_equal(first[2], other[2])
    assert first[3:] == second[3:]
    assert any(np.any(d) for d in first[1])

    monkeypatch.setattr(arch_b, "UPDATES", 6)
    monkeypatch.setattr(arch_b, "VALIDATE_EVERY", 2)
    row, delta = first[:2]
    base = [(*tensor_batch([(row[0], row[4])] * 2), torch.tensor([[1., 2., 3., 4.], [0.] * 4]))]

    def fit():
        torch.manual_seed(43)
        candidate = ResidualQ()
        saved = []

        def validate(model, name):
            saved.append({k: v.clone() for k, v in model.state_dict().items()})
            return dict(validation=[4., 1., 2.][len(saved)-1], validation_episodes=8,
                        validation_vehicle_seconds=123, validation_decision_steps=12)

        monkeypatch.setattr(arch_b, "_validate", validate)
        result = arch_b._fit(candidate, [([(row,)], [delta])] * 3, base, "ArchB_L1")
        assert result["sampling_weights"] == [.25, .5, 1.]
        assert result["best_step"] == 4 and result["validation_episodes"] == 24
        assert all(torch.equal(value, saved[1][k]) for k, value in candidate.state_dict().items())
        return candidate.state_dict()

    a, b = fit(), fit()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_arch_b_restricted_continuation_uses_no_live_channel():
    from .arch_b import _Frozen

    tape = p.make_tape(*p.ONLINE[0])
    sim = FastSimulator(tape, forecast_mode="link_one")
    encoder = Encoder(sim.tracker)
    actor = _Frozen(ResidualQ(), "ArchB_L0", tape, 42, iteration=1)
    while True:
        obs = sim.next_decision()
        if obs["stop_index"] in p.CONTROL_STOPS:
            break
        sim.apply_hold(0)
    assert actor.continuation(encoder, obs) == p.own_skip6(obs)
    model = ResidualQ()
    torch.nn.init.normal_(model.difference[-1].weight)
    actor = _Frozen(model, "ArchB_L0", tape, 42, iteration=2)
    masks = []

    def record(obs, live):
        masks.append(live)
        return encoder(obs, live)

    assert actor.continuation(record, obs) in p.menu(obs)
    assert masks == [False]


def test_arch_b_loss_uses_all_valid_heads_and_ignores_padding():
    from .arch_b import _actor_loss

    _, encoder, obs = _state()
    row = encoder(obs, True)
    inputs = tensor_batch([row])
    valid = inputs[-2][0] >= 0
    assert 5 <= int(valid.sum()) < 7
    model = ResidualQ()
    # Isolate the exact loss weights with flat predictions in this fixture.
    torch.nn.init.zeros_(model.difference[-1].weight)
    targets = torch.zeros((1, 7, 4))
    # Equal core costs give zero weight to the softmin term. Check the
    # physical vector regression on each remaining head and all menu slots.
    targets[0, valid, 1:] = 1.
    targets[0, row[-1], :] = 0.
    targets[0, ~valid] = 1e5
    n = valid.sum().item()
    expected = .1 * (n-1) / n
    assert _actor_loss(model, inputs, targets).item() == pytest.approx(expected)
    targets[0, 0 if row[-1] != 0 else 1, 0] = -1.
    loss = _actor_loss(model, inputs, targets)
    assert loss.item() == pytest.approx(expected + 1 / n + .1*np.log(n))
    loss.backward()
    grad = model.difference[-1].weight.grad
    assert torch.isfinite(grad).all() and grad[0].abs().sum() > 0


def test_fixed_comparisons_require_identical_tapes_and_rerun_learners(monkeypatch):
    from . import evaluate
    day, cell = p.OFFLINE[0]
    monkeypatch.setattr(evaluate.opponents, "ARMS", ("own_skip6",))
    monkeypatch.setattr(evaluate, "_models", {"RL1_hybrid": (ResidualQ(), True)}, raising=False)
    monkeypatch.setattr(evaluate, "_prices", {}, raising=False)
    first = evaluate._trial((day, cell, "primary", None))
    expected = first["arms"]["RL1_hybrid"]
    first["arms"]["RL1_hybrid"] = None
    repeated = evaluate._trial((day, cell, "primary", first))
    assert repeated["arms"]["RL1_hybrid"] == expected
    with pytest.raises(ValueError, match="comparator inputs"):
        evaluate._trial((day, cell, "split", first))


def test_delivered_frozen_report():
    import json
    from pathlib import Path
    from .native import ARMS
    from .report import M0, M1, PREFIX, STRATA, TWINS, comparable_metrics
    from .scorecard import render_markdown
    from .trainer import WARM

    base = Path(__file__).with_name("diagnostics") / "pilot1c_report"
    report = json.loads(base.with_suffix(".json").read_text())
    assert render_markdown(report) == base.with_suffix(".md").read_text()
    assert [t["seed"] for t in report["training"]] == [t["seed"] for t in report["trials"]]
    assert report["aggregate"]["seeds"] in ([42], [42, 43, 44])
    if len(report["training"]) == 3:
        comparison = report["round_comparison"]
        assert comparison["round3e"] == comparable_metrics(report)
        assert comparison["round3c"] == json.loads(base.with_name("round3c_baseline.json").read_text())
        assert comparison["round3c"]["seed_hashes"] == report["seed_hashes"]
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
        assert archive["local_shape"] == [21504, 2, 19] and archive["identical_local"]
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
        assert all(run["summary"]["arch_b_checks"].values())
        check = run["summary"]["offline_residuals"]
        assert check["n"] == report["archives"]["offline"]["decisions"]
        fraction = check["n_reference"] / check["n"]
        assert 0 < fraction < 1
        assert check["mean"] == pytest.approx(fraction * check["reference_mean"]
                                              + (1-fraction) * check["other_mean"])
        assert check["reference_mismatched_mean"] == pytest.approx(
            check["reference_mean"] + check["reference_expectile_minus_mean"], abs=1e-10)
        for name in WARM:
            grid = [r for r in training["offline"] if r["arm"] == name]
            assert {r["alpha"] for r in grid} == {.01, .05}
            assert all(r["steps"] == 10000 and min(r["sd_A"]) > 0 for r in grid)
            best = min(grid, key=lambda r: r["validation"])
            assert training["selected_alpha"][name] == best["alpha"]
            if name == "RL1_hybrid":
                assert best["checkpoint"] == training["checkpoints"]["RL1_offline_only"]
                assert best["reference_mean"] == check["reference_mean"]
        for student in (r for r in training["offline"] if r["alpha"] is None):
            assert student["ce"] > 0 and 0 <= student["train_acc"] <= 1
            assert sum(student["train_command_counts"].values()) == 21504
            choices = student["validation_history"]
            assert [v["step"] for v in choices] == list(range(2000, 10001, 2000))
            assert choices[-1]["lr"] == pytest.approx(1e-4)
            winner = min(choices, key=lambda v: v["validation"])
            assert (student["validation"], student["best_step"]) == (winner["validation"], winner["step"])
        for arm in training["arch_b"]:
            rounds = arm["iterations"]
            assert tuple(day for r in rounds for day in r["days"]) == p.ONLINE_TRAIN_SEEDS
            assert [r["buffer_states"] for r in rounds] == [512, 1024, 1536]
            winner = min(rounds, key=lambda r: r["validation"])
            assert (arm["best_iteration"], arm["best_step"], arm["validation"]) == (
                winner["iteration"], winner["best_step"], winner["validation"])
            assert arm["checkpoint"] == training["checkpoints"][arm["arm"]]
            for r in rounds:
                assert r["steps"] == 3000 and r["reference_abs_max"] == 0
                assert r["fork_states"] == 512 and 5*512 <= r["suffixes"] <= 7*512
                assert all(d["fork_states"] == 64 for d in r["resources"])
                assert [x["slot"] for x in r["welfare_by_slot"]] == list(range(8))
                for slot in r["welfare_by_slot"]:
                    assert 0 <= slot["different_hold"] <= slot["background_affected"] <= slot["states"] == 64
                choices = r["validation_history"]
                assert [v["step"] for v in choices] == [1000, 2000, 3000]
                winner = min(choices, key=lambda v: v["validation"])
                assert (r["best_step"], r["validation"]) == (winner["step"], winner["validation"])
                if arm["arm"] == "ArchB_drop":
                    assert 0 < r["live_states"] < r["fork_states"]
                else:
                    assert r["live_states"] == (0 if arm["arm"] == "ArchB_L0" else 512)
                for key in ("decision_steps", "vehicle_seconds"):
                    assert r[key] == r["base_"+key] + r["suffix_"+key]
                assert r["equivalent_episodes"] == pytest.approx(sum(
                    1 + d["suffix_vehicle_seconds"]/d["base_vehicle_seconds"] for d in r["resources"]))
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
            assert record["reference_only"] == (record["arm"] not in WARM and record["best_batch"] == 0)
            if record["arm"] in WARM:
                assert scores[0] == min(r["validation"] for r in training["offline"]
                                        if r["arm"] == record["arm"])
            np.testing.assert_allclose([b["eps"] for b in batches], np.linspace(.1, .02, len(batches)))
        primary = [r for r in run["fast"] if r["condition"] == "primary"]
        assert len(primary) == 128
        assert {(r["day"], tuple(r["cell"])) for r in primary} == set(
            product(p.FRESH_PANEL_A + p.FRESH_PANEL_B, p.CELLS))
        for row in primary:
            assert len(row["arms"]) == 25
            assert {"BC_MPC_student", "BC_MPC_student_L0", "ArchB_L0", "ArchB_L1",
                    "ArchB_plain", "ArchB_drop_L0", "ArchB_drop_L1"} <= row["arms"].keys()
            for a in ("L", "L0"):
                if report["prices"][a] == report["prices"]["matched"]:
                    assert row["arms"][a+"_MPC_tuned"] == row["arms"][a+"_MPC_matched"]
        shuffle = [r for r in run["fast"] if r["condition"] == "shuffle"]
        assert Counter(r["donor"] for r in shuffle) == {s: 2 for s in p.PLACEBO_DONOR_SEEDS}
        for row in shuffle:
            expected = {360: 560, 600: 336}[row["cell"][0]]
            assert row["own_token_checks"] == {live: expected for _, live in TWINS.values()}
        live = run["native"]["trials"]
        assert {(r["day"], tuple(r["cell"]), r["arm"]) for r in live} == set(
            product(p.FRESH_PANEL_A, p.HIGHLIGHTS, ARMS))
        assert len(live) == 72 and run["native"]["summary"]["passed"]
        for row in live:
            assert row["fast_passenger_sha256"] == row["sumo_passenger_sha256"]
            assert row["fast"] == row["sumo"] and row["different_visits"] == 0
        for audit in (run["audit"], run["audit_b"]):
            assert audit["forks"] == 128
            rows = audit["fork_rows"]
            for r in rows:
                assert r["actual_stationary"] == pytest.approx(r["actual"] + r["bg_ratio"] * r["delta_bg"])
            for prefix, field in (("", "actual"), ("stationary_", "actual_stationary")):
                actual = np.array([r[field] for r in rows])
                pred = np.array([r["predicted"] for r in rows])
                assert audit[prefix+"paired_mae"] == pytest.approx(np.mean(abs(actual - pred)))
                beneficial, harmful = actual < -.05, actual > .05
                accuracy = ((pred[beneficial] < 0).mean() + (pred[harmful] >= 0).mean()) / 2
                assert audit[prefix+"balanced_accuracy"] == pytest.approx(accuracy)
        assert all(r["n"] == 1000 for r in run["latency"]["arms"].values())
        for key in ("gates", "bc_gates", "arch_b_gates"):
            assert all(g["status"] in ("PASS", "FAIL") for g in run["summary"][key].values())
        for name, (restricted, live) in TWINS.items():
            summary = run["summary"]
            passed = True
            for group in STRATA:
                y = {arm: scores["Y_core"] for arm, scores in summary["groups"][group]["arms"].items()}
                mpc = y[M0] - y[M1]
                raw = y[restricted] - y[live]
                anchored = min(y[restricted], y[M0]) - y[live]
                passed &= mpc > 0 and raw >= .8 * mpc and anchored >= .8 * mpc
            gate = summary[PREFIX[name]+"gates"]["Numerical 80% retention"]
            assert gate["status"] == ("PASS" if passed else "FAIL")
            assert summary[PREFIX[name]+"checks"]["restricted_donor_guard"]
        for key in ("Broad", "Stressed", "fixed", "split"):
            group = run["summary"]["groups"][key]
            gain = group["arms"]["BC_MPC_student_L0"]["Y_core"] - group["arms"]["BC_MPC_student"]["Y_core"]
            assert group["contrasts"]["BC live"]["mean"] == pytest.approx(gain)
    trials = report["trials"]
    assert report["aggregate"]["seeds"] == [t["seed"] for t in trials]
    for key in ("gates", "bc_gates", "arch_b_gates"):
        for label, gate in report["aggregate"][key].items():
            statuses = [t["summary"][key][label]["status"] for t in trials]
            assert gate["per_seed"] == statuses
            assert gate["status"] == ("PASS" if all(x == "PASS" for x in statuses) else "FAIL")
    for arm, metrics in report["aggregate"]["groups"]["Broad"]["arms"].items():
        y = [r["summary"]["groups"]["Broad"]["arms"][arm]["Y_core"] for r in trials]
        assert metrics["Y_core"]["mean"] == pytest.approx(np.mean(y))
        if len(trials) > 1:
            assert metrics["Y_core"]["sd"] == pytest.approx(np.std(y, ddof=1))
