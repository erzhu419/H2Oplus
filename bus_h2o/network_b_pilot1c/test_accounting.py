"""Directional cost, behavior support, serialization and fork diagnostics checks."""

from dataclasses import replace

import numpy as np
import pytest

from bus_h2o.network_b.manifest import NetworkBConfig, NetworkBManifest, Passenger, Trip

from .accounting import AccountingSimulator, direction_costs
from .diagnostics import _summarize
from .offline_data import _archive_day, behavior_probs, collect, load_archive, save_archive
from .protocol import OFFLINE, make_tape, menu, own_skip6


def test_exact_initial_ties_tail_and_unserved_deadline():
    cfg = NetworkBConfig(seed=OFFLINE[0][0], warmup_seconds=0, core_window_seconds=20,
                         tail_seconds=0, drain_seconds=0)
    trips = (Trip("a", "A_EB", 2, cfg.route("A_EB")), Trip("b", "A_WB", 0, cfg.route("A_WB")))
    people = (
        Passenger("ride", 1, "i", "o", ("A_EB",), "core", "through"),
        Passenger("waiting", 8, "i", "o", ("B_EB",), "core", "through"),
        Passenger("other", 3, "i", "o", ("A_EB", "B_EB"), "tail", "local"),
        Passenger("west", 1, "i", "o", ("A_WB",), "core", "through"),
    )
    manifest = NetworkBManifest(cfg, trips, people)
    costs = direction_costs(manifest, "EB", [4, 8, 8, 13], {"ride": 6, "other": 5},
                            {"ride": 14, "other": 10}, {"a": 17, "b": 19})
    assert (costs.n_core, costs.n_bg) == (2, 1)
    np.testing.assert_array_equal(costs.boundaries, [0, 4, 8, 8, 13, 20])
    np.testing.assert_allclose(costs.increments, [
        [3.0, 2.0, 0.5, 2 / 3600],
        [3.0, 5.0, 0.0, 4 / 3600],
        [0.0, 0.0, 0.0, 0],
        [7.5, 2.0, 0.5, 5 / 3600],
        [7.5, 0.0, -0.5, 4 / 3600],
    ])


def test_weighted_direction_totals_recover_full_fast_outcomes():
    sim = AccountingSimulator(make_tape(*OFFLINE[1]))
    with pytest.raises(RuntimeError, match="complete episodes"):
        sim.intervals()
    result = sim.run(own_skip6)
    rows = sim.intervals().values()
    for head, outcome, attr in ((0, "Y_core", "n_core"), (1, "Y_background", "n_bg")):
        n = sum(getattr(row, attr) for row in rows)
        y = sum(getattr(row, attr) * row.total[head] for row in rows) / n
        assert abs(y - result[outcome]) < 1e-9
    assert abs(sum(row.total[2] * row.n_core for row in rows)
               - (result["N_core"] - result["completed_core"])) < 1e-9
    assert abs(sum(row.total[3] for row in rows) - result["bus_hours"]) < 1e-9


def test_restricted_behavior_sums_duplicate_probabilities():
    obs = dict(control=True, stop_index=2, headway_s=360, forward_headway=360,
               backward_headway=360, onboard=10, arrival_rate=0.1, captive_rate=0.1)
    feasible = menu(obs)
    probs = behavior_probs(obs, feasible)
    np.testing.assert_allclose(probs, [0.84, 0.04, 0.04, 0.04, 0.04])
    rival = dict(obs, competing_eta=5, g_minus=120, g_plus=5, can_use_cross_line=True)
    np.testing.assert_array_equal(behavior_probs(rival, feasible), probs)


@pytest.mark.parametrize("teacher", [False, True])
def test_paired_observations_and_archive_roundtrip(tmp_path, teacher):
    day, cell = OFFLINE[2]
    trajectories = _archive_day((day, cell, 42, {"matched": 0.25} if teacher else None))
    path = tmp_path / "test.npz"
    stats = save_archive(path, trajectories)
    assert stats["days"] == 1
    assert stats["decisions"] == sum(len(t.actions) for t in trajectories)
    assert {t.direction for t in trajectories} == {"EB", "WB"}
    for t, loaded in zip(trajectories, load_archive(path)):
        assert loaded.day == t.day == day
        assert loaded.direction == t.direction
        assert loaded.start == t.start
        assert t.start + t.dt.sum() == make_tape(day, cell).config.horizon_s
        for field in ("actions", "probs", "costs", "dt", "initial", "total"):
            np.testing.assert_array_equal(getattr(t, field), getattr(loaded, field))
        np.testing.assert_allclose(t.probs.sum(axis=1), 1.0)
        assert np.all(t.probs[np.arange(len(t.actions)), t.actions] > 0)
        for probs, (l0, l1), pair in zip(t.probs, t.observations, loaded.observations):
            assert np.array_equal(l0[0], l1[0]) and np.array_equal(l0[-2], l1[-2])
            assert l0[-1] == l1[-1]
            assert all(np.array_equal(a, b) for row, saved in zip((l0, l1), pair)
                       for a, b in zip(row, saved))
            if teacher:
                assert np.count_nonzero(probs) == 1
            else:
                assert np.array_equal(probs > 0, l0[-2] >= 0)


def test_collect_rejects_inconsistent_propensities():
    tape = make_tape(*OFFLINE[2])
    with pytest.raises(ValueError, match="support"):
        collect(tape, lambda obs, pair, feasible: (0, [0, 1] + [0] * (len(feasible) - 2)))
    with pytest.raises(ValueError, match="unauthorized"):
        AccountingSimulator(replace(tape, config=replace(tape.config, seed=0)))


def test_fork_summary_signs_coverage_and_reference_ties():
    starts = [dict(predicted=660, actual=600), dict(predicted=800, actual=800)]
    pairs = [(-0.05, 0), (-1, 0), (-1, -1), (1, 0), (0.05, 0)]
    rows = [dict(predicted=p, actual=y, actual_stationary=-y, regret=max(0, y if p < 0 else -y))
            for y, p in pairs]
    result = _summarize(starts, rows)
    assert result["critic_mape"] == 0.05
    assert result["critic_bias"] == 30
    assert result["beneficial"] == 2 and result["harmful"] == 1
    assert result["balanced_accuracy"] == 0.75 and result["coverage"] == 0.6
    assert result["stationary_balanced_accuracy"] == 0.25
    assert result["stationary_paired_mae"] == pytest.approx(4.1 / 5)
    assert _summarize(starts, rows[:2])["balanced_accuracy"] is None
