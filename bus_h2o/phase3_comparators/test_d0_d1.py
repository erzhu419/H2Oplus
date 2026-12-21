"""Offline fixtures for deterministic access, actuator authority and MPC versions."""

from dataclasses import replace

import numpy as np
import pytest

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.opponents import make_policy as pilot_policy
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, GRID, menu
from bus_h2o.route_a_control_screen.run_network_b_screen import corridor

from . import d0_static as clock, d1_mpc as planner
from .protocol_p3 import OFFLINE_P3, VAL_P3, make_tape_p3


def _sim(layout="coupled"):
    return FastSimulator(make_tape_p3(*OFFLINE_P3[0], layout=layout), forecast_mode="link_one")


def _first(sim, index):
    while True:
        obs = sim.next_decision()
        assert obs is not None
        if obs["stop_index"] == index:
            return obs
        sim.apply_hold(0)


def test_schedule_uses_published_departure_and_projects_onto_menu():
    sim = _sim()
    tr = sim.tracker
    choose = clock.make_policy("schedule_adherence", tr)
    trip = sim.manifest.trips[0]
    due = tr.eta[trip.bus_id][3]
    tr.eta[trip.bus_id][3] += 200
    obs = dict(stop_index=3, control=True, headway_s=360, bus_id=trip.bus_id,
               time=due - 18.5, forward_headway=330, backward_headway=367)
    assert choose(obs) == 19
    assert choose(dict(obs, time=due + 1)) == 0
    assert choose(dict(obs, time=due - 200)) == 60


def test_clock_rows_match_teacher_columns_and_ignore_telemetry(monkeypatch):
    sim = _sim()
    tr = sim.tracker
    encoder = Encoder(tr)
    weights = [np.zeros((11, 1)), np.ones(1), np.ones((1, 1)), np.zeros(1),
               np.ones((1, 1)) * .5, np.zeros(1)]
    monkeypatch.setattr(clock, "_weights", lambda _: weights)
    student = clock.make_policy("phase_only_student", tr, {"phase_only_student": {"sha256": ""}})
    for i in CONTROL_STOPS:
        obs = _first(sim, i)
        local = encoder(obs, True)[0]
        minimal = {k: obs[k] for k in ("time", "stop_index", "headway_s")}
        actual = clock._clock_row(minimal, tr.local_rates, tr.config)
        np.testing.assert_array_equal(actual, np.r_[local[4:10], local[16:19]])
        assert student(minimal) == student(obs) == 30
        key = f"{i}/360"
        static = clock.make_policy("dispatch_stagger_static", tr, {"dispatch_stagger_static": {key: 45}})
        table = clock.make_policy("stop_phase_table", tr, {"stop_phase_table": {key: [15] * 24}})
        assert table(minimal) == 15 and static(minimal) == 45
        sim.apply_hold(0)


def test_historical_stop_six_is_the_only_extra_control():
    tr = _sim().tracker
    obs = dict(stop_index=6, control=True, headway_s=360, forward_headway=330, backward_headway=367)
    assert clock.make_policy("own_line_h_H", tr)(obs) == 18.5
    for arm in ("zero", "own_skip6", "schedule_adherence", "analytic_optimal_hold",
                "corridor_merge_pacing"):
        assert clock.make_policy(arm, tr)(obs) == 0
    for arm in planner.ARMS:
        assert planner.make_policy(arm, tr)(obs) == 0


@pytest.mark.parametrize("layout", ("coupled", "flex_four", "captive_one", "captive_four"))
@pytest.mark.parametrize("live", (False, True))
def test_stop_five_rate_is_stage_consistent_without_mutating_legacy(layout, live):
    sim = _sim(layout)
    tr = sim.tracker
    trip = sim.manifest.trips[0]
    pub = tr.eta[trip.bus_id]
    scale = .85

    def observe(i):
        return dict(tr.observe(trip, i, pub[i], 14, 0), can_use_cross_line=live)

    # Perturb a published rival ETA to detect the lost rival at four berths.
    tr.eta["B_EB_000"][5] -= 60
    obs = observe(5)
    assert obs["arrival_rate"] == obs["captive_rate"] == 0.
    legacy, = corridor(obs, tr, pub, scale)
    fixed, = planner.corridor_s5fix(obs, tr, pub, scale)
    share = tr.config.flexible_share
    rate = tr.local_rates[0] * scale
    assert fixed.captive == pytest.approx(rate * (1 - share) / 2)
    assert fixed.flexible == pytest.approx(rate * share)
    assert legacy.flexible == 0 and legacy.captive == pytest.approx(rate / 2)
    assert corridor(obs, tr, pub, scale) == [legacy]
    for i in (2, 3, 4):
        earlier = planner.corridor_s5fix(observe(i), tr, pub, scale)
        assert earlier == corridor(observe(i), tr, pub, scale)
        assert fixed.captive == pytest.approx(earlier[-1].captive)
        assert fixed.flexible == pytest.approx(earlier[-1].flexible)
        assert fixed.merged_back == earlier[-1].merged_back


def test_pilot_price_reproduction_and_restricted_sensor():
    sim = _sim()

    def trap(*args):
        pytest.fail("restricted controller touched a donor")

    restricted = planner.make_policy("L0_MPC_s5fix", sim.tracker, donor=trap)
    names = {"L0_MPC_p4": "L0_MPC_matched", "L_MPC_p4": "L_MPC_matched",
             "L0_MPC_p8": "L0_MPC_matched", "one_move_MPC_p4": "one_move_MPC",
             "one_move_MPC_p8": "one_move_MPC"}
    compare = [(planner.make_policy(name, sim.tracker),
                pilot_policy(family, sim.tracker, {"matched": int(name[-1])}))
               for name, family in names.items()]
    for i in CONTROL_STOPS:
        obs = _first(sim, i)
        assert restricted(obs) in menu(obs)
        for actual, expected in compare:
            assert actual(obs) == expected(obs)
        sim.apply_hold(0)
    with pytest.raises(ValueError, match="OFFLINE"):
        planner._sweep_day(VAL_P3[0])


def test_nonzero_suffix_and_beam_have_fixed_budgets_and_response(monkeypatch):
    sim = _sim()
    tr = sim.tracker
    trip = sim.manifest.trips[0]
    pub = tr.eta[trip.bus_id]
    obs = tr.observe(trip, 2, pub[2], 14, 0)
    stages = corridor(obs, tr, pub)
    stages[1] = replace(stages[1], own_front=270, own_back=360)
    paths = planner.continuation_paths(obs, stages)
    np.testing.assert_array_equal(paths[:, 0], menu(obs))
    assert paths[0, 1] == 45 and paths[-1, 1] == 0
    assert np.ptp(planner._follower_response(stages, paths, obs["onboard"])) > 0

    calls = []
    real = planner.sequence_costs

    def capture(stages, paths, *args):
        calls.append(len(paths))
        return real(stages, paths, *args)

    monkeypatch.setattr(planner, "sequence_costs", capture)
    assert planner.beam_action(obs, stages, True, 4) in menu(obs)
    assert calls == [len(menu(obs))] + [3 * len(GRID)] * 3
