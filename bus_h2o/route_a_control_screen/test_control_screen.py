"""Sensor boundary, controller, simulator equivalence and paired-tape regressions."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import inf, sqrt
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

if __package__ == "route_a_control_screen":  # pytest CLI and a namespace parent
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.network_b.manifest import NetworkBConfig, ServiceTracker, build_manifest
from bus_h2o.route_a import planned_comparators
from bus_h2o.route_a.causal_prior import CausalArrivalRatePrior
from bus_h2o.route_a.continuation import fast_accounting
from bus_h2o.route_a.fleet_blocks import CausalResourceMask

from . import run_network_b_screen as network_b
from .features import (
    ABSENT, IDX, ArrivalQueue, Corridor, Placebo, Sensors, Stop, X, Z,
    expected_300, safe_grid,
)
from .rolling_mpc import RollingMPC
from .run_changsha_screen import A2, BASE, EMPTY, ScreenEnv, base, planned, score, start


@pytest.mark.parametrize("shock,onset", [
    ("speed_drop_validation", 10800), ("speed_drop_val", 10800), ("speed_drop_primary", 8400),
])
def test_fast_motion_respects_the_selected_speed_drop_window(shock, onset):
    bus = SimpleNamespace(
        current_route=None, _keyed_runtime_seconds=lambda route: 70,
        absolute_distance=0., last_station_dis=0., next_station_dis=700.,
        _segment_effective_speed=10., shock_type=shock, line_id_str="7S",
        last_station=SimpleNamespace(physical_stop_id="7S12_102S12_705S19"),
    )
    # _motion emits the ticks preceding the arrival tick handled by Bus.drive.
    path = ScreenEnv._motion(bus, onset - 1)
    assert len(path) + 1 == 100
    assert path[0][3] == pytest.approx(7.)
    assert len(ScreenEnv._motion(bus, onset - 70)) + 1 == 71
    assert len(ScreenEnv._motion(bus, onset + 898)) + 1 == 71
    assert len(ScreenEnv._motion(bus, onset + 899)) + 1 == 70
    bus.line_id_str = "unaffected"
    assert len(ScreenEnv._motion(bus, onset)) + 1 == 70


class Observed(SimpleNamespace):
    """Reject attempts to read latent scenario metadata even through getattr."""

    @property
    def demand_scale(self):
        raise AssertionError("The sensor has no access to the test demand scale")


@pytest.fixture
def small_network():
    lines, rates = {}, {}
    for line, launch in (("A", 100), ("B", 220)):
        ids = (line, "shared", "common_exit", line + "_terminal")
        stations = [Observed(physical_stop_id=s, waiting_passengers=[], total_passenger=[])
                    for s in ids]
        rates[line] = {s: [.01, .02, .03, .04, .05] for s in ids}
        route = Observed(runtime_calibration={"all_periods": {"median_seconds": 120}})
        bus = Observed(trip_id=0, passengers=[None] * 10, capacity=50,
                       last_station=Observed(station_id=0), in_station=False,
                       last_station_dis=75, next_station_dis=25,
                       _stop_start_time=225, stop_records=[(0, 0, 105)])
        lines[line] = Observed(stations=stations, routes=[route] * 3,
                               timetables=[Observed(launch_time=t) for t in (launch, launch + 360)],
                               bus_all=[bus], active_buses=[bus], next_launch=1)
    env = Observed(line_map=lines, prior=CausalArrivalRatePrior(rates, "synthetic"),
                   resource_mask=CausalResourceMask())
    sensors = Sensors(env)
    # Supply exactly the raw fields allowed to enter the restricted observation.
    raw = {IDX[name]: value for name, value in dict(
        station_index=1, sim_time_seconds=230, forward_headway_seconds=341.5,
        target_forward_headway_seconds=360, forward_bus_present=True,
        backward_headway_seconds=381, target_backward_headway_seconds=360,
        backward_bus_present=True).items()}
    return env, sensors, raw


def test_arrival_history_window_service_and_forks(small_network):
    env, _, _ = small_network
    queue = ArrivalQueue()
    for t in (100, 399, 101, 400, 401):
        queue.append(Observed(appear_time=t))
    queue.clear()  # Boarding cannot erase past sensor events.
    assert queue.count_300(400) == 3  # The left endpoint and the future event are excluded.
    clone = deepcopy(queue)
    clone.append(Observed(appear_time=400))
    assert clone.count_300(400) == 4 and queue.count_300(400) == 3
    prior = env.prior
    assert expected_300(prior, "A", "shared", 3700) == pytest.approx(200 * .01 + 100 * .02)
    assert expected_300(prior, "A", "shared", 18100) == pytest.approx(200 * .05)
    assert expected_300(prior, "A", "shared", 18400) == 0
    assert queue.rate(prior, "A", "shared", 400) == pytest.approx(.01)
    with pytest.raises(ValueError, match="chronological"):
        queue.rate(prior, "A", "shared", 399)


def test_restricted_inputs_and_live_eta_sensors(small_network):
    env, sensors, raw = small_network
    key = ("A", 0)
    # A restricted sensor can run with no fleet, clocks or scenario labels on the object.
    masked = Observed(resource_mask=env.resource_mask)
    z = sensors.restricted(masked, key, raw, floor=45)
    assert z == Z("A", 0, 1, 230, 100, 360, 19.75, 45, inf)
    assert z.floor_active and (z.b_tick, z.p_tick) == (20, 45)
    nominal = sensors.corridor(masked, key, z, live=False)
    own, rival = env.line_map["A"], env.line_map["B"]
    q = own.stations[1].waiting_passengers
    for t in (130, 230):
        q.append(Observed(appear_time=t))
    q.pop(0)
    first = sensors.live(env, key, z)
    assert first == pytest.approx(X(.8, (2 - 2.3) / sqrt(3.3), -.75))
    assert sensors.next_gap(env, key, z) == (30, 120)
    assert sensors.targets["A", 0] == 1  # Look downstream to the first shared stop.
    assert sensors.alternatives["A", 2] == ()  # Diverging destinations cannot substitute.
    local = sensors.corridor(env, key, z)
    assert local.load == 10 and local.stops[0].queue == 1
    assert (local.stops[0].competitor, local.stops[0].seats) == (30, 40)
    assert local.speed == pytest.approx(1)
    own.bus_all[0].passengers.clear()
    rival.bus_all[0].passengers = [None] * 50
    q.append(Observed(appear_time=230))
    own.stations[2].waiting_passengers.append(Observed(appear_time=229))
    second = sensors.live(env, key, z)
    assert second == pytest.approx(X(1, (3 - 2.3) / sqrt(3.3), 2))
    assert sensors.corridor(env, key, z).stops[1].queue == 1
    assert sensors.restricted(env, key, raw, floor=45) == z
    assert sensors.corridor(env, key, z, live=False) == nominal
    own.next_launch = rival.next_launch = 2
    assert sensors.next_gap(env, key, z) == (120, 120)
    assert sensors.live(env, key, z).x3 == 0


def test_budget_projection_and_placebo_keep_true_state(small_network):
    env, sensors, raw = small_network
    z = sensors.restricted(env, ("A", 0), raw, floor=45)
    assert safe_grid(z) == (0, 5, 15, 20, 25, 30, 35, 45, 60)
    mask = env.resource_mask = CausalResourceMask(180)
    for a in (60, 60, 42):
        mask.project("A_1", a, z.b)
    z = sensors.restricted(env, ("A", 0), raw, floor=45)
    assert z.remaining == 18 and safe_grid(z) == (0, 5, 15, 18)
    assert set(RollingMPC.menu(z)) <= set(safe_grid(z))
    assert len(mask.log) == 3  # Previewing candidates incurs no debit.
    assert mask.project("A_1", z.p, z.b) == z.p_tick == 18
    assert safe_grid(sensors.restricted(env, ("A", 0), raw)) == (0,)
    donor = Placebo()
    donor.record(z._replace(now=245, b=7, remaining=inf), X(.7, 3, -1))
    actual = X(.4, -.2, .1)
    assert donor.shuffle(z, actual) == X(.4, 3, -1)
    assert donor.shuffle(z._replace(trip=1), actual) == X(.4, 3, -1)
    assert donor.shuffle(z._replace(stop=2), actual) == X(.4, 0, 0)
    assert donor.unmatched == 2


def test_changsha_pulse_is_invisible_before_first_arrival():
    """Compare observations with a different future manifest on the same day."""
    def replay(shock):
        env = start((9802, 1., shock), cap=180, observe=True)
        observations = []
        while env.clock < 6700:
            for key, bus in env.state.items():
                z = env.sensors.from_headway(env, key[0], bus.trip_id, bus.last_station.station_id,
                                              env.clock, base(bus))
                observations.append((z, env.sensors.live(env, key, z),
                                     env.sensors.corridor(env, key, z)))
            env.advance(planned(env, A2, EMPTY))
        return observations

    unchanged = replay("none")
    shifted = replay("pulse_early")
    # The source band starts at 6900 s and advances by 600 s on the shifted tape.
    prefix = [record for record in unchanged if record[0].now < 6300]
    assert prefix and prefix == [record for record in shifted if record[0].now < 6300]
    assert unchanged[len(prefix):] != shifted[len(prefix):]


def _two_stops():
    z = Z("A", 0, 1, 230, 100, 360, 19.75, 55, 180)
    stages = (Stop(0, .005, 0, -50, 360, 90, 25),
              Stop(45, .02, 0, -50, 300, ABSENT, 0))
    return z, Corridor(3, 50, 1, stages)


def _tiny_cost(a, b, rate, travel, eta):
    """Independent scalar 2W + V calculation with both queues clearing in full.

    Each marginal boarding saves waiting through the next bus. Its ETA always
    exceeds the focal departure in this fixture, so the terminal queue is empty.
    The price of one extra bus-second is one passenger-second.
    """
    first_board = .005 * rate * a
    first_load = 3 + first_board
    first_cost = 4 * a - 2 * first_board * (90 * eta - a)
    arrival = a + 45 * travel
    dwell = 4 + 2.5 * (.125 * first_load + .02 * rate * arrival)
    leave = arrival + dwell + b
    through = .875 * first_load
    second_board = .02 * rate * leave
    return (first_cost + (through + 1) * (dwell + b) - 2 * second_board * (300 * eta - leave)
            + 2.5 * (through + second_board))


@pytest.mark.parametrize("horizon,beam", product((900, 1800), (8, 16)))
def test_mpc_brute_force_nonanticipative_and_audit(horizon, beam):
    z, local = _two_stops()
    mpc = RollingMPC(horizon=horizon, beam=beam, price=1)
    menu = (0, 15, 20, 30, 45, 55, 60)
    pairs = list(product(menu, repeat=2))
    scenarios = list(product((.7, 1.3), (.85, 1.15), (.9, 1.1)))
    values = np.asarray([[_tiny_cost(a, b, *case) for case in scenarios] for a, b in pairs])
    winner = int(values.mean(axis=1).argmin())
    best = mpc.solve(z, local)
    assert best.actions == pairs[winner] == (20, 30)
    assert best.stages == 2
    assert best.cost == pytest.approx(values[winner].mean())
    assert best.cost > values.min(axis=0).mean()  # Strict gap to scenario-wise foresight.
    np.testing.assert_allclose(mpc.scenario_costs(z, local, best.actions), values[winner])
    assert mpc.solve(z, local._replace(stops=local.stops[:1])).actions == (0,)
    assert mpc.act(z, local) == 20
    assert mpc.stats()["multistage_fraction"] == 1


def test_mpc_longer_horizon_trip_debit_and_timeout():
    z, local = _two_stops()
    third = Stop(1100, .01, 0, -50, 1650, ABSENT, 0)
    extended = local._replace(stops=local.stops + (third,))
    assert RollingMPC(price=1).solve(z, extended).stages == 2
    assert RollingMPC(price=1, horizon=1800, beam=16).solve(z, extended).stages == 3
    limited = z._replace(remaining=32)
    mpc = RollingMPC(price=1)
    assert sum(mpc.solve(limited, local).actions) <= 32
    with pytest.raises(ValueError, match="infeasible"):
        mpc.scenario_costs(limited, local, (20, 15))
    timed = RollingMPC(timeout_ms=0)
    assert timed.act(limited, local) == limited.p_tick
    assert timed.stats()["fallback_rate"] == 1
    assert timed.act(z._replace(remaining=0), local) == 0


@pytest.mark.parametrize("sigma", [45, 75])
def test_network_b_common_delays_and_uncoupled_null(sigma):
    c = NetworkBConfig(seed=9801, rho=.5, pressure_multiplier=.6,
                       flexible_share=0, generous_berth=True)
    tape = network_b.stochastic_manifest(c, sigma)
    coupled = network_b.stochastic_manifest(replace(c, generous_berth=False, berth_capacity=1,
                                                    flexible_share=.7), sigma)
    assert tape.trips == coupled.trips
    assert tape.passengers == build_manifest(c).passengers
    assert sum(1800 <= t.depart_time < 9000 for t in tape.trips) == 80
    # One of the sigma=45 draws rounds to zero on the two-link clock.
    assert sum(t.delay_s != 0 for t in tape.trips) == (79 if sigma == 45 else 80)
    assert all(t.delay_s % 2 == 0 for t in tape.trips)
    assert all(-90 <= t.delay_s <= 150 if 1800 <= t.depart_time < 9000 else t.delay_s == 0
               for t in tape.trips)
    restricted, _ = network_b.run_arm(tape, "L0_MPC")
    live, _ = network_b.run_arm(tape, "L_MPC")
    assert restricted == live
    assert live["R_core"] == 1 and live["two_stage"] == 420


@pytest.mark.parametrize("cross", [False, True])
def test_network_b_launch_revelation(cross):
    traces = []
    for delay in (-90, 90):
        tape = build_manifest(NetworkBConfig(branch_delay_shock=delay, rho=.5,
                                             pressure_multiplier=.6, transfer_share=0))
        tracker = ServiceTracker(tape, can_use_cross_line=cross)
        rival, = [t for t in tape.trips if t.delay_s]
        focal = next(t for t in tape.trips
                     if t.depart_time == rival.depart_time - 180 and t.line == "A_EB")
        published = tracker.eta[focal.bus_id].copy()
        for t in tape.trips:
            if t.depart_time < focal.depart_time:
                tracker.depart(t, 2, t.depart_time + 256)
        before = tracker.observe(focal, 2, rival.depart_time - 1, 8, 0)
        prefix = network_b.corridor(before, tracker, published)
        tracker.launch(rival, rival.depart_time)
        after = tracker.observe(focal, 2, rival.depart_time + 76, 8, 0)
        updated = network_b.corridor(after, tracker, published)
        pair = network_b.best_sequence(updated[:2], after, True, 0)
        traces.append((prefix, updated, pair))
    assert traces[0][0] == traces[1][0]
    assert (traces[0][1] != traces[1][1]) == cross
    assert (traces[0][2] != traces[1][2]) == cross


def test_optimized_scheduler_against_full_v2_environment():
    """Check every decision epoch and the full physical passenger and trip ledgers."""
    cell = (9806, 1.25, "speed_drop_primary")
    env = start(cell, observe=True)
    path = planned_comparators._calibration_path()
    ref = AllLinesSimEnv(
        str(path), observation_schema="v7", observation_speed_seed=cell[0], demand_seed=cell[0],
        demand_scale=cell[1], shock_type=cell[2], route_a_service_v2=True, continuation=True,
        resource_mask=CausalResourceMask(), published_timetable=BASE.launches,
        network_xml=str(path.parent / "network_data/a_sorted_busline_edge.xml"),
    )
    ref.reset()
    while not env.done:
        assert list(env.state) == [key for key, observations in ref.state.items() if observations]
        commands = planned(env, A2, EMPTY)
        ref.step_to_event(commands.copy())
        env.advance(commands)
        assert ref.current_time == env.clock and ref.done == env.done
    assert env.clock == 28800
    score(env)
    assert ref.completed_trip_times == env.completed_trip_times
    assert ref.resource_mask.log == env.resource_mask.log
    assert fast_accounting(ref) == fast_accounting(env)


def test_crossfit_holds_out_whole_days_and_signed_value():
    from .voi_probe import analyze, block_folds, _evaluate

    rows = [dict(seed=s, shock=shock, weight=1., stratum='early', kind='single',
                 z=[1., 0.], x=[float((-1)**s)], actions={'ref': 60, 'zero': 0},
                 D={'ref': 0., 'zero': float((-1)**s)}, R24_pp={'ref': 0., 'zero': 0.},
                 hours={'ref': 0., 'zero': .001})
            for s in range(9851, 9863) for shock in ('early', 'late')]
    seen = []
    for train, test in block_folds(rows):
        held = {r['seed'] for r in test}
        assert len(test) == 6 and held.isdisjoint({r['seed'] for r in train})
        seen.extend(held)
        # Perturb *only* test outcomes. All test choices must stay identical.
        perturbed = [dict(r, D={'ref': 0., 'zero': -100*r['D']['zero']}) for r in test]
        a, b = _evaluate(train, test), _evaluate(train, perturbed)
        assert [(r['a0'], r['a1']) for r in a] == [(r['a0'], r['a1']) for r in b]
        assert sum(r['V_fitted'] for r in b) < 0
    assert sorted(seen) == list(range(9851, 9863))
    assert analyze(rows)['single']['V_fitted'] == pytest.approx(1.)
    with pytest.raises(ValueError, match='block'):
        analyze(rows, rows[:1])


def test_linear_reference_ties_budget_and_training_guard():
    from .linear_rule import Linear, search
    z = Z('A', 0, 1, 230, 100, 360, 20, 60, 180)
    x = X(.25, -3, 2)
    assert Linear().act(z, x) == 60
    assert Linear('b').act(z, x) == 20
    assert Linear('b', (2.5, 0, 0, 0, 0)).act(z) == 20
    assert Linear('P_s', (-60, 0, 0, 0, 0)).act(z) == 0
    rule = Linear('b', (0, 0, 4, 10, 15))
    assert rule.act(z._replace(remaining=13), x) <= 13
    assert rule.ablate(2).act(z, x) == 0
    reference = [dict(Y=25., interior=20., background=10.)]

    def evaluate(batch):
        return {k: [dict(Y=0 if rule.coeff[0] else 25, interior=26 if rule.coeff[0] else 20,
                         background=10)] for k, rule in batch.items()}

    models = search(evaluate, reference)
    for (_, live), (selected, trace) in models.items():
        assert len(trace) == 25 and selected.coeff[0] == 0
        if not live:
            assert all(r['coeff'][2:] == (0., 0., 0.) for r in trace)


def test_immutable_training_splits_and_tail():
    from bus_h2o.route_a.continuation import frozen_tail_launches
    from .run_changsha_screen import TRAIN, PROBES, PANELS, plans, tails
    assert {f"{line}_{i}": t for line, tail in tails().items()
            for i, t in enumerate(tail, 1 + sum(l == line for l, *_ in BASE.rows))} == frozen_tail_launches()
    days = (*TRAIN, *PROBES, *PANELS['A'], *PANELS['B'])
    assert len(days) == len(set(days))
    for plan in plans().values():
        assert set(plan.launches) == set(BASE.launches)
        for line, tail in tails().items():
            times = [t for l, _, t, *_ in plan.rows if l == line] + tail
            assert all(120 <= b - a <= 1800 for a, b in zip(times, times[1:]))



def test_finite_live_positions_after_core_window():
    env = start((9801, 1.0, "none"), continued=False, observe=True)
    checks = 0
    while env.clock < 18100:
        env.advance(planned(env, A2, EMPTY))
        if env.clock > 18000:
            for bus, (t, path) in env.moving.items():
                i = env.clock - t - 2
                if i < 0:
                    continue
                assert (bus.absolute_distance, bus.last_station_dis, bus.next_station_dis) == path[i][:3]
                checks += 1
    assert checks > 0



def test_frozen_comparators_and_budget_provenance():
    import json
    from .run_changsha_screen import ART, DEMANDS, DESIGN, FIT, MPC_GRID, TRAIN, frozen

    policies = json.loads((ART / "P_s_v2.json").read_text())["policies"]
    assert policies["design"] == [list(x) for x in FIT]
    assert {day for day, _, _ in FIT} == set(range(9801, 9807))
    assert set(policies["mpc_search"]) == {"L0_MPC", "L_MPC"}
    for arm, rows in policies["mpc_search"].items():
        fields = ("price", "reserve", "reserve_s")
        assert [tuple(r[k] for k in fields) for r in rows] == list(MPC_GRID)
        for row in rows:
            assert [(x["cap"], x["demand"]) for x in row["guard"]] == list(
                product((None, 180), DEMANDS))
            worst = max(x[k] for x in row["guard"] for k in ("interior", "background"))
            assert row["excess"] == max(0, worst - 5)
        best = min(rows, key=lambda r: (r["excess"], r["Y"]))
        assert tuple(best[k] for k in fields) == tuple(
            policies[k][arm] for k in ("prices", "reserves", "reserves_s"))
    for arm, fit in policies["linear"].items():
        assert len(fit["trace"]) == 25
        selected = min((r for r in fit["trace"] if r["eligible"]), key=lambda r: r["penalized"])
        assert fit["coeff"] == selected["coeff"]
        if arm.startswith("L0"):
            assert fit["coeff"][2:] == [0., 0., 0.]
    for plan, vote, floor in frozen().values():
        assert list(TRAIN) == vote.provenance["training_seeds"]
        assert floor.provenance["design"] == [list(x) for x in DESIGN]
        assert vote.provenance["timetable_sha256"] == plan.sha256
        assert floor.provenance["vote_sha256"] == vote.sha256
        assert dict(vote) == {(l, trip, j): 60 for l, trip, j, count in vote.provenance["votes"]
                              if 2*count >= len(TRAIN)}
        scores = floor.provenance["scores"]
        assert {"vote", "zero"} <= scores.keys()
        assert floor.provenance["selected"] == min(
            (k for k in scores if scores[k]["eligible"]), key=lambda k: scores[k]["Y"])


def test_network_b_paired_results():
    import json
    report = json.loads(network_b.OUTPUT.with_suffix(".json").read_text())
    assert len(report["trials"]) == 336
    for group, r in report["summary"].items():
        assert set(map(int, r["by_day"])) == set(network_b.DAYS)
        assert np.mean(list(r["by_day"].values())) == pytest.approx(r["double_difference"])
        assert r["uncoupled"]["G_live"] == 0
        assert r["coupled"]["G_live"] == r["double_difference"]
    for row in report["trials"]:
        assert set(row["arms"]) == set(network_b.ARMS)
        if row["topology"] == "uncoupled":
            assert row["arms"]["L0_MPC"] == row["arms"]["L_MPC"]



def test_changsha_report_is_complete_and_matched():
    import json
    from hashlib import sha256
    from statistics import mean
    from .run_changsha_screen import ART, OUTPUT, ARMS, AUDIT, cell_key, regimes

    report = json.loads(OUTPUT.with_suffix(".json").read_text())
    for name, digest in report["artifacts"].items():
        assert sha256((ART / name).read_bytes()).hexdigest() == digest
    assert tuple(report["trial_order"]) == ARMS
    trials = report["trials"]
    assert len(trials) == 360 and len(report["audit_trials"]) == 1728
    assert len(report['stability']) == 12
    assert {(r['plan'], r['cap'], (r['horizon'], r['beam'])) for r in report['stability']} == set(
        product(('s_0', 's_star'), (None, 180), AUDIT))
    reference = {cell_key(row): row for row in trials if row['continued']}
    for replay in report['audit_trials']:
        base_row = reference[cell_key(replay)]
        assert replay['N'] == base_row['arms'][0][report['trial_columns'].index('N')]
        assert replay['max_spent'] <= (replay['cap'] or inf)
        assert replay['censored_trips'] == 0
    assert {k for k, v in report['artifacts'].items()
            if report['baseline']['artifacts'][k] == v} == {'F_closed_v2.json'}
    for timing in report['latency']:
        assert timing['handover_fraction'] == timing['handovers'] / timing['n']
        assert 0 <= timing['handover_fraction'] <= 1
        if not timing['continued']:
            assert timing['handovers'] == 0
    for row in report['stability']:
        assert row['n'] == 72
        base_keys = {key for key in reference if key[0] == row['plan'] and key[2] == row['cap']}
        for arm in ('L0_MPC', 'L_MPC'):
            runs = [r for r in report['audit_trials'] if r['arm'] == arm and all(
                r[k] == row[k] for k in ('plan', 'cap', 'horizon', 'beam'))]
            assert len(runs) == 72 and {cell_key(r) for r in runs} == base_keys
            original = mean(reference[k]['arms'][ARMS.index(arm)][report['trial_columns'].index('Y')]
                            for k in base_keys)
            assert row['cost'][arm] == pytest.approx(original)
            assert row['doubled'][arm] == pytest.approx(mean(r['Y'] for r in runs))
            assert row['delta'][arm] == pytest.approx(row['doubled'][arm] - row['cost'][arm])
        before, after = row['cost'], row['doubled']
        assert row['ranking_changed'] == (sorted(after, key=after.get) != sorted(before, key=before.get))
        assert row['stable'] == (not row['ranking_changed']
                                  and max(map(abs, row['delta'].values())) <= 2)
    for cap, label in [(None, 'continued'), (180, 'continued_180')]:
        gate = report['gate' if cap is None else 'gate_180']
        for plan in ('s_star', 's_0'):
            entry = gate['criteria'][plan + '_MPC']
            assert entry['stable'] == all(r['stable'] for r in report['stability']
                                          if r['cap'] == cap and r['plan'] == plan)
            for ref in ('P_s', 'L0_MPC'):
                for demand in (.75, 1., 1.25):
                    t = report['groups'][f'{label}_{demand}']['tables'][plan]
                    delta = entry['protected'][ref]['per_demand'][str(demand)]
                    for field in ('Y', 'interior', 'background', 'R24', 'Rfinal', 'K', 'hours'):
                        assert delta[field] == pytest.approx(t['L_MPC'][field] - t[ref][field])
    assert {cell_key(t) for t in trials} == {cell_key(m) for m, _ in regimes()}
    for trial in trials:
        arms = trial["arms"]
        assert len(arms) == len(ARMS)
        for row in arms:
            d = dict(zip(report["trial_columns"], row))
            assert d["Y"] == pytest.approx(2*d["W"] + d["V"])
            assert 0 <= d["R24"] <= d["Rfinal"] <= 100
            assert d["Rfinal"] == pytest.approx(100*(1-d["unfinished"]/d["N"]))
            assert d["max_spent"] <= (trial["cap"] or inf)
    for plan in ("s_0", "s_star"):
        rows = [t for t in trials if t["plan"] == plan and t["continued"] and t["cap"] is None]
        assert len(rows) == 72
        j = report["trial_columns"].index("Y")
        for i, arm in enumerate(ARMS):
            y = mean(t["arms"][i][j] for t in rows)
            assert report["groups"]["continued"]["tables"][plan][arm]["Y"] == pytest.approx(y)
        for label in ("voi", "voi_180"):
            probes = report[label][plan]
            assert len(probes["branches"]) == 90
            assert probes["analysis"]["single"]["n"] == 48
            assert probes["analysis"]["joint"]["n"] == 12


def test_fused_stage_reproduces_numpy_plans(tmp_path, monkeypatch):
    """Compare whole plans including ties, terminal prices and truncated stages."""
    import random
    import shutil
    from . import rolling_mpc

    pytest.importorskip("Cython")
    # The pinned conda compiler has no crypt.h in its sysroot.
    gcc = shutil.which("/usr/bin/gcc") or shutil.which("gcc")
    if not gcc:
        pytest.skip("The optional fused stage needs a C compiler")
    monkeypatch.setenv("CC", gcc)
    monkeypatch.setenv("LDSHARED", gcc + " -shared")
    monkeypatch.setenv("CFLAGS", "-O3 -ffp-contract=off")
    monkeypatch.setattr(rolling_mpc, "_transition", rolling_mpc._stage)
    rng = random.Random(9801)
    cases = []
    for horizon, beam, cap, price in product((900, 1800), (8, 16), (18, 60, 180, inf), (0, 5)):
        z = Z("A", 1, 1, 5000, 4000, rng.randint(120, 1200), rng.random()*60,
              60, cap, 5000., .05)
        stops = tuple(Stop(0 if j == 0 else rng.uniform(10, 600), rng.random()*.05,
                           rng.randint(0, 60), rng.randint(-500, 500), rng.randint(1, 1800),
                           rng.choice([ABSENT, rng.randint(0, 1800)]), rng.randint(1, 50))
                      for j in range(3))
        cases.append((RollingMPC(horizon=horizon, beam=beam, price=price),
                      z, Corridor(rng.randint(0, 50), 50, 1, stops)))
    expected = [mpc.solve(z, corridor) for mpc, z, corridor in cases]
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    rolling_mpc.enable_compiled_stage(tmp_path)
    assert [mpc.solve(z, corridor) for mpc, z, corridor in cases] == expected


def test_follower_beyond_horizon_defines_clearance():
    z, local = _two_stops()
    z = z._replace(headway=1200)
    stop = Stop(0, .01, 0, -1200, 1200, ABSENT, 0)
    corridor = local._replace(stops=(stop,))
    tapes = list(product((.7, 1.3), (.85, 1.15), (.9, 1.1)))
    # Both ETA tapes fall outside 900 s. With adequate seats, delaying the
    # subject saves waiting exactly through the follower, irrespective of H.
    expected = [(3 + 1)*60 - 2*.01*r*60*(1200*e - 60) + 2.5*(3 + .01*r*60)
                for r, _, e in tapes]
    for h, b in product((900, 1800), (8, 16)):
        mpc = RollingMPC(price=1., horizon=h, beam=b)
        np.testing.assert_allclose(mpc.scenario_costs(z, corridor, (60,)), expected)
        assert mpc.solve(z, corridor).actions == (60,)


def test_handover_carryover_and_mask():
    from math import exp
    z, corridor = _two_stops()
    mpc = RollingMPC(reserve=2)
    early = z._replace(handover_slack=3*z.headway, downstream_rate=.05)
    fixed = (20, 30)
    diff = mpc.scenario_costs(early, corridor, fixed) - mpc.scenario_costs(z, corridor, fixed)
    np.testing.assert_allclose(diff, .1 * exp(-1.) * (20 - z.p_tick)**2)
    near = early._replace(handover_slack=2*z.headway, remaining=17)
    assert mpc.act(near, None) == near.p_tick == 17
    assert mpc.stats()["handovers"] == 1
    assert not mpc.handover(z)  # Finite service has no controller change.


def test_screen_worker_resets_day_and_keeps_nominal_observations():
    def signature(day, scale, continued):
        env = start((day, scale, "none"), continued=continued)
        rows = env._pending_initial_journeys
        assert env.current_observation_speed_profile["demand_scale"] == 1.
        assert env.background_seed == day + 100000
        assert len(env.expected_trip_ids) == (533 if continued else 389)
        return tuple((r["journey_id"], r["appearance_time"]) for r in rows)

    first = signature(9801, .75, True)
    second = signature(9801, 1.25, True)
    assert len(first) < len(second)
    assert second != signature(9802, 1.25, True)
    assert all(not pid.startswith("bg_") for pid, _ in signature(9802, 1.25, False))
    assert first == signature(9801, .75, True)


def test_b9101_snapshot_denominators_and_fleet():
    import json
    from .run_b9101_fast_counterpart import OUTPUT, _table

    report = json.loads(OUTPUT.read_bytes())
    assert report['F_closed_sha256'] == _table().sha256
    assert len(report['cells']) == 4
    for cell in report['cells']:
        cont = cell["mode"] == "continued"
        assert len(cell["paired_deltas"]) == 6
        assert {r['arm'] for r in cell['episodes']} == {'A0', 'A1', 'A2', 'F_closed'}
        assert len({r['departures_sha256'] for r in cell['episodes']}) == 1
        for episode in cell['episodes']:
            assert episode['fleet_blocks']['n_trips'] == (533 if cont else 389)
            cohorts = episode['cohorts']
            deadline = episode['snapshots']['24000']
            assert not deadline['missed_alighting_events']
            assert cohorts['core']['N'] == cell['registered_core']
            assert cohorts['combined']['departed_count_24000'] == deadline['departed_count']
            assert cohorts['combined']['R_phys_24000'] == deadline['R_phys']
            assert cohorts['combined']['Y_24000'] == deadline['Y']
            assert (deadline['departed_count'] < deadline['registered_count']) == cont
