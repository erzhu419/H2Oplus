"""Stage 4.1 regression, identification, calibration and live sentinel checks."""

from dataclasses import asdict, replace
from itertools import product
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch

from bus_h2o.network_b.manifest import NetworkBConfig, Trip, build_manifest
from bus_h2o.network_b.sumo_compiler import compile_scenario
from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest
from . import controllers_p4 as ctrl, native_p4 as native, physics, protocol_p4 as p
from .fast import FastSimulator
from .forecasts import ARMS, Sensor

torch.set_num_threads(1)
DAY, CELL = 14001, native.ANCHOR


def test_golden_hashes():
    assert NetworkBConfig().sha256 == "7f19d23d0fe9f5ca54bf0bcb45dfc5381930862148098fe23cfe67c5ff83f92a"
    assert pilot._PilotConfig().sha256 == "060d759cf9a2c164cdaa99c2d351d6d3bc3265a0d695ddd65571f8728b9ec78d"
    assert build_manifest().sha256 == "193f5e1e5dc7c7dd2e02a8337d96c45ab55906f959e4ae57be51a552e851427e"
    assert pilot.make_tape(*pilot.OFFLINE[0]).sha256 == "32ee7a7c478a4545c31a8ca0b6d65eb076f180352355ff6c87ac30e47864a1dc"
    assert set(asdict(Trip("a", "A_EB", 0, ()))) == {"bus_id", "line", "depart_time", "stops", "delay_s"}


@pytest.mark.parametrize("cell", p.CELLS)
def test_golden_replay(cell):
    h, sigma, rho, pressure = cell
    old = stochastic_manifest(pilot._PilotConfig(seed=DAY, headway_s=h, rho=rho, pressure_multiplier=pressure),
                              int(sigma.split("_")[1]))
    new = p.make_tape_p4(DAY, cell)
    assert new == old and new.to_json() == old.to_json()


def test_registry_and_pre_generation_rejection(monkeypatch):
    p.validate_partitions_p4()
    flat = [d for days in p.PARTITIONS.values() for d in days]
    assert len(flat) == len(set(flat))
    assert len(p.PANEL_4A) == len(p.PANEL_4B) == 36
    assert p.VAL_ALLOCATION == tuple(zip(p.VAL_P4, pilot.CELLS * 2))
    with pytest.raises(ValueError):
        p.validate_partitions_p4((1,), (1,))
    def trap(*args):
        pytest.fail("rejection must precede generation")
    monkeypatch.setattr(physics, "build_manifest", trap)
    for day in (p.SEALED_CONFIRM + p.FRESH_DEV_P3 + p.DONOR_P3 + p.ONLINE + p.CLOSED_DEV
                + (14001., True, 14000, 14017, 14917, 14333, p.VAL_P4[0], p.OFFLINE[0])):
        with pytest.raises(ValueError):
            p.make_tape_p4(day, CELL)
    monkeypatch.setattr(p, "VAL_ALLOCATION", tuple(reversed(p.VAL_ALLOCATION)))
    with pytest.raises(ValueError):
        p.make_tape_p4(DAY, CELL)


def test_checkpoint_contract_first(monkeypatch):
    def reject(path):
        assert path == p.TRAINING
        raise ValueError("contract rejected")
    monkeypatch.setattr(ctrl, "verify_training", reject)
    monkeypatch.setattr(ctrl, "_load", lambda *args: pytest.fail("unguarded load"))
    with pytest.raises(ValueError, match="contract rejected"):
        ctrl.frozen_student()


@pytest.mark.parametrize("b", (1, 2, 4))
def test_physical_geometry_and_ranks(b, tmp_path):
    tapes = [p.make_tape_p4(DAY, CELL, layout="panel4b", berth_capacity=b, flexible_share=f)
             for f in (0., .35, .7)]
    assert all(m.config.parking and m.config.berth_capacity == b and not m.config.independent_lanes
               for m in tapes)
    flexible = [{r.pid for r in m.passengers if len(r.eligible_lines) == 2} for m in tapes]
    assert flexible[0] < flexible[1] < flexible[2]
    for m in tapes:
        assert m.trips == tapes[0].trips
        for r, ref in zip(m.passengers, tapes[0].passengers):
            assert replace(r, eligible_lines=ref.eligible_lines) == ref
            if r.kind != "through":
                assert (len(r.eligible_lines) == 2) == (physics.rider_rank(DAY, r.pid) < m.config.flexible_share)
    compile_scenario(tapes[0], tmp_path)
    platforms = ET.parse(tmp_path / "busStops.add.xml").findall("busStop")
    assert all(float(s.get("endPos"))-float(s.get("startPos")) == 14.5*b+.5 for s in platforms)
    assert all(s.get("parking") == "true" for s in ET.parse(tmp_path / "bus_routes.rou.xml").iter("stop"))
    assert {s.get("lane") for s in platforms if "trunk0" in s.get("id")} == {"EB_trunk0_0", "WB_trunk0_0"}


def test_bridge_and_independent_lanes():
    shared = p.make_tape_p4(DAY, CELL, layout="panel4b")
    inline = p.make_tape_p4(DAY, CELL, layout="bridge")
    assert replace(shared, config=replace(shared.config, parking=False)) == inline
    separate = p.make_tape_p4(DAY, CELL, layout="split_lanes")
    assert separate.config.independent_lanes and separate.config.berths_per_lane == 2
    assert not p.make_tape_p4(DAY, CELL, layout="captive_four").config.independent_lanes
    for options in (dict(berth_capacity=3), dict(layout="panel4b", parking=False), dict(kappa=.2)):
        with pytest.raises(ValueError):
            p.make_tape_p4(DAY, CELL, **options)


@pytest.mark.parametrize("h,count", ((180, 12), (360, 24), (600, 40)))
def test_hourly_demand_and_matched_donor(h, count):
    cell = (h, 0., .5, 1.15)
    m, donor = [p.make_tape_p4(d, cell, fixed_hourly_demand=480.) for d in (DAY, 14901)]
    assert m.config.nominal_load == count and m.trips == donor.trips
    assert len(m.passengers) == 3360
    assert FastSimulator(m).tracker.config.nominal_load == 40


def test_jitter_is_batch_specific():
    ordinary = p.make_tape_p4(DAY, CELL)
    m = p.make_tape_p4(DAY, CELL, signals=True, feeder_jitter_s=30)
    assert len({m.config.signal_offset(i) for i in (4, 5, 6)}) == 3
    original = {r.pid: r for r in ordinary.passengers}
    offsets = {}
    for r in m.passengers:
        ref = original[r.pid]
        if r.kind != "transfer":
            assert ref == r
        else:
            delta = r.depart_time - ref.depart_time
            assert abs(delta) <= 30
            assert offsets.setdefault((r.origin_stop, ref.depart_time), delta) == delta
    assert len(set(offsets.values())) > 1


@pytest.mark.parametrize("h,sigma", ((180, 22.5), (360, 72), (600, 120)))
def test_physical_clock_streams(h, sigma):
    tapes = [p.make_tape_p4(DAY, (h, sigma, .5, 1.), kappa=k) for k in (1, .5, 0)]
    for m in tapes[1:]:
        assert m.passengers == tapes[0].passengers
        assert all(physics.link_delay(a, 1) == physics.link_delay(b, 1)
                   for a, b in zip(m.trips, tapes[0].trips))
        assert any(physics.link_delay(t, 1) != physics.link_delay(t, 2) for t in m.trips)
        assert all(-45 <= physics.link_delay(t, i) <= (125 if h == 600 else 75)
                   for t, i in product(m.trips, (1, 2)))


def test_future_prefix_invariance():
    tape = p.make_tape_p4(DAY, CELL, kappa=.5)
    target = next(t for t in tape.trips if isinstance(t, physics.SplitTrip))
    changed = replace(target, delay_link2_s=70 if target.delay_link2_s != 70 else 0)
    altered = replace(tape, trips=tuple(changed if t == target else t for t in tape.trips))

    def prefix(m):
        sim = FastSimulator(m)
        choose = ctrl.bind("L_MPC_p4", sim.tracker)
        encode = Encoder(sim.tracker)
        result = []
        while True:
            obs = sim.next_decision()
            hold = choose(obs)
            result.append((obs, hold, tuple(a.tobytes() for a in encode(obs, True)),
                           list(sim.events), dict(sim.boarded), dict(sim.alighted), dict(sim.carrier)))
            sim.apply_hold(hold)
            if obs["bus_id"] == target.bus_id and obs["stop_index"] == 1:
                return result
    assert prefix(tape) == prefix(altered)


def test_sensor_delay_and_drop_are_rival_only():
    m = p.make_tape_p4(DAY, CELL)
    trip, other = m.trips[0], m.trips[2]
    router = Sensor(delay_s=30).factory()(m, True)
    router.arrive(trip, 0, 100, 3)
    router.observe(other, 2, 129, 1, 0)
    assert trip.bus_id not in router.policy_view.last_load
    router.observe(trip, 2, 129, 1, 0)
    assert router.policy_view.last_load[trip.bus_id] == 3
    router.observe(other, 2, 130, 1, 0)
    assert router.policy_view.last_event_time[trip.bus_id] == 100
    for drop in (.25, .5):
        router = Sensor(drop=drop).factory()(m, True)
        for i, t in enumerate(m.trips):
            router.arrive(t, 0, 100+i)
        assert 0 < router.dropped < len(m.trips) == len(router.own.last_load)
        assert len(router.rival.last_load) == len(m.trips) - router.dropped


def test_q_zero_has_no_clean_timestamp_channel():
    m = p.make_tape_p4(DAY, CELL)
    trip, other = m.trips[0], m.trips[2]
    def view(elapsed, q):
        r = Sensor(q=q).factory(dict(mean=2., sd=37., validation_sha256=p.VAL_SHA256))(m, True)
        r.depart(trip, 0, 100)
        r.arrive(trip, 1, 100+elapsed)
        r.depart(trip, 1, 110+elapsed)
        obs = r.observe(other, 2, 300, 1, 0)
        return obs, vars(r.policy_view)
    assert view(70, 0) == view(170, 0)
    assert view(70, 1) != view(170, 1)
    with pytest.raises(ValueError):
        Sensor(drop=.25).factory()(p.make_tape_p4(DAY, CELL, kappa=.5), True)
    with pytest.raises(ValueError):
        Sensor(q=.5).factory()


def test_event_only_and_calibrated_slope():
    m = p.make_tape_p4(DAY, CELL)
    t = m.trips[0]
    for s, expected in ((Sensor(event_only=True), 0), (Sensor(), 30), (Sensor(calibrated=True), 17)):
        r = s.factory(dict(alpha=2, beta=.5, sd=1, validation_sha256=p.VAL_SHA256))(m, True)
        r.depart(t, 0, 100)
        r.arrive(t, 1, 245)
        r.depart(t, 1, 253)
        assert r.rival.eta[t.bus_id][2] == 253+115+expected+r.rival.dwell[2]


def test_occupancy_cost_and_controller_binding():
    ends = np.array([2., 10.])
    costs = [ctrl.berth_cost([(1, 10), (3, 8)], b, 0, ends) for b in (1, 2, 4)]
    assert costs[0][1] > costs[1][1] > costs[2][1] == costs[1][0] == 0
    for arm in ctrl.CAP:
        sim = FastSimulator(p.make_tape_p4(DAY, CELL, layout="panel4b", berth_capacity=2))
        choose = ctrl.bind(arm, sim.tracker)
        while True:
            obs = sim.next_decision()
            action = choose(obs)
            assert action in pilot.menu(obs)
            if obs["stop_index"] == 3:
                break
            sim.apply_hold(action)


def test_overload_recovery_and_exact_integral():
    m = p.make_tape_p4(DAY, (360, 75, .5, 1.4))
    extended = physics.with_recovery(m)
    assert m.config.nominal_load == 56 and extended.passengers is m.passengers
    assert len(extended.trips) == len(m.trips) + 80
    runs = []
    for tape in (m, extended):
        sim = FastSimulator(tape, forecast_mode=Sensor().factory())
        runs.append(sim.run(ctrl.bind("L_MPC_p4", sim.tracker.policy_view)))
    r = physics.recovery_metrics(*runs, m.config.horizon_s)
    assert r["extra_bus_hours"] > 0 and r["final_completion"] == 1 and not r["residual_queue"]
    base = runs[0]
    assert base["waiting_combined"] > 0
    assert base["mechanisms"]["queue_area_pax_s"] == pytest.approx(base["W_combined"] * len(m.passengers))
    assert all(not v["hold"] for v in runs[1]["log"] if v["bus_id"].startswith("recovery_"))


@pytest.mark.parametrize("b,parking,simultaneous", [(1, False, False), (1, True, False)] +
                         list(product((2, 4), (False, True), (False, True))))
def test_live_merge_tie(b, parking, simultaneous):
    row = native.fixture(b, parking, simultaneous)
    assert row["peak"] == min(2, b) and row["different_visits"] == 0
    times = row["native"]["merge"]
    for first, second in (("B_EB", "A_EB"), ("A_WB", "B_WB")):
        assert times[first][0] < times[second][0]
        if b == 1:
            assert times[first][1] < times[second][0]
        elif simultaneous:
            assert times[first][1] == times[second][1]
        else:
            assert times[first][1] > times[second][1]


def test_resource_limits():
    for workers in (0, 9):
        with pytest.raises(ValueError):
            ctrl.train(workers)
    for workers in (0, 7):
        with pytest.raises(ValueError):
            native.run(workers)


def test_optional_clock_identity():
    t = Trip("x", "A_EB", 0., (), 20.)
    assert physics.with_clocks(t) is t
    with pytest.raises(ValueError):
        physics.with_clocks(t, delay_link1_s=3)
    with pytest.raises(ValueError):
        physics.with_clocks(t, -46., 0.)


def test_live_counterfactual_prefix_and_speed_reset():
    m = p.make_tape_p4(DAY, CELL)
    def trace(second):
        t = physics.with_clocks(Trip("test_EB", "A_EB", 0, m.config.route("A_EB")), 17., second)
        rival = Trip("rival_EB", "B_EB", 12, m.config.route("B_EB"))
        tape = replace(m, trips=(t, rival), passengers=())
        fast, live = native._pair(tape, lambda tracker: ctrl.bind("L_MPC_p4", tracker))
        assert native._visits(fast) == native._visits(live)
        v = native._visits(live)
        cutoff = v[t.bus_id, 1]["departure_time"]
        assert v[t.bus_id, 1]["arrival_time"] - v[t.bus_id, 0]["departure_time"] == 132
        assert v[t.bus_id, 2]["arrival_time"] - cutoff == 115 + second
        assert v[t.bus_id, 3]["arrival_time"] - v[t.bus_id, 2]["departure_time"] == 54
        return cutoff, [row for row in live["log"] if row["decision_time"] <= cutoff]
    assert trace(-30) == trace(60)


@pytest.mark.parametrize("ledger", [False, True])
def test_refill_reservation_prevents_rear_entry_at_capacity(ledger):
    m = p.make_tape_p4(DAY, CELL, layout="panel4b", berth_capacity=2)
    trips = tuple(Trip(f"{line}{i}", line, when, m.config.route(line))
                  for i, (line, when) in enumerate(zip(("B_EB", "A_EB")*2, (0, 20, 30, 71))))
    sim = FastSimulator(replace(m, trips=trips, passengers=()))
    result = sim.run(lambda obs: 60 if obs["stop_id"] == "EB_trunk0" else 0, ledger=ledger)
    rows = result["log"] + list(result["terminal_log"].values())
    merge = [(v["bus_id"], v["arrival_time"], v["departure_time"]) for v in rows
             if v["stop_id"] == "EB_trunk0"]
    assert merge[:3] == [("B_EB0", 305, 370), ("A_EB1", 324, 389), ("B_EB2", 377, 442)]
    assert merge[3][0] == "A_EB3" and merge[3][1] >= 389
    assert not any(sim.pending_refills.values()) and not sim.entering
    for stop in {v["stop_id"] for v in rows}:
        intervals = [(v["arrival_time"], v["departure_time"]) for v in rows if v["stop_id"] == stop]
        assert max(sum(a <= tick < d for a, d in intervals) for tick, _ in intervals) <= 2


def test_refill_rechecks_before_service_if_capacity_was_lost():
    sim = FastSimulator(p.make_tape_p4(DAY, CELL, layout="panel4b", berth_capacity=2))
    bus = next(iter(sim.trips))
    sim.position[bus] = 3
    stop = sim._platform(bus)
    sim.pending_refills[stop].add(bus)
    sim.entering.add(stop)
    sim.berths[stop] = ["front", "rear"]
    sim._admit(bus)
    assert sim.berths[stop] == ["front", "rear"] and bus not in sim.visits
    assert not sim.pending_refills[stop] and stop not in sim.entering
    assert list(sim.blocked[stop]) == [(bus, sim.now)]


def test_b4_immediate_entry_preserves_pending_reservation():
    from bus_h2o.network_b.fast_sim import _ADMIT

    sim = FastSimulator(p.make_tape_p4(DAY, CELL, layout="panel4b", berth_capacity=4))
    first, second = [t.bus_id for t in sim.trips.values() if t.line.endswith("_EB")][:2]
    for bus in (first, second):
        sim.position[bus] = 3
        sim.riders[bus] = []
    stop = sim._platform(first)
    sim.entering.add(stop)
    sim._schedule(sim.now + 5, _ADMIT, first)
    sim.parked_rear.add(second)
    sim._approach(second, sim.now)
    assert sim.berths[stop] == [second] and stop in sim.entering
    assert sim.pending_refills[stop] == {first}
    sim.now += 5
    sim._admit(first)
    assert sim.berths[stop] == [second, first]
    assert stop not in sim.entering and not sim.pending_refills[stop]


@pytest.mark.parametrize("b,count", ((1, 4), (2, 3), (2, 4), (4, 4)))
def test_live_occupancy_boundary(b, count):
    from .audit import saturation
    r = saturation(b, count)
    if (b, count) == (2, 4):
        assert not r["accepted"] and "berth capacity exceeded" in r["rejection"]
        assert sum(float(row["started"]) <= 378 < float(row["ended"]) for row in r["stops"]
                   if row["busStop"] == "EB_trunk0") == 3
    else:
        assert r["accepted"] and r["comparison"]["peak"] == b
        assert not r["comparison"]["different_visits"]


def test_released_evidence_is_complete():
    path = p.DIAGNOSTICS / "stage41_physics_native_report.json"
    evidence = json.loads(path.read_text())["scientific_evidence"]
    assert evidence["training"]["teacher_rows"] == sum(evidence["training"]["per_episode"]) == 193536
    assert evidence["training"]["validation_episodes"] == len(p.VAL_P4)*len(p.LAYOUTS)*2*2*3
    assert [f["seed"] for f in evidence["training"]["fits"]] == list(p.SEEDS)
    assert evidence["audit"]["golden"]["replays"] == 256
    assert {r["regime"] for r in evidence["summary"]} == set(native.REGIMES) | {"Fixed recovery"}
    for r in evidence["summary"]:
        assert r["episodes"] == 6 and not any(r["safety"].values())
        assert r["different_actions"] == r["different_visits"] == r["different_passengers"] == 0
        assert r["max_abs_contrast"] == r["max_abs_fleet_s"] == 0
    for fit in evidence["audit"]["fits"]:
        assert fit["n"] == 5120 and abs(fit["corr"] - fit["kappa"]) < .03
        assert fit["rmse_fit"] <= fit["rmse_frozen"] + 1e-10
    for day in native.DAYS:
        sensors = [r for r in evidence["audit"]["sensors"] if r["day"] == day and r["arm"] in ARMS]
        assert len(sensors) == len(ARMS) and len({r["sha256"] for r in sensors}) == 1
        for row in sensors:
            assert set(row["lead"]) == {"1", "2"}
            for score in row["lead"].values():
                assert score["n"] > 0 and score["rmse"] >= score["mae"] >= 0
                assert score["order_error"] == score["order_errors"] / score["order_pairs"]
