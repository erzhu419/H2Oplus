"""Live Changsha service gates and paired counterfactual checks for Route A."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a.causal_prior import load_prior
from bus_h2o.route_a.continuation import (
    ROUTE_NAMES, fast_accounting, prepared_scenario,
)
from bus_h2o.route_a.fixed_table import FixedFloorTable, fixed_table_empirical
from bus_h2o.route_a.fleet_blocks import CausalResourceMask, fleet_metrics, fleet_metrics_from_snapshot
from bus_h2o.route_a.planned_comparators import (
    fit_closed_loop_floor, fit_low_dim_overlay, fit_timetable_s_star, redesign_timetable,
)
from bus_h2o.route_a.shocks import TRUNK_EDGES, SumoSpeedDrop, speed_factor

A0, A1, A2 = pilot.CORE_ARMS[:3]


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    return pilot.generate_scenario(scenario_root=tmp_path_factory.mktemp("v2_scenarios"))


def _diagnostics(path, exits, departed):
    log = (path / "errors.log").read_text().lower()
    assert not any(word in log for word in ("teleport", "collision", "stop ", "wrong stop", "error:"))
    trips = ET.parse(path / "tripinfo.xml")
    assert all(t.get("vaporized") in ("", "end") for t in trips.iter("tripinfo"))
    persons = {p.get("id"): p for p in trips.iter("personinfo") if float(p.get("depart")) >= 0}
    assert persons.keys() == set(departed)
    rides = Counter((pid, r.get("vehicle"), float(r.get("arrival")))
                    for pid, p in persons.items() for r in p.findall("ride")
                    if float(r.get("arrival")) >= 0)
    assert rides == Counter((pid, bus, time) for pid, bus, _, time in exits)
    stops = {(s.get("id"), s.get("busStop")): s for s in ET.parse(path / "stops.xml").iter("stopinfo")}
    unloads = Counter((bus, stop) for _, bus, stop, _ in exits)
    for key, stop in stops.items():
        assert int(stop.get("unloadedPersons")) == unloads[key]
    for _, bus, sid, time in exits:
        if (bus, sid) in stops:  # Visits in progress may be censored.
            stop = stops[bus, sid]
            assert float(stop.get("started")) <= time <= float(stop.get("ended"))
    return stops, trips


def _check_visit(row, stops):
    assert row["service_ready_time"] - row["arrival_time"] == row["base_dwell_actual"] >= 4
    assert row["missed_alighting_events"] == 0
    if row["realized_departure_time"] is None:
        return
    stop = stops[row["bus_id"], row["stop_id"]]
    assert float(stop.get("started")) == row["arrival_time"]
    assert float(stop.get("ended")) == row["realized_departure_time"]
    assert row["realized_departure_time"] >= row["door_close_time"] >= max(
        row["service_ready_time"] + row["quantized_hold"], row["last_exchange_end"])
    assert row["realized_additional_hold"] == (
        row["quantized_hold"] + row["exchange_overrun_seconds"] + row["blocked_seconds"]
    )


@pytest.mark.parametrize("hold", [0, 1, 2, 5, 15, 30, 60])
def test_live_serial_exchange_and_close_tick(scenario, tmp_path, hold):
    """Four board plus four alight, then three arrive at cutoff, +1 and +2."""
    online = pilot.configure_runtime()
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge

    stops = ["7X01_7S26", "7X02", "7X03"]
    edges = ["E_J393_J395.150", "E_J323_J298.150", "E_J298_J297.270"]
    routes = ET.Element("routes")
    objects = ET.Element("passenger_obj_xml")

    def add(pid, i, depart, pos):
        node = ET.SubElement(routes, "person", id=pid, depart=str(depart), departPos=pos)
        ET.SubElement(node, "walk", edges=edges[i], busStop=stops[i])
        ET.SubElement(node, "ride", {"from": edges[i], "to": edges[i + 1],
                                     "busStop": stops[i + 1], "lines": "7X"})
        ET.SubElement(objects, "passenger_obj", passenger_id_s=pid, start_time_n=str(depart),
                      start_stop_id_s=stops[i], end_stop_id_s=stops[i + 1],
                      start_edge_id_s=edges[i], end_edge_id_s=edges[i + 1],
                      transfer_stop_id_s="", transfer_edge_id_s="")

    for group in (0, 1):
        for i in range(4):
            add(f"{group}-{i}", group, 500, "0")
    for i in range(3):
        # At the midpoint of the stop, access takes exactly one tick.
        add(f"late{i}", 1, 803 + hold + i, "13.5")
    ET.ElementTree(routes).write(tmp_path / "people.xml")
    ET.ElementTree(objects).write(tmp_path / "objects.xml")
    config = ET.parse(scenario / "scenario.sumocfg")
    files = [online.parent / "d_bus_rou/2_bus_timetable.rou.xml", tmp_path / "people.xml"]
    config.find("input/route-files").set("value", ",".join(map(str, files)))
    config.write(tmp_path / "fixture.sumocfg")
    bridge = SumoRLBridge(
        root_dir=str(online), sumo_cfg=str(tmp_path / "fixture.sumocfg"),
        passenger_obj_xml=str(tmp_path / "objects.xml"), seed=9101, route_a_service_v2=True,
        max_steps=1080, snapshot_times=(1080,), sumo_log_dir=tmp_path,
    )
    try:
        bridge.reset()
        assert bridge.route_a_strict
        while not bridge.done:
            for e in bridge.fetch_events()[0]:
                bridge.apply_action(e, hold if (e.bus_id, e.stop_id) == ("7X_2", "7X02") else 0)
    finally:
        bridge.shutdown()
    snap = bridge.snapshots[1080]
    assert snap["completed_count"] == snap["registered_count"] == 11
    visits, trips = _diagnostics(tmp_path, bridge.service.exits, snap["departed_ids"])
    for visit in bridge.service.log:
        _check_visit(visit, visits)
    row, = (r for r in bridge.decision_log if r["bus_id"] == "7X_2" and r["stop_id"] == "7X02")
    assert row["arrival_time"] == 784
    assert row["decision_time"] == row["service_ready_time"] == 804
    assert row["commanded_hold"] == row["quantized_hold"] == hold
    assert row["due_alight_at_arrival"] == 4
    assert row["eligible_wait_at_arrival"] == 4  # Includes the first native boarding.
    assert row["boarded_during_hold_ids"] == ["late0", "late1", "late2"]
    assert row["exchange_overrun_seconds"] == 7 and row["blocked_seconds"] == 0
    assert row["realized_departure_time"] == 811 + hold
    assert all(sid == stops[1 if pid.startswith("0-") else 2]
               for pid, _, sid, _ in bridge.service.exits)
    for i in range(3):
        walk = trips.find(f"personinfo[@id='late{i}']/walk")
        assert float(walk.get("arrival")) == 804 + hold + i


@pytest.mark.parametrize("arm", [A0, A2])
def test_live_passenger_reconciliation(scenario, tmp_path, arm):
    result = pilot.run_episode(scenario, arm, service_v2=True, horizon=4500,
                               sumo_diagnostics_dir=tmp_path)
    assert result["sumo_version"] == "1.25.0"
    assert result["background_vehicle_teleports"] == []
    assert result["service_audit"]["passed"]
    assert result["service_audit"]["service_seconds_per_passenger"]["alighting_bridge"] == 2.5
    snap = result["snapshots"][4500]
    assert snap["missed_alighting_events"] == snap["distinct_missed_alighting_passengers"] == 0
    ids = [pid for group in snap["counts"] for pid in snap[group + "_ids"]]
    assert sorted(ids) == snap["registered_ids"] and len(set(ids)) == len(ids) == 15079
    assert sum(snap["other_active_breakdown"].values()) == snap["counts"]["other_active"]
    assert snap["completed_trip_times"].keys() == set(snap["completed_trip_ids"])
    visits, trips = _diagnostics(tmp_path, result["physical_exits"], snap["departed_ids"])
    assert len(result["decision_log"]) > 500
    assert len({r["line_id"] for r in result["decision_log"]}) == 12
    assert any(r["terminal"] for r in result["uncontrolled_visits"])
    for row in result["decision_log"] + result["uncontrolled_visits"]:
        _check_visit(row, visits)
    assert snap["completed_trip_times"] == {
        t.get("id"): float(t.get("arrival")) for t in trips.iter("tripinfo")
        if t.get("vType") == "Bus" and float(t.get("arrival")) >= 0
    }
    expected = {p.get("id"): [ride.get("busStop") for ride in p.findall("ride")]
                for name in ROUTE_NAMES for p in ET.parse(scenario / name).iter("person")}
    for pid, _, stop, _ in result["physical_exits"]:
        assert expected[pid].pop(0) == stop
    assert all(not expected[pid] for pid in snap["completed_ids"])


def _fast(scenario, **options):
    from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
    base = next(p / "bus_h2o" for p in (ROOT, *ROOT.parents)
                if (p / "bus_h2o/calibrated_env/observation_speed_profiles_v7_v1.npz").exists())
    random.seed(9101)
    np.random.seed(9101)
    env = AllLinesSimEnv(
        str(base / "calibrated_env"), observation_schema="v7", observation_speed_seed=9101,
        network_xml=str(base / "network_data/a_sorted_busline_edge.xml"),
        route_a_service_v2=True, scenario_dir=scenario, **options,
    )
    env.reset()
    assert env.route_a_aligned
    return env


def _trace(env, arm, end=float("inf")):
    from bus_h2o.route_a_sim.pilot_1a_fast_counterpart import _event
    trace = []
    while not env.done and env.current_time < end:
        actions = {}
        for key, history in env.state.items():
            if not history:
                continue
            line, bus_id = key
            bus = env.line_map[line].bus_all[bus_id]
            obs = history[-1]
            event = _event(env.line_map[line], bus_id, obs)
            assert event.sim_time == env.current_time == bus._base_completion
            assert event.sim_time >= max(bus._stop_start_time + 4, bus._exchange_end)
            assert not bus._alighting
            assert (len(bus.passengers) == bus.capacity or
                    all(p.boarded for p in bus._initial_eligible_waiters))
            actions[key] = pilot.choose_hold(arm, event)
            trace.append((key, np.asarray(obs, dtype="<f8").tobytes(),
                          np.float64(actions[key]).tobytes()))
        env.step_to_event(actions)
    return trace


@pytest.mark.parametrize("arm", [A0, A1, A2])
def test_full_fast_physical_service(scenario, arm):
    env = _fast(scenario)
    trace = _trace(env, arm)
    assert len(trace) > 10000 and env.current_time == 24000
    snap = env.capture_full_system_snapshot()
    assert snap["missed_alighting_events"] == 0
    assert len(snap["registered_ids"]) == len(set(snap["departed_ids"])) == 15079
    assert sorted(snap["completed_ids"] + snap["unfinished_ids"]) == snap["registered_ids"]
    assert env.last_episode_journey_summary["journey_state_balance_error"] == 0
    assert len(snap["completed_trip_times"]) == len(snap["departed_trip_times"]) == 389
    for line in env.line_map.values():
        for bus in line.bus_all:
            assert not bus.passengers and len(bus.stop_records) == len(line.stations)
            assert all(end - start >= 4 for _, start, end in bus.stop_records)


def test_exact_fork_with_pending_decisions(scenario):
    env = _fast(scenario, resource_mask=CausalResourceMask(180))
    _trace(env, A2, end=6000)
    assert 6000 <= env.current_time < 6050
    fork = env.clone_state()
    draws = random.random(), np.random.random()
    trace = _trace(env, A2)
    final = env.capture_full_system_snapshot()
    mask_log = env.resource_mask.log
    env.restore_state(fork)
    assert draws == (random.random(), np.random.random())
    assert len(trace) > 5000 and trace == _trace(env, A2)
    assert env.resource_mask.log == mask_log
    assert env.capture_full_system_snapshot() == final


def test_paired_continuation(scenario):
    env = _fast(scenario, continuation=True)
    with prepared_scenario(scenario, continuation=True) as extended:
        meta = extended.metadata
        assert (meta["core_trip_count"], meta["tail_trip_count"]) == (389, 144)
        assert (meta["core_count"], meta["background_count"]) == (15079, 9066)
        assert {p["journey_id"]: p["source_departure_time"]
                for p in env._pending_initial_journeys} == extended.departures
        assert all(pid.startswith("bg_") == (t >= 18000) and 0 <= t < 25200
                   for pid, t in extended.departures.items())
        assert len(env.line_map) == 12
        for line, model in env.line_map.items():
            times = [trip.launch_time for trip in model.timetables]
            assert times == [extended.published_launches[f"{line}_{i+1}"] for i in range(len(times))]
            core = [t for t in times if t < 18000]
            gap = core[-1] - core[-2]
            tail = times[len(core):]
            assert 18000 <= tail[0] < 18000 + gap and tail[-1] <= 25200 < tail[-1] + gap
            assert all(b - a == gap for a, b in zip(tail, tail[1:]))
            assert (tail[0] - core[-1]) % gap == 0
    assert env.prior.sha256 != load_prior().sha256
    bins = [rates for stops in env.prior.rates.values() for rates in stops.values()]
    assert all(len(r) == 7 and r[4] == r[5] == r[6] for r in bins)
    assert any(r[6] > 0 for r in bins)
    _trace(env, A0)
    assert env.current_time == 28800
    snapshot = env.capture_full_system_snapshot()
    assert snapshot["missed_alighting_events"] == 0
    assert len(snapshot["completed_trip_times"]) == 533
    metrics = fast_accounting(env)
    core, bg, all_ids = metrics["core"], metrics["background"], metrics["combined"]
    assert core["N"] == sum(row["N"] for row in metrics["entry_bands"].values()) == 15079
    assert bg["N"] == 9066 and all_ids["N"] == core["N"] + bg["N"]
    assert core["R_phys_24000"] <= core["R_phys_final"] > 0.99
    for field in ("accrued_wait_seconds", "accrued_in_vehicle_seconds", "completed_count"):
        assert core[field] + bg[field] == all_ids[field]
    for row in (core, bg, all_ids):
        assert row["Y"] == pytest.approx(2 * row["W"] + row["V"])
    smoke = pilot.run_episode(scenario, A0, continuation=True, horizon=700)
    assert smoke["inputs"]["trip_count"] == 533
    assert smoke["prior_sha256"] == env.prior.sha256
    assert smoke["snapshots"][700]["registered_count"] == all_ids["N"]


def _xml_journeys(folder):
    return {
        person.get("id"): (float(person.get("depart")),
                           tuple((stage.tag, tuple(sorted(stage.attrib.items()))) for stage in person))
        for name in ROUTE_NAMES for person in ET.parse(folder / name).iter("person")
    }


def _sumo_prefix(inputs, shock, end):
    """Run the same bus-only network for each arm, with the full passenger inputs."""
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge, traci
    config = ET.parse(inputs.config_path)
    files = config.find("input/route-files")
    files.set("value", ",".join(p for p in files.get("value").split(",")
                                if Path(p).parent == inputs.root_dir))
    config.write(inputs.config_path)
    bridge = SumoRLBridge(
        root_dir=str(inputs.root_dir), sumo_cfg=str(inputs.config_path),
        passenger_obj_xml=str(inputs.passenger_obj_xml), seed=9101, route_a_service_v2=True,
        published_launches=inputs.published_launches, max_steps=end, shock_type=shock,
    )
    trace = []
    try:
        bridge.reset()
        initial = {e: traci.lane.getMaxSpeed(e + "_0") for e in TRUNK_EDGES}
        while not bridge.done:
            for e in bridge.fetch_events()[0]:
                hold = pilot.choose_hold(A2, e)
                trace.append((e.sim_time, json.dumps(asdict(e), sort_keys=True), hold))
                bridge.apply_action(e, hold)
        if shock == "speed_drop_primary":
            assert all(traci.lane.getMaxSpeed(e + "_0") == cap * .70 for e, cap in initial.items())
            bridge.speed_drop.update(traci, 9300)
            for edge, cap in initial.items():
                assert traci.lane.getMaxSpeed(edge + "_0") == cap
            validation = SumoSpeedDrop("speed_drop_val")
            for t, f in ((10799, 1), (10800, .70), (11699, .70), (11700, 1)):
                validation.update(traci, t)
                assert all(traci.lane.getMaxSpeed(e + "_0") == cap * f for e, cap in initial.items())
    finally:
        bridge.shutdown()
    return trace


def test_clean_shock_prefixes_and_speed_restore(scenario):
    online = pilot.configure_runtime()
    base = _xml_journeys(scenario)
    assert len(base) == 15079
    nominal = _fast(scenario)
    prefix = _trace(nominal, A2, 6300)
    full = prefix + _trace(nominal, A2, 8400)
    post = _trace(nominal, A2, 9500)
    assert len(prefix) > 1000 and len(full) > len(prefix)
    with prepared_scenario(scenario, online_control=online) as data:
        reference = _sumo_prefix(data, "none", 8450)
    for shock, delta, cutoff in (("pulse_early", -600, 6300), ("pulse_late", 600, 6300),
                                 ("speed_drop_primary", 0, 8400)):
        env = _fast(scenario, shock_type=shock)
        with prepared_scenario(scenario, online_control=online, shock_type=shock) as data:
            changed = _xml_journeys(data.root_dir)
            assert changed.keys() == base.keys()
            assert data.metadata["shifted_passengers"] == (516 if delta else 0)
            for pid, (t, od) in base.items():
                expected = t + delta if 6900 <= t < 7500 else t
                assert changed[pid] == (expected, od)
            assert {p["journey_id"]: p["source_departure_time"]
                    for p in env._pending_initial_journeys} == data.departures
            observed = _sumo_prefix(data, shock, cutoff + 50)
            assert [r for r in observed if r[0] < cutoff] == [r for r in reference if r[0] < cutoff]
        assert _trace(env, A2, cutoff) == (prefix if delta else full)
        if delta:
            assert _trace(env, A2, 8400) != full[len(prefix):]
        else:
            assert _trace(env, A2, 9500) != post
    for shock, start in (("speed_drop_primary", 8400), ("speed_drop_val", 10800)):
        for t, f in ((start - 1, 1), (start, .7), (start + 899, .7), (start + 900, 1)):
            assert speed_factor(shock, "7S", "7S12_102S12_705S19", t) == f
            assert speed_factor(shock, "7S", "7S01_102S01", t) == 1


def test_fleet_matching_and_causal_projection():
    pair = [("a", "7S", 0, 600), ("b", "7X", 900, 1200)]
    result = fleet_metrics(pair)
    assert result["matching_size"] == result["min_fleet_lower_bound"] == 1
    assert result["same_line_min_fleet"] == 2 and result["active_bus_hours"] == .25
    assert fleet_metrics(pair, deadhead_s=1)["min_fleet_lower_bound"] == 2
    assert fleet_metrics(pair, recovery_s=301)["matching_size"] == 0
    assert fleet_metrics(pair, opposite_pairs=[])["matching_size"] == 0
    sequential = [pair[0], ("b", "7S", 600, 900)]
    assert fleet_metrics(sequential, recovery_s=0)["same_line_min_fleet"] == 1
    overlapping = [pair[0], ("b", "7S", 599, 900)]
    assert fleet_metrics(overlapping, recovery_s=0)["peak_active_vehicles"] == 2
    assert fleet_metrics(overlapping, recovery_s=0)["min_fleet_lower_bound"] == 2
    snapshot = dict(departed_trip_times={"a": 0, "b": 900}, completed_trip_times={"a": 600})
    with pytest.raises(ValueError):
        fleet_metrics_from_snapshot(snapshot, {"a": "7S", "b": "7X"})

    mask = CausalResourceMask(max_trip_hold_s=65, max_duty_s=3600)
    assert mask.project("a", 59.2, 40, now=100, duty_start=0) == 59.2
    assert mask.project("a", 30, 20, now=200, duty_start=0) == 5
    assert mask.log[-1]["feasible_baseline"] == 5
    assert mask.project("b", 40, 15, now=3000, duty_start=0, remaining_trip_s=100,
                        successor_start=3430, deadhead_s=10) == 20
    assert mask.project("c", 30, 15, now=3500, duty_start=0, remaining_trip_s=90) == 10
    assert mask.projection_rate == .75
    assert mask.project("c", 30, 20, now=3550, duty_start=0, remaining_trip_s=60) == 0
    assert mask.log[-1]["exogenous_infeasibility"]


def test_prior_and_immutable_comparators(scenario, tmp_path):
    prior = load_prior()
    prior.rates["7X"]["7X02"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        _fast(scenario, causal_prior=prior)
    with pytest.raises(ValueError):
        fit_closed_loop_floor((9201,))
    with pytest.raises(ValueError):
        redesign_timetable(-600)
    original, revised = redesign_timetable(), redesign_timetable(150)
    assert original.target_headways["7S_11"] == (300, 300)
    assert revised.target_headways["7S_11"] == (450, 300)
    with prepared_scenario(scenario, shift_seconds=150) as delayed:
        assert delayed.published_launches == original.launches
    with prepared_scenario(scenario, timetable_launches=revised.launches) as published:
        assert published.published_launches == revised.launches

    plan = fit_timetable_s_star((1201,), offsets=(0,), frequency_group_offsets=((0, 150),))
    table = fit_closed_loop_floor((1201,), timetable=plan)
    overlay = fit_low_dim_overlay((1201,), timetable=plan, closed_floor=table, profiles=((30,),))
    assert len(plan.provenance["scores"]) == 2 and len(overlay.provenance["scores"]) == 3
    assert overlay.provenance["timetable_sha256"] == plan.sha256
    path = tmp_path / "train.json"
    table.to_json(path)
    assert table == FixedFloorTable.from_json(path)
    key = next(iter(table))
    with pytest.raises(TypeError):
        table.floors[key] = 0
    event = SimpleNamespace(line_id=key[0], metadata={"trip_idx": key[1]}, stop_idx=key[2])
    assert fixed_table_empirical(event, table) == 60
    assert fixed_table_empirical(event, {key: 5}) == 5
    assert fixed_table_empirical(event, table) == 60


@pytest.mark.parametrize("hold", [0, 1, 2, 5, 15, 30, 60])
def test_fast_serial_exchange_and_terminal_guard(hold):
    from bus_h2o.route_a_sim.test_sim_alignment import _bus, _visit
    from bus_h2o.sim_core.passenger import Passenger
    bus = _bus()
    bus.route_a_service_v2 = True
    a, b, terminal = bus.effective_station
    due = [Passenger(-10, b, a) for _ in range(4)]
    bus.passengers = due.copy()
    a.waiting_passengers = [Passenger(0, a, b) for _ in range(4)]
    late = Passenger(20 + hold, a, b)
    assert _visit(bus, hold, [late]) == 23 + hold
    assert bus.service_completion_history[a.station_name] == [20]
    assert [p.arrive_time for p in due] == [9, 12, 14, 17]
    assert late.boarded and bus.missed_alightings == 0
    with pytest.raises(RuntimeError, match="past their destination"):
        bus._open_doors(terminal, 1000)


def test_pilot_cli_custom_table_and_mask(tmp_path):
    name = "9101_d1.00_A3_fixed_table_F_h_H"
    path = tmp_path / "table.json"
    table = FixedFloorTable({("7S", 1, 0): 21})
    table.to_json(path)
    pilot.main([
        "--blocks", "9101", "--demands", "1.00", "--arms", "A3_fixed_table_F_h_H",
        "--service-v2", "--continuation", "--shock", "pulse_early", "--trip-hold-cap", "10",
        "--custom-table-json", str(path), "--horizon", "900",
        "--scenario-root", str(tmp_path / "scenario"), "--output-dir", str(tmp_path),
        "--sumo-diagnostics-dir", str(tmp_path / "xml"),
    ])
    result = json.loads((tmp_path / (name + ".json")).read_bytes())
    assert result["table_sha256"] == table.sha256
    assert result["inputs"]["shifted_passengers"] == 516
    assert (tmp_path / "xml" / name / "tripinfo.xml").is_file()
    rows = result["decision_log"]
    assert any(row["resource_mask"]["requested_hold"] == 21 for row in rows)
    assert all(row["resource_mask"]["cumulative_trip_hold"] <= 10 for row in rows)
    assert result["resource_mask"]["projection_rate"] > 0
