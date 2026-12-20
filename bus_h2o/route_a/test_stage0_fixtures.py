"""Stage 0 acceptance gates. Run with the pinned LSTM-RL pytest."""

from __future__ import annotations

import csv
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

# The pytest console script does not add the namespace package root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bus_h2o import mdp_contract_v7 as mdp
from bus_h2o.passenger_time import PassengerTimeLedger
from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a.baseline_contract import (
    RouteAAudit, backward_subreason, compute_uncompressed_h_H,
)
from bus_h2o.route_a.causal_prior import load_prior
from bus_h2o.route_a.depot_shift import shifted_scenario
from bus_h2o.route_a.fixed_table import TABLE_PATH, fixed_table_empirical, fixed_table_starter


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    return pilot.generate_scenario(scenario_root=tmp_path_factory.mktemp("pilot"))


def _bridge(scenario, horizon, snapshots=()):
    online = pilot.configure_runtime()
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge

    return SumoRLBridge(
        root_dir=str(online), sumo_cfg=str(scenario / "scenario.sumocfg"),
        passenger_obj_xml=str(scenario / "passenger_objects.add.xml"),
        route_a_strict=True, max_steps=horizon, snapshot_times=snapshots, seed=9101,
    )


def test_uncompressed_identity():
    raw = np.zeros((2, mdp.RAW_EVENT_STATE_DIM))
    for field, value in {
        "forward_headway_seconds": 900, "backward_headway_seconds": [1260, 900],
        "target_forward_headway_seconds": 180, "target_backward_headway_seconds": 180,
        "forward_bus_present": 1, "backward_bus_present": 1, "bus_capacity": 50,
    }.items():
        raw[:, mdp.RAW_EVENT_STATE_INDEX[field]] = value
    old = mdp.raw_event_to_local_canonical_v7(raw, [25])
    canonical, baseline = mdp.raw_event_to_local_canonical_v7(raw, [25], route_a_strict=True)
    np.testing.assert_array_equal(old, canonical)
    np.testing.assert_array_equal(canonical[0], canonical[1])
    np.testing.assert_array_equal(baseline, [60.0, 0.0])
    raw[1, mdp.RAW_EVENT_STATE_INDEX["backward_headway_seconds"]] += 2**-20
    _, precise = mdp.raw_event_to_local_canonical_v7(raw[1], [25], route_a_strict=True)
    assert precise == 2**-21
    assert compute_uncompressed_h_H(120, 180, 1, None, None, 0) == 30
    assert compute_uncompressed_h_H(None, None, 0, 200, 180, 1) == 10
    assert compute_uncompressed_h_H(100, 180, 0, 500, 180, 0) == 0
    assert compute_uncompressed_h_H(0, 180, 1, 60, 180, 1) == 30
    assert compute_uncompressed_h_H(181, 180, 1, 180, 180, 1) == 0
    assert compute_uncompressed_h_H(0, 180, 1, 900, 180, 1, max_hold=12) == 12


def test_strict_packed_operating_clock():
    events = np.zeros((1, mdp.RAW_EVENT_STATE_DIM))
    for field, value in {
        "sim_time_seconds": 3600, "bus_capacity": 50,
        "target_forward_headway_seconds": 180, "target_backward_headway_seconds": 180,
    }.items():
        events[0, mdp.RAW_EVENT_STATE_INDEX[field]] = value
    progress = mdp.CANONICAL_STATE_INDEX["horizon_progress"]
    strict = []
    for horizon in (24000, 27000):
        config = mdp.TransitMDPConfigV7(horizon_seconds=horizon)
        packed = mdp.pack_event_batch_v7(events, 0, config=config)
        strict.append(mdp.raw_state_to_canonical_v7(packed, [25], config, route_a_strict=True))
        legacy = mdp.raw_state_to_canonical_v7(packed, [25], config)
        assert legacy[progress] == np.float32(3600 / horizon)
    np.testing.assert_array_equal(*strict)
    assert strict[0][progress] == np.float32(0.15)


def _one_departure(pid, wait):
    ledger = PassengerTimeLedger()
    ledger.reset(0, waiting_passengers=1)
    ledger.set_counts(wait, waiting_passengers=0, in_vehicle_passengers=0)
    ledger.advance_to(1200)
    bridge = SimpleNamespace(
        bus_obj_dic={}, passenger_obj_dic={"p1": None, "p2": None},
        departed_passenger_ids={pid}, completed_passenger_times={pid: wait},
        active_passenger_ids=set(), passenger_time_ledger=ledger,
        departed_trip_ids=set(), departed_trip_times={}, completed_trip_times={},
    )
    audit = RouteAAudit(bridge, None)
    audit._transition({pid}, set(), {pid: 0}, 2, wait)
    api = SimpleNamespace(person=SimpleNamespace(getIDList=lambda: ()))
    return audit.snapshot(bridge, api, None, 1200)


def test_departed_cohort_and_exact_matched_welfare():
    reference = _one_departure("p1", 10)
    assert reference["registered_count"] == 2
    assert reference["departed_ids"] == ["p1"] and reference["departed_count"] == 1
    assert reference["not_yet_departed_ids"] == ["p2"]
    assert reference["unfinished_ids"] == [] and reference["unfinished_count"] == 0
    assert reference["passenger_seconds_by_id"] == {"p1": 20}
    assert reference["welfare_seconds_per_passenger"] == 20.0
    assert reference["wait_seconds_per_passenger"] == 10.0
    assert reference["in_vehicle_seconds_per_passenger"] == 0.0
    assert reference["completion_rate"] == 1.0
    candidate = _one_departure("p1", 5)
    pair = pilot.matched_pair(reference, candidate)
    assert pair["both_complete"] == 1 and pair["neither_complete"] == 0
    assert pair["both_complete_delta_seconds_per_passenger"] == -10.0
    assert pair["delta_welfare_seconds_per_passenger"] == -10.0
    with pytest.raises(ValueError, match="departed cohort"):
        pilot.matched_pair(reference, _one_departure("p2", 5))
    with pytest.raises(ValueError, match="passenger-seconds"):
        pilot.matched_pair(reference, dict(candidate, accrued_wait_seconds=5 + 1e-12))
    with pytest.raises(ValueError, match="Reported welfare"):
        pilot.matched_pair(reference, dict(candidate, welfare_seconds_per_passenger=5.0))


@pytest.mark.parametrize("now", [24000, 27000])
def test_full_snapshot_requires_every_person_and_trip(now):
    trips = {f"bus_{i}" for i in range(389)}
    snapshot = dict(time_seconds=now, registered_ids=["p1", "p2"], departed_ids=["p1"],
                    departed_trip_ids=sorted(trips), completed_trip_ids=sorted(trips))
    with pytest.raises(RuntimeError, match="passenger IDs"):
        pilot._validate_full_snapshot(snapshot, trips)
    snapshot["departed_ids"] = snapshot["registered_ids"]
    pilot._validate_full_snapshot(snapshot, trips)
    for field in ("departed_trip_ids", "completed_trip_ids"):
        with pytest.raises(RuntimeError, match=field):
            pilot._validate_full_snapshot({**snapshot, field: ["unknown", *sorted(trips)[1:]]}, trips)


@pytest.mark.parametrize("name", ["save_obj_bus.add.xml", "save_obj_line.add.xml"])
def test_host_schedule_provenance(name, monkeypatch, scenario):
    original = pilot.sha256
    monkeypatch.setattr(pilot, "sha256",
                        lambda path: "changed" if path.name == name else original(path))
    with pytest.raises(RuntimeError, match=name):
        pilot.run_episode(scenario, "A4_depot_p150_h_H", horizon=1)


def test_reasons_and_integer_order():
    bus = SimpleNamespace(start_time_n=3600, bus_id_s="7X_2")
    assert backward_subreason(bus, True, 3600, set()) == "active"
    assert backward_subreason(None, False, 3600, set()) == "no_later_trip"
    assert backward_subreason(bus, False, 3599, set()) == "future_scheduled_launch"
    assert backward_subreason(bus, False, 3600, set()) == "due_but_unlaunched"
    assert backward_subreason(bus, False, 4600, {"7X_2"}) == "retired_or_other"
    buses = {
        f"{line}_{i}": SimpleNamespace(bus_id_s=f"{line}_{i}", belong_line_id_s=line, start_time_n=i)
        for line in ("7X", "102S") for i in (10, 2, 1)
    }
    audit = RouteAAudit(SimpleNamespace(bus_obj_dic=buses), None)
    assert [k for k, _ in audit.ordered_buses] == [
        "102S_1", "102S_2", "102S_10", "7X_1", "7X_2", "7X_10",
    ]


def test_frozen_floors_and_control_clock():
    prior = load_prior()
    bins = [rate for stops in prior.rates.values() for rates in stops.values() for rate in rates]
    assert len(bins) == 2295 and bins.count(0.0) == 387
    assert sum(bins) * 3600 == pytest.approx(15947)
    payload = json.loads(TABLE_PATH.read_bytes())
    assert payload["provenance"]["nominal_seeds"] == list(range(1201, 1211))
    assert payload["provenance"]["prior_sha256"] == prior.sha256
    assert any(row[3] == 5 for row in payload["rows"])
    for line, trip, stop, votes, floor in payload["rows"]:
        event = SimpleNamespace(line_id=line, metadata={"trip_idx": trip}, stop_idx=stop)
        assert fixed_table_empirical(event) == floor == (60 if votes >= 5 else 0)
    event = SimpleNamespace(
        forward_bus_present=True, backward_bus_present=False, sim_time=3600,
        onboard_passengers=10, bus_capacity=40, stop_idx=0,
        metadata=dict(b_x=2.0, causal_lambda=0.01, published_launch_time=3600,
                      final_trip=False, arrive_time=10, scheduled_arrival_time=42),
    )
    for event.stop_idx, floor in enumerate((60, 60, 30, 0)):
        assert fixed_table_starter(event) == floor
    assert pilot.choose_hold("A6_schedule_earliness", event) == 32
    assert pilot.choose_hold("A2_final_only", event) == 2
    assert pilot.choose_hold("A2_early_only", event) == 60
    for event.sim_time, hold in ((3599, 2), (3600, 60), (17999, 60), (18000, 2), (24000, 2)):
        assert pilot.choose_hold(pilot.CORE_ARMS[2], event) == hold
        assert pilot.choose_hold(pilot.CORE_ARMS[5], event) == hold
    event.sim_time = 3600
    event.stop_idx = 0
    event.forward_bus_present = False
    assert fixed_table_starter(event) == 0
    assert pilot.choose_hold(pilot.CORE_ARMS[2], event) == 2
    event.forward_bus_present = True
    event.metadata["published_launch_time"] = 18000
    assert fixed_table_starter(event) == 0
    event.metadata.update(final_trip=True, causal_lambda=0)
    assert pilot.choose_hold("A2_final_only", event) == 2
    event.metadata["causal_lambda"] = 0.01
    assert pilot.choose_hold("A2_final_only", event) == 60
    assert pilot.choose_hold("A2_early_only", event) == 2
    event.onboard_passengers = 11
    assert pilot.choose_hold(pilot.CORE_ARMS[2], event) == 2


def test_depot_shift(scenario):
    online = pilot.resolve_sumo_root() / "online_control"
    source = online.parent / "d_bus_rou/2_bus_timetable.rou.xml"
    original = online / "initialize_obj/save_obj_bus.add.xml"
    files = [source, original, *scenario.iterdir()]
    hashes = {p: sha256(p.read_bytes()).digest() for p in files}
    published = {v.get("id"): float(v.get("depart")) for v in ET.parse(source).findall("vehicle")}
    with shifted_scenario(scenario) as shifted:
        assert shifted.published_launches == published
        assert shifted.metadata["mode"] == "delayed_operation"
        assert str(shifted.timetable_xml) in shifted.config_path.read_text()
        launches = {v.get("id"): float(v.get("depart"))
                    for v in ET.parse(shifted.timetable_xml).findall("vehicle")}
        objects = ET.parse(shifted.bus_xml).findall("bus_obj")
        assert len(objects) == len(launches) == len(published) == 389
        assert list(launches.values()) == sorted(launches.values())
        previous = {}
        for obj in objects:
            key = obj.get("bus_id_s")
            line = obj.get("belong_line_id_s")
            t = published[key]
            expected = t + 150 if 3600 <= t < 18000 else t
            assert launches[key] == float(obj.get("start_time_n")) == expected
            assert previous.get(line, -1) < expected
            previous[line] = expected
        assert sum(t >= 18000 for t in launches.values()) == 6
    assert not shifted.config_path.exists()
    assert hashes == {p: sha256(p.read_bytes()).digest() for p in files}


def _prefix_case(scenario, dest, remove_future):
    """Keep both fixtures bus-only for speed. Change only future people."""
    dest.mkdir()
    config = ET.parse(scenario / "scenario.sumocfg")
    route_files = config.find("input/route-files")
    paths = [Path(x) for x in route_files.get("value").split(",")]
    routes = [p for p in paths if p.name == "2_bus_timetable.rou.xml"]
    removed = 0
    for name in ("passengers_direct.rou.xml", "passengers_transfer.rou.xml",
                 "passenger_objects.add.xml"):
        tree = ET.parse(scenario / name)
        is_route = name.endswith(".rou.xml")
        if is_route:
            routes.append(dest / name)
        if remove_future:
            field = "depart" if is_route else "start_time_n"
            for child in list(tree.getroot()):
                if float(child.get(field, "0")) >= 3601:
                    tree.getroot().remove(child)
                    removed += int(is_route)
        tree.write(dest / name)
    assert removed > 14000 if remove_future else removed == 0
    route_files.set("value", ",".join(map(str, routes)))
    config.write(dest / "scenario.sumocfg")
    return dest


def _prefix_trace(path):
    bridge = _bridge(path, 3601)
    trace = []
    prior = load_prior()
    try:
        bridge.reset()
        assert all(not s.passenger_arriver_rate_d for s in bridge.stop_obj_dic.values())
        while not bridge.done:
            events, _, _ = bridge.fetch_events()
            for e in events:
                assert e.sim_time == bridge.current_time <= 3600
                assert e.metadata["causal_lambda"] == e.eligible_arrival_rate_per_second == (
                    prior.rate(e.stop_id, e.line_id, e.sim_time)
                )
                action = pilot.choose_hold("A2_causal_h_H_60", e)
                trace.append((asdict(e), action))
                bridge.apply_action(e, action)
    finally:
        bridge.shutdown()
    assert len(trace) > 100 and trace[-1][0]["sim_time"] > 3500
    assert any(e["onboard_passengers"] for e, _ in trace)
    assert any(action > 0 for _, action in trace)
    return json.dumps(trace, sort_keys=True, allow_nan=False).encode()


def test_zero_future_prefix_dependence(scenario, tmp_path):
    full = _prefix_case(scenario, tmp_path / "full", False)
    truncated = _prefix_case(scenario, tmp_path / "truncated", True)
    assert _prefix_trace(full) == _prefix_trace(truncated)


def _assert_closed_hold(row):
    actual, requested = row["realized_additional_hold"], row["commanded_hold"]
    assert actual == row["realized_departure_time"] - row["decision_time"]
    assert actual >= requested, row
    # Fractional commands release on whole ticks. Check longer overruns for service.
    if actual > math.ceil(requested):
        assert row["boarded_during_hold"] > 0, row


def test_fail_closed_and_exact_release(scenario, monkeypatch):
    bridge = _bridge(scenario, 1200, (1200,))
    try:
        bridge.reset()
        from bus_h2o.sumo_env.rl_bridge import traci
        assert traci.getVersion()[1] == "SUMO 1.25.0"

        def fail(*args):
            raise traci.TraCIException("injected fault")

        events, _, _ = bridge.fetch_events()
        first = events[0]
        bus = bridge.bus_obj_dic[first.bus_id]
        for sensor in ("getPersonNumber", "getPersonCapacity"):
            # Re-emit this same physical visit with a broken sensor. Restore
            # the original visit and history before continuing the episode.
            with monkeypatch.context() as m:
                m.setattr(bridge, "pending_events", {})
                m.setattr(bus, "last_action_time", -1)
                m.setattr(bus, "service_completion_history", {first.stop_id: []})
                m.setattr(traci.vehicle, sensor, fail)
                with pytest.raises(RuntimeError, match="passenger count or capacity"):
                    bridge._collect_new_events(first.sim_time)
        # setStopParameter is the bridge's actual current-stop duration actuator.
        with monkeypatch.context() as m:
            m.setattr(traci.vehicle, "setStopParameter", fail)
            with pytest.raises(RuntimeError, match="failed to apply hold"):
                bridge.apply_action(first, 5)
        assert first.assigned_action is None and not bridge.decision_log
        commands = (0.0, 1.0, 5.0, 60.0)
        issued = 0
        while not bridge.done:
            for e in events:
                bridge.apply_action(e, commands[issued % len(commands)])
                issued += 1
            events, _, _ = bridge.fetch_events()
        assert len(bridge.decision_log) == issued
        exact = set()
        for index, row in enumerate(bridge.decision_log):
            assert row["commanded_hold"] == commands[index % len(commands)]
            if row["realized_departure_time"] is None:
                assert bridge._audit.open_visits[row["bus_id"]][0] is row
                assert traci.vehicle.isAtBusStop(row["bus_id"])
                assert row["realized_additional_hold"] is None
                continue
            _assert_closed_hold(row)
            if row["realized_additional_hold"] == row["commanded_hold"]:
                exact.add(row["commanded_hold"])
        assert exact == set(commands)
        assert bridge.snapshots[1200]["registered_count"] == 15079
    finally:
        bridge.shutdown()


def test_repeated_capacity_denials_and_hold_boarding():
    audit = RouteAAudit(SimpleNamespace(bus_obj_dic={}), None)
    audit.waiting = {"eligible", "other_line", "boarder"}
    api = SimpleNamespace(
        vehicle=SimpleNamespace(
            getPersonIDList=lambda _: ("rider", "boarder"),
            getPersonNumber=lambda _: 2,
            getPersonCapacity=lambda _: 2,
            getStops=lambda *_: [SimpleNamespace(stoppingPlaceID="s", depart=3605)],
        ),
        busstop=SimpleNamespace(getPersonIDs=lambda _: ("eligible", "other_line", "just_arrived")),
        person=SimpleNamespace(getStage=lambda pid: SimpleNamespace(
            line="7S 102S" if pid != "other_line" else "7X"
        )),
    )
    for bid in ("7S_2", "102S_2"):
        row = {"decision_time": 3600, "stop_id": "s"}
        audit.open_visits[bid] = row, {"rider"}
        bus = SimpleNamespace(bus_id_s=bid, belong_line_id_s=bid.split("_")[0])
        audit.departed(bus, "s", api, set(api.vehicle.getPersonIDList(bid)), set())
        assert row["boarded_during_hold_ids"] == ["boarder"]
        assert row["capacity_denied_ids"] == ["eligible"]
    assert audit.denied == {"eligible": 2}


def test_missed_alightings_use_current_ride_and_actual_departure(monkeypatch):
    pilot.configure_runtime()
    from bus_h2o.sumo_env import rl_bridge

    bridge = rl_bridge.SumoRLBridge.__new__(rl_bridge.SumoRLBridge)
    bridge.route_a_strict = True
    bridge.bus_obj_dic = {}
    bridge._audit = audit = RouteAAudit(bridge, None)
    bus = SimpleNamespace(bus_id_s="b", just_server_stop_data_d={"s": []})
    destinations = {
        "direct": ("", "s"), "alighted": ("", "s"), "through": ("", "later"),
        "first_leg": ("s", "later"), "second_leg": ("earlier", "s"),
        "already_transferred": ("s", "later"),
    }
    bridge.passenger_obj_dic = {
        pid: SimpleNamespace(transfer_stop_id_s=transfer, end_stop_id_s=end, passenger_state_s="Bus")
        for pid, (transfer, end) in destinations.items()
    }
    bridge._bus_onboard_passenger_ids = {"b": set(destinations)}
    onboard = set(destinations) - {"alighted"}
    api = SimpleNamespace(
        vehicle=SimpleNamespace(
            getPersonIDList=lambda _: tuple(onboard), getPersonNumber=lambda _: len(onboard),
            getPersonCapacity=lambda _: 50,
            getStops=lambda *_: [SimpleNamespace(stoppingPlaceID="s", depart=10)],
        ),
        person=SimpleNamespace(getStage=lambda pid: SimpleNamespace(
            type=rl_bridge.tc.STAGE_DRIVING, destStop="later" if pid == "already_transferred" else "s"
        )),
    )
    monkeypatch.setattr(rl_bridge, "traci", api)
    row = {"decision_time": 10, "stop_id": "s"}
    audit.open_visits["b"] = row, set(destinations)
    bridge._synchronize_bus_passenger_transition("b", "Stop", "Running", bus, 11)
    assert row["missed_alighting_ids"] == ["direct", "first_leg", "second_leg"]
    assert row["missed_alighting_events"] == row["distinct_missed_alighting_passengers"] == 3
    # A further miss without a decision still contributes to the episode.
    onboard.intersection_update({"first_leg"})
    bridge._synchronize_bus_passenger_transition("b", "Stop", "Running", bus, 20)
    assert sum(audit.missed_alightings.values()) == 4
    assert len(audit.missed_alightings) == 3


def test_real_libsumo_arms_and_reconciliation(tmp_path):
    buses = pilot.resolve_sumo_root() / "online_control/initialize_obj/save_obj_bus.add.xml"
    schedule = {}
    for trip in ET.parse(buses).findall("bus_obj"):
        schedule.setdefault(trip.get("belong_line_id_s"), []).append(float(trip.get("start_time_n")))
    output = tmp_path / "results"
    pilot.main([
        "--blocks", "9101", "--demands", "1.00", "--workers", "6",
        "--horizon", "4500", "--snapshots", "3600,4500",
        "--scenario-root", str(tmp_path / "scenarios"), "--output-dir", str(output),
    ])
    with (output / "summary.csv").open() as f:
        summaries = {(row["arm"], row["time_seconds"]): row for row in csv.DictReader(f)}
    assert len(summaries) == 12
    with (output / "matched_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 30
    for row in pairs:
        reference = summaries[row["reference"], row["time_seconds"]]
        assert sum(int(row[group]) for group in (
            "both_complete", "newly_complete", "newly_incomplete", "neither_complete"
        )) == int(row["departed_count"]) == int(reference["departed_count"])
    for arm in pilot.CORE_ARMS:
        result = json.loads(next(output.glob(f"*_{arm}.json")).read_text())
        assert result["sumo_version"] == "1.25.0"
        assert result["fleet_metrics"]["bus_hours"] > 0
        rows = result["decision_log"]
        assert len(rows) > 500
        order = [(r["decision_time"], r["line_id"], r["trip_idx"], r["bus_id"]) for r in rows]
        assert order == sorted(order)
        for row in rows:
            launches, index = schedule[row["line_id"]], row["trip_idx"]
            assert row["published_launch_time"] == launches[index]
            if index:
                assert row["target_forward_headway"] == launches[index] - launches[index - 1]
            if index + 1 < len(launches):
                assert row["target_backward_headway"] == launches[index + 1] - launches[index]
            assert row["I_b_subreason"] in {
                "active", "no_later_trip", "future_scheduled_launch",
                "due_but_unlaunched", "retired_or_other",
            }
            assert bool(row["I_b"]) == (row["I_b_subreason"] == "active")
            base = compute_uncompressed_h_H(
                row["forward_headway"], row["target_forward_headway"], row["I_f"],
                row["backward_headway"], row["target_backward_headway"], row["I_b"],
            )
            assert base == row["b_h_H"]
            expected = base
            if arm == "A0_zero":
                expected = 0
            elif arm == "A3_fixed_table_F_h_H":
                event = SimpleNamespace(line_id=row["line_id"], stop_idx=row["stop_index"], metadata=row)
                expected = max(base, fixed_table_empirical(event))
            elif arm in (pilot.CORE_ARMS[2], pilot.CORE_ARMS[5]):
                if (3600 <= row["decision_time"] < 18000 and row["I_f"] and not row["I_b"]
                        and row["causal_lambda"] > 0 and row["onboard_at_decision"] <= row["capacity"]/4):
                    expected = 60
            assert row["commanded_hold"] == expected
            assert row["missed_alighting_events"] == len(row["missed_alighting_ids"])
            assert row["distinct_missed_alighting_passengers"] == len(set(row["missed_alighting_ids"]))
            if row["realized_departure_time"] is not None:
                _assert_closed_hold(row)
                assert row["boarded_during_hold"] == len(row["boarded_during_hold_ids"])
                assert row["capacity_denied_count"] == len(row["capacity_denied_ids"])
        if arm in pilot.CORE_ARMS[4:]:
            assert result["depot_shift"]["trip_count"] == 389
        assert set(result["snapshots"]) == {"3600", "4500"}
        for t, snapshot in result["snapshots"].items():
            assert snapshot["time_seconds"] == int(t)
            summary = summaries[arm, t]
            for field in ("departed_count", "unfinished_count", "missed_alighting_events",
                          "distinct_missed_alighting_passengers"):
                assert int(summary[field]) == snapshot[field]
            launches = snapshot["departed_trip_times"]
            assert set(snapshot["completed_trip_ids"]) <= launches.keys()
            assert launches.keys() == set(snapshot["departed_trip_ids"])
            assert launches and all(0 <= launch < int(t) for launch in launches.values())
            assert int(summary["departed_trip_count"]) == len(launches)
            assert int(summary["completed_trip_count"]) == len(snapshot["completed_trip_ids"])
            counts = snapshot["counts"]
            assert set(counts) == {"completed", "waiting_at_stop", "onboard_bus",
                                   "transfer_walking", "not_yet_departed", "other_active"}
            ids = [pid for name in counts for pid in snapshot[name + "_ids"]]
            assert len(ids) == len(set(ids)) == sum(counts.values()) == 15079
            departed = set(snapshot["departed_ids"])
            assert departed == set(ids) - set(snapshot["not_yet_departed_ids"])
            assert set(snapshot["unfinished_ids"]) == departed - set(snapshot["completed_ids"])
            assert departed == snapshot["passenger_seconds_by_id"].keys()
            n = snapshot["departed_count"]
            assert 0 < n == len(departed) < 15079
            assert snapshot["unfinished_count"] == n - counts["completed"]
            assert snapshot["completion_rate"] == counts["completed"] / n
            total = sum(snapshot["passenger_seconds_by_id"].values())
            assert snapshot["welfare_seconds_per_passenger"] == total / n
            assert snapshot["wait_seconds_per_passenger"] == snapshot["accrued_wait_seconds"] / n
            assert snapshot["in_vehicle_seconds_per_passenger"] == snapshot["accrued_in_vehicle_seconds"] / n
            misses = snapshot["missed_alightings_by_id"]
            assert snapshot["missed_alighting_events"] == sum(misses.values())
            assert snapshot["distinct_missed_alighting_passengers"] == len(misses)
            assert counts["completed"] > 0 and counts["onboard_bus"] > 0
            assert snapshot["capacity_denied_count"] == sum(snapshot["denials_by_id"].values())
            assert snapshot["distinct_denied_passengers"] == len(snapshot["denials_by_id"])
