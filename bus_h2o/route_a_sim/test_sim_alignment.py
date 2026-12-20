"""Deterministic door, queue, decision and accounting fixtures for Pilot 1B."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.mdp_contract_v7 import RAW_EVENT_STATE_INDEX, transition_reward_v7
from bus_h2o.sim_core.journey import JourneyPassenger
from bus_h2o.sim_core.passenger import Passenger
from sim_core.bus import Bus, BusState
from sim_core.route import Route
from sim_core.sim import MultiLineEnv
from sim_core.station import Station

HOLDS = (0, 1, 2, 5, 15, 30, 60)


def _bus(line="7S", trip=0, launch=0, aligned=True):
    stops = [Station(int(i == 1), i, f"{line}{i:02}", True, None) for i in range(3)]
    for i, station in enumerate(stops):
        station.physical_stop_id = str(i)
        station.enable_shared_queue()
    links = [Route(i, a.station_name, b.station_name, 100, 10, None)
             for i, (a, b) in enumerate(zip(stops, stops[1:]))]
    bus = Bus(trip, trip, launch, True, links, stops, one_directional=True)
    bus.line_id_str = line
    if aligned:
        bus.configure_alignment(SimpleNamespace(
            align_decision_time_neighbors=True, align_open_door_hold_clock=True,
            align_keyed_runtime_rng=True, align_alighting_clock=True, runtime_seed=9921,
        ))
    bus._stop_start_time = launch
    bus._stop_station = stops[0].station_name
    return bus


def _drive(bus, now, hold=None, fleet=None):
    fleet = fleet or [bus]
    bus.drive(now, hold, fleet, False)
    if getattr(bus, "decision_pending", False):
        bus._prepare_for_action(now, fleet, False)


def _visit(bus, hold, arrivals=()):
    station = bus.last_station
    bus.exchange_passengers(0, False, station)
    for t in range(1, 200):
        for passenger in arrivals:
            if passenger.appear_time == t:
                station.waiting_passengers.append(passenger)
        _drive(bus, t, hold)
        if bus.state == BusState.TRAVEL:
            return bus.stop_records[-1][2]
    pytest.fail("bus failed to leave the stop")


@pytest.mark.parametrize("hold", HOLDS)
@pytest.mark.parametrize("load", (0, 48))
def test_exact_hold_and_close_tick(hold, load):
    # Empty mandatory dwell = 4 s, command at 5, controlled zero release at 6.
    deadline = 6 + hold
    for offset in (-1, 0, 1):
        bus = _bus()
        a, b, _ = bus.effective_station
        bus.passengers = [Passenger(0, a, b) for _ in range(load)]
        rider = Passenger(deadline + offset, a, b)
        release = _visit(bus, hold, [rider])
        assert rider.boarded == (offset <= 0)
        assert len(bus.passengers) == load + int(offset <= 0)
        # Service started after the command can extend a stop. A command
        # replaces any duration still pending at the action tick.
        expected = deadline
        if offset <= 0 and rider.appear_time > 5:
            expected = rider.appear_time + 3
        assert release == expected
        assert bus.service_completion_history[a.station_name] == [4]
    assert _visit(_bus(), hold) == deadline


@pytest.mark.parametrize("hold", HOLDS)
@pytest.mark.parametrize("load", (0, 48))
def test_late_fifo_boarding_clock_and_capacity(hold, load):
    bus = _bus()
    a, b, _ = bus.effective_station
    bus.passengers = [Passenger(0, a, b) for _ in range(load)]
    riders = [Passenger(6, a, b) for _ in range(4)]
    release = _visit(bus, hold, riders)
    starts = [6, 8, 10, 13] if load == 0 else [6, 8, None, None]
    assert [p.boarding_time for p in riders] == starts
    assert len(bus.passengers) == min(load + 4, 50)
    assert a.waiting_passengers == riders[50-load:]
    assert release == max(6 + hold, 16 if load == 0 else 11)
    assert bus.capacity_denials == (2 if load else 0)


@pytest.mark.parametrize("hold, missed, release", [(0, 2, 14), (5, 0, 20)])
def test_board_and_alight_compete_for_one_clock(hold, missed, release):
    # Observed with a 4+4 queue in both 1.25 and 1.27. First boarding is
    # already visible when the bridge estimates 4 + max(4*1.5, 3*2.5).
    bus = _bus()
    a, b, _ = bus.effective_station
    due = [Passenger(-10, b, a) for _ in range(4)]
    bus.passengers = due.copy()
    a.waiting_passengers = [Passenger(0, a, b) for _ in range(4)]
    assert _visit(bus, hold) == release
    assert bus._base_stop_duration == 11.5
    assert bus.service_completion_history[a.station_name] == [11.5]
    assert [p.arrive_time for p in due] == ([9, 12, None, None] if missed else [9, 12, 14, 17])
    assert bus.missed_alightings == missed
    assert len(bus.passengers) == 4 + missed


@pytest.mark.parametrize("first", ["7S", "102S"])
@pytest.mark.parametrize("full", [False, True])
def test_shared_stop_first_feasible_service(first, full):
    buses = {line: _bus(line) for line in ("7S", "102S")}
    other = next(line for line in buses if line != first)
    env = MultiLineEnv.__new__(MultiLineEnv)
    env.route_a_aligned = env.align_shared_stop_boarding = True
    env._stations_by_line = {
        line: {s.station_name: s for s in bus.effective_station} for line, bus in buses.items()
    }
    env._departed_journey_ids = set()
    env._created_ride_legs = 0
    leg = {"candidates": [
        dict(line_id=line, origin_stop=line+"00", destination_stop=line+"01")
        for line in buses
    ]}
    env._inject_leg(appearance_time=0, journey_id="j", leg_index=0,
                    legs=(leg,), source_departure_time=0)
    rider = buses[first].last_station.waiting_passengers[0]
    assert buses[other].last_station.waiting_passengers == [rider]
    assert sum(len(b.last_station.waiting_passengers) - b.last_station.additional_references
               for b in buses.values()) == 1
    for t, line in enumerate((first, other)):
        bus = buses[line]
        if t == 0 and full:
            bus.passengers = [Passenger(0, bus.last_station, bus.next_station) for _ in range(50)]
        bus.exchange_passengers(t, False, bus.last_station)
    winner = buses[other if full else first]
    assert rider.travel_bus is winner and rider.destination_station is winner.next_station
    assert sum(b.passengers.count(rider) for b in buses.values()) == 1
    assert all(not b.last_station.waiting_passengers for b in buses.values())
    assert all(b.last_station.additional_references == 0 for b in buses.values())


def test_predecessor_publication_and_follower_launch_during_dwell():
    lead, subject, follower = [_bus(trip=i, launch=2*i) for i in range(3)]
    a = lead.last_station
    a.waiting_passengers = [Passenger(0, a, lead.next_station) for _ in range(4)]
    lead.exchange_passengers(0, False, a)
    subject.exchange_passengers(2, False, subject.last_station)
    follower.absolute_distance = 12
    subject.absolute_distance = 112
    for t in range(1, 13):
        fleet = [lead, subject] if t < 4 else [lead, subject, follower]
        _drive(lead, t, fleet=fleet)
        if t < 12:
            assert lead.service_completion_history[a.station_name] == []
        if 2 < t <= 6:
            _drive(subject, t, fleet=fleet)
    assert subject.obs[10] == 6 and not subject.forward_bus_present
    assert subject.backward_bus_present and subject.backward_headway == 10
    assert lead.service_completion_history[a.station_name] == [11.5]
    subject._update_headways_at_station(17, fleet, subject.last_station, 17)
    assert subject.forward_bus_present and subject.forward_headway == 5.5


def test_runtime_tape_is_independent_of_unrelated_draws_and_order():
    buses = [_bus(trip=i) for i in (1, 2)]
    for bus in buses:
        bus.runtime_demand_scale = 1.25
        bus._segment_start_time = 1234
        bus.current_route.runtime_calibration = {
            "all_periods": {"samples_seconds": list(range(10, 1010))}
        }
    expected = [b._keyed_runtime_seconds(b.current_route) for b in buses]
    for _ in range(50):
        random.random()
    assert [b._keyed_runtime_seconds(b.current_route) for b in reversed(buses)] == expected[::-1]
    assert expected[0] != expected[1]


def _env(**kwargs):
    for root in (ROOT, ROOT.parents[1]):
        base = root / "bus_h2o"
        path = base / "calibrated_env"
        if (path / "observation_speed_profiles_v7_v1.npz").is_file():
            return AllLinesSimEnv(
                str(path), observation_schema="v7", observation_speed_seed=9921,
                network_xml=str(base / "network_data/a_sorted_busline_edge.xml"), **kwargs,
            )
    pytest.fail("calibrated v7 inputs missing from worktree and main checkout")


def test_no_demand_leakage_and_frozen_prior():
    for prior in (None, {("7S", "7S09", 1): 0.123}):
        env = _env(route_a_aligned=True, historical_arrival_rate_prior=prior)
        if prior:
            prior.clear()
        line = env.line_map["7S"]
        station = next(s for s in line.stations if s.station_name == "7S09")
        station.od = {"07:00:00": {"downstream": 72.0}}
        bus = _bus()
        bus.last_station = station
        line.bus_all = [bus]
        raw = [0.0] * 15
        raw[10] = 3600
        for scale in (0.75, 1.25):
            line.demand_scale = env.demand_scale = scale
            obs = env._v4_observation("7S", 0, raw)
            assert obs[RAW_EVENT_STATE_INDEX["eligible_arrival_rate_per_second"]] == (
                0.02 if prior is None else 0.123
            )


def test_canonical_ties_use_numeric_trip_before_bus_id():
    env = AllLinesSimEnv.__new__(AllLinesSimEnv)
    env.route_a_aligned = True
    env.observation_schema = "v3"
    env.line_map = {line: SimpleNamespace(bus_all=[
        SimpleNamespace(sumo_trip_index=i) for i in ("10", "2", "2")
    ]) for line in ("7S", "102S")}
    states = {"7S": {2: [1], 1: [1], 0: [1]}, "102S": {0: [1]}}
    state, _, _ = env._sync(states, {}, False)
    assert list(state) == [("102S", 0), ("7S", 1), ("7S", 2), ("7S", 0)]


def test_departed_partition_and_exact_smdp_return_through_horizon():
    random.seed(9921)
    np.random.seed(9921)
    env = _env(route_a_aligned=True, episode_seconds=1800, passenger_arrival_end_seconds=1200)
    env.reset()
    events = []
    while not env.done:
        env.step_to_event({})
        events.extend(env.passenger_time_at_event(key) for key, obs in env.state.items() if obs)
    terminal = env.passenger_time_snapshot
    assert len(events) > 1 and terminal.time_seconds == 1800
    events.append(terminal)
    summary = env.last_episode_journey_summary
    n = summary["departed_journeys"]
    assert 0 < n < summary["generated_journeys"]
    assert sum(summary["state_counts_at_horizon"].values()) == n
    assert summary["completion_rate"] == summary["completed_journeys"] / n
    pre = 2 * events[0].accrued_wait_seconds + events[0].accrued_in_vehicle_seconds
    rewards = [transition_reward_v7(a, b) for a, b in zip(events, events[1:])]
    cost = 2 * terminal.accrued_wait_seconds + terminal.accrued_in_vehicle_seconds
    assert sum(rewards) - pre == -cost
    assert sum(rewards) - pre == pytest.approx(-n * (cost / n), abs=1e-9, rel=0)


def test_transfer_in_flight_counts_once_and_duplicate_state_fails():
    env = MultiLineEnv.__new__(MultiLineEnv)
    env.route_a_aligned = env.align_shared_stop_boarding = True
    a, b, c = _bus().effective_station
    leg = {"candidates": [dict(line_id="7S", origin_stop=b.station_name,
                               destination_stop=c.station_name)]}

    def rider(name, remaining=()):
        return JourneyPassenger(0, a, b, journey_id=name, leg_index=0,
                                remaining_legs=remaining, source_departure_time=0)

    walking, waiting, onboard, finished = (
        rider("walking", (leg,)), rider("waiting"), rider("onboard"), rider("done")
    )
    for person in (walking, onboard, finished):
        person.boarding_time = 1
    walking.arrive_time = finished.arrive_time = 10
    line = SimpleNamespace(
        last_episode_passengers=(walking, waiting, onboard, finished),
        completed_passengers=[walking, finished], time_step=1, passenger_arrival_end_time=9,
    )
    env.line_map = {"7S": line}
    env._stations_by_line = {"7S": {s.station_name: s for s in (a, b, c)}}
    env._departed_journey_ids = {p.journey_id for p in line.last_episode_passengers}
    env._generated_journey_ids = env._departed_journey_ids | {"not_started"}
    env._completed_journey_ids = set()
    env._completed_ride_legs = env._transfer_ride_legs = env._pending_initial_index = 0
    env._created_ride_legs = 4
    env._pending_transfers = []
    env._pending_initial_journeys = []
    env.journey_demand = {}
    env.passenger_time_snapshot = SimpleNamespace(waiting_passengers=1, in_vehicle_passengers=1)
    env._consume_completed_passengers()
    env._inject_due_journeys(10)
    summary = env._journey_summary()
    assert summary["completion_rate"] == 0.25
    assert summary["state_counts_at_horizon"] == dict(
        completed=1, waiting=1, onboard=1, transfer_walking=1
    )
    assert b.waiting_passengers == []
    env._inject_due_journeys(11)
    transfer, = b.waiting_passengers
    assert (transfer.journey_id, transfer.leg_index, transfer.appear_time) == ("walking", 1, 11)
    line.last_episode_passengers += (transfer,)
    env.passenger_time_snapshot.waiting_passengers = 2
    assert env._journey_summary()["departed_journeys"] == 4
    env._completed_journey_ids.add("walking")
    with pytest.raises(RuntimeError, match="partition"):
        env._journey_summary()


def test_legacy_default_and_explicit_opt_out_are_identical():
    def replay(**options):
        random.seed(9921)
        np.random.seed(9921)
        env = _env(episode_seconds=650, demand_scale=1.25, **options)
        env.reset()
        visits = []
        while not env.done:
            env.step_to_event({})
            visits.extend((k, v) for k, v in env.state.items() if v)
        assert visits
        return visits, env.last_episode_journey_summary, env.passenger_time_snapshot

    assert replay() == replay(route_a_aligned=False)
    # Pin the historical action/departure tick collapse as well.
    assert _visit(_bus(aligned=False), 0) == _visit(_bus(aligned=False), 1) == 6


@pytest.fixture
def start_sumo(tmp_path):
    sumo = pytest.importorskip("libsumo")
    base = next((p / "SUMO_ruiguang" for p in ROOT.parents
                 if (p / "SUMO_ruiguang/b_network").is_dir()), None)
    if base is None:
        pytest.skip("Changsha SUMO inputs unavailable")

    def start(xml, begin=0):
        riders = tmp_path / "riders.rou.xml"
        riders.write_text(xml)
        sumo.start([
            "sumo", "-n", str(base / "b_network/5g_changsha_bus_network_with_signal_d.net.xml"),
            "-a", str(base / "b_network/3_bus_station.add.xml"),
            "-r", f"{base / 'd_bus_rou/2_bus_timetable.rou.xml'},{riders}",
            "--no-step-log", "--no-warnings", "--seed", "1101", "--begin", str(begin),
        ])
        sumo.vehicletype.setBoardingDuration("Bus", 2.5)
        return sumo

    yield start
    if sumo.isLoaded():
        sumo.close()


@pytest.mark.parametrize("hold, release, left_aboard", [(0, 14, 2), (5, 20, 0)])
def test_libsumo_serial_exchange_reference(start_sumo, hold, release, left_aboard):
    """Reproduce the 4+4 trace directly, independent of the fast simulator.

    Use the original Changsha bus timetable and no social vehicles. Synthetic
    riders live in pytest's temporary directory. Nothing in SUMO is rewritten.
    """
    stops = ["7X01_7S26", "7X02", "7X03"]
    edges = ["E_J393_J395.150", "E_J323_J298.150", "E_J298_J297.270"]
    sumo = start_sumo("<routes>" + "".join(
        f'<person id="{group}-{i}" depart="0" departPos="0">'
        f'<walk edges="{edges[group]}" busStop="{stops[group]}"/>'
        f'<ride from="{edges[group]}" to="{edges[group+1]}" '
        f'busStop="{stops[group+1]}" lines="7X"/></person>'
        for group in (0, 1) for i in range(4)
    ) + "</routes>")
    vehicle, bus_id = sumo.vehicle, "7X_1"
    for group in (0, 1):
        for _ in range(400):
            sumo.simulationStep()
            if vehicle.isStopped(bus_id):
                break
        else:
            pytest.fail("reference bus did not reach stop")
        assert vehicle.getPersonCapacity(bus_id) == 50
        assert sumo.busstop.getPersonCount(stops[group]) == 3
        vehicle.setStopParameter(bus_id, 0, "duration", "3600")
        loads = []
        for t in range(40):
            if not vehicle.isStopped(bus_id):
                break
            loads.append(vehicle.getPersonNumber(bus_id))
            if t == 13:  # ceil(4 + 2.5*3) and one step before applying
                vehicle.setStopParameter(bus_id, 0, "duration", str(hold if group else 0))
            sumo.simulationStep()
    assert [i for i, (a, b) in enumerate(zip(loads, loads[1:]), 1) if b > a] == [2, 4, 7]
    assert [i for i, (a, b) in enumerate(zip(loads, loads[1:]), 1) if b < a] == (
        [9, 12] if hold == 0 else [9, 12, 14, 17]
    )
    assert t == release
    assert sum(p.startswith("0-") for p in vehicle.getPersonIDList(bus_id)) == left_aboard


def test_libsumo_shared_fifo_reference(start_sumo):
    # List the second bus first in XML. Both vehicles can serve the queue
    # concurrently, with no reservation of all riders by the first bus.
    stop = "7S01_102S01"
    sumo = start_sumo("<routes>" + "".join(
        f'<person id="p{i:02}" depart="1760" departPos="0">'
        f'<walk edges="E_J434_J427.80" busStop="{stop}"/>'
        '<ride from="E_J434_J427.80" to="E_J406_J409.400" '
        'busStop="7S02_102S02" lines="102S 7S"/></person>'
        for i in range(12)
    ) + "</routes>", begin=1750)
    vehicles = ("7S_5", "102S_1")
    order = []
    for _ in range(150):
        sumo.simulationStep()
        for v in vehicles:
            if v not in order and v in sumo.vehicle.getIDList() and sumo.vehicle.isStopped(v):
                order.append(v)
                sumo.vehicle.setStopParameter(v, 0, "duration", "60")
                if len(order) == 1:
                    assert len(sumo.vehicle.getPersonIDList(v)) == 1
                    assert sumo.busstop.getPersonCount(stop) == 11
        if len(order) == 2 and not sumo.busstop.getPersonCount(stop):
            break
    assert order == list(vehicles)
    left, right = (set(sumo.vehicle.getPersonIDList(v)) for v in vehicles)
    assert left and right and left.isdisjoint(right)
    assert left | right == {f"p{i:02}" for i in range(12)}
