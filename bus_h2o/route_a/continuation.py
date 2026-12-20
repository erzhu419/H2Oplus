"""Prepare isolated Changsha inputs and account for locked passenger cohorts."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from types import MappingProxyType
import xml.etree.ElementTree as ET

from bus_h2o.passenger_time import aggregate_passenger_time_snapshots
from bus_h2o.route_a.causal_prior import PACKAGE, PRIOR_PATH, _digest
from bus_h2o.route_a.depot_shift import ShiftedScenario, shifted_scenario
from bus_h2o.route_a.fleet_blocks import fleet_metrics_from_snapshot
from bus_h2o.route_a.shocks import pulse_departure, shock_metadata

CORE_END = 18000
CORE_TRIP_COUNT = 389
TAIL_TRIP_COUNT = 144
MIN_TAIL_GAP = 120
TAIL_HOURS = 2
TAIL_END = CORE_END + TAIL_HOURS * 3600
DRAIN_END = TAIL_END + 3600
DEADLINE = 24000
ENTRY_BANDS = ((0, 3600), (3600, 10800), (10800, 14400), (14400, CORE_END))
ROUTE_NAMES = ("passengers_direct.rou.xml", "passengers_transfer.rou.xml")


@lru_cache(maxsize=1)
def published_lines():
    """Load the original published timetable pinned by the nominal prior."""
    name = "save_obj_bus.add.xml"
    path = PACKAGE.parent / "sumo_env" / "initialize_obj" / name
    if not path.exists():
        # Nested fast-only worktrees may have the calibrated Excel inputs
        # but no SUMO installation. Pin the entire ID -> time mapping, using
        # the s_0 digest from the original XML. Never accept a partial fleet.
        import pandas as pd
        for root in PACKAGE.parents:
            files = sorted((root / "bus_h2o/calibrated_env/data").glob("*/time_table_sumo.xlsx"))
            if files:
                lines = {p.parent.name: tuple((float(t), f"{p.parent.name}_{i + 1}")
                                              for i, t in enumerate(pd.read_excel(p).launch_time))
                         for p in files}
                digest = _digest({k: t for trips in lines.values() for t, k in trips})
                if digest != "51a5b6ecead197aa9d98c30041ff57c6d68577b017ed6ac914d606bd0faef255":
                    raise ValueError("published calibration timetable has changed")
                return MappingProxyType(lines)
    data = path.read_bytes()
    expected = json.loads(PRIOR_PATH.read_bytes())["provenance"]["source_sha256"][name]
    if sha256(data).hexdigest() != expected:
        raise ValueError("published training timetable has changed")
    lines = defaultdict(list)
    for bus in ET.fromstring(data).iter("bus_obj"):
        lines[bus.get("belong_line_id_s")].append(
            (float(bus.get("start_time_n")), bus.get("bus_id_s")))
    return MappingProxyType({line: tuple(sorted(rows)) for line, rows in sorted(lines.items())})


@lru_cache(maxsize=1)
def frozen_tail_launches():
    """Freeze one immutable tail manifest from the original published headways.

    The next 705S grid point is 17880. Skip points inside the locked core
    instead of introducing an extra core trip or shifting the tail grid.
    """
    tail = {}
    for line, trips in published_lines().items():
        last = trips[-1][0]
        gap = last - trips[-2][0]
        index = len(trips)
        for i in range(1, math.floor((TAIL_END - last) / gap) + 1):
            launch = last + i * gap
            if launch >= CORE_END:
                index += 1
                tail[f"{line}_{index}"] = launch
    if len(tail) != TAIL_TRIP_COUNT:
        raise ValueError("unexpected number of published tail trips")
    return MappingProxyType(tail)


def extend_launches(times, *, line_id=None) -> list[float]:
    """Attach the fixed slots for a line, preserving every core trip identity."""
    launches = list(map(float, times))
    if line_id is None:
        # A bare original schedule identifies the line. Retiming requires its ID.
        line_id = next((line for line, trips in published_lines().items()
                        if launches == [t for t, _ in trips]), None)
    if (line_id not in published_lines() or len(launches) != len(published_lines()[line_id])
            or any(not math.isfinite(t) or t < 0 for t in launches)
            or any(a >= b for a, b in zip(launches, launches[1:]))):
        raise ValueError(f"invalid core timetable for {line_id}")
    tail = [t for key, t in frozen_tail_launches().items() if key.startswith(line_id + "_")]
    if tail[0] - launches[-1] < MIN_TAIL_GAP:
        raise ValueError(f"core trip violates the minimum gap before the first tail slot on {line_id}")
    return launches + tail


def _background(departures, demand_seed, background_seed=None):
    """Bootstrap each hour from already scaled, unperturbed final-hour journeys."""
    rng = random.Random(int(demand_seed) + 100000 if background_seed is None else int(background_seed))
    pool = sorted(pid for pid, t in departures.items() if CORE_END - 3600 <= t < CORE_END)
    for hour in range(1, TAIL_HOURS + 1):
        for i in range(len(pool)):
            source = rng.choice(pool)
            yield f"bg_{hour}_{i}_{source}", source, departures[source] + hour * 3600


def _validate_core(departures, count):
    if (len(departures) != count or any(pid.startswith("bg_") or not 0 <= t < CORE_END
                                        for pid, t in departures.items())):
        raise ValueError("core IDs must be unique, disjoint from bg_ and depart before 18000")


def extend_journeys(rows: list[dict], demand_seed: int, *, background_seed=None) -> list[dict]:
    """Return a private sorted fast episode with a deterministic background."""
    by_id = {r["journey_id"]: r for r in rows}
    departures = {pid: r["source_departure_time"] for pid, r in by_id.items()}
    _validate_core(departures, len(rows))
    extended = list(rows)
    for pid, source, t in _background(departures, demand_seed, background_seed):
        extended.append(dict(by_id[source], journey_id=pid, appearance_time=t,
                             source_departure_time=t))
    return sorted(extended, key=lambda r: (r["appearance_time"], r["journey_id"]))


def scenario_journeys(scenario_dir, templates) -> list[dict]:
    """Use the SUMO scenario's exact IDs, times and eligible ride legs in fast runs."""
    legs = {row["template_id"]: tuple(row["legs"]) for row in templates}
    journeys = []
    for name in ROUTE_NAMES:
        for person in ET.parse(Path(scenario_dir) / name).iter("person"):
            pid = person.attrib["id"]
            t = float(person.attrib["depart"])
            route = legs[pid.split("__demand_", 1)[0]]
            origin = person.find("walk").attrib["busStop"]
            rides = person.findall("ride")
            if len(route) != len(rides):
                raise ValueError(f"ride count mismatch for {pid}")
            for leg, ride in zip(route, rides):
                destination = ride.attrib["busStop"]
                if (origin != leg["physical_origin_stop"]
                        or destination != leg["physical_destination_stop"]
                        or set(ride.attrib["lines"].split())
                        != {c["line_id"] for c in leg["candidates"]}):
                    raise ValueError(f"SUMO and simulator ride legs disagree for {pid}")
                origin = destination
            journeys.append(dict(appearance_time=t, journey_id=pid, leg_index=0,
                                 legs=route, source_departure_time=t))
    _validate_core({r["journey_id"]: r["appearance_time"] for r in journeys}, len(journeys))
    return sorted(journeys, key=lambda r: (r["appearance_time"], r["journey_id"]))


@dataclass(frozen=True)
class PreparedScenario(ShiftedScenario):
    passenger_obj_xml: Path
    departures: dict[str, float]


def _write_xml(tree, path):
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _write_people(private, continuation, shock_type, seed, metadata):
    root = private.root_dir
    config = ET.parse(private.config_path)
    option = config.find("input/route-files")
    paths = [Path(p) for p in option.attrib["value"].split(",")]
    routes = {p.name: ET.parse(p) for p in paths if p.name in ROUTE_NAMES}
    if len(routes) != len(ROUTE_NAMES):
        raise ValueError("expected direct and transfer passenger routes")
    target = root / "initialize_obj/save_obj_passenger.add.xml"
    objects = ET.parse(target)
    obj = {p.attrib["passenger_id_s"]: p for p in objects.iter("passenger_obj")}
    people = {}
    for name, route in routes.items():
        for person in route.iter("person"):
            pid = person.attrib["id"]
            if (pid in people
                    or float(obj[pid].attrib["start_time_n"]) != float(person.attrib["depart"])):
                raise ValueError(f"inconsistent passenger ID or departure for {pid}")
            people[pid] = (name, person)
    departures = {pid: float(p.attrib["depart"]) for pid, (_, p) in people.items()}
    _validate_core(departures, len(objects.getroot()))
    core_count = len(departures)
    if continuation:
        for pid, ref, t in _background(departures, seed):
            name, original = people[ref]
            person = deepcopy(original)
            person.set("id", pid)
            person.set("depart", str(t))
            routes[name].getroot().append(person)
            obj[pid] = deepcopy(obj[ref])
            obj[pid].set("passenger_id_s", pid)
            obj[pid].set("start_time_n", str(t))
            departures[pid] = t

    shifted = 0
    for pid, (_, person) in people.items():
        t = pulse_departure(departures[pid], shock_type)
        if t != departures[pid]:
            shifted += 1
            departures[pid] = t
            person.set("depart", str(t))
            obj[pid].set("start_time_n", str(t))
    for name, tree in routes.items():
        definitions = [e for e in tree.getroot() if e.tag != "person"]
        tree.getroot()[:] = definitions + sorted(
            tree.findall("person"), key=lambda p: (float(p.attrib["depart"]), p.attrib["id"])
        )
        _write_xml(tree, root / name)
    objects.getroot()[:] = sorted(obj.values(), key=lambda p: (
        float(p.attrib["start_time_n"]), p.attrib["passenger_id_s"]
    ))
    _write_xml(objects, target)
    option.set("value", ",".join(str(root / p.name if p.name in routes else p) for p in paths))
    _write_xml(config, private.config_path)
    metadata.update(core_count=core_count, background_count=len(departures) - core_count,
                    registered_count=len(departures), shifted_passengers=shifted,
                    background_seed=seed + 100000 if continuation else None,
                    passenger_objects_sha256=sha256(target.read_bytes()).hexdigest())
    return target, departures


def _write_trips(private, continuation, timetable_launches, metadata):
    published = dict(private.published_launches)
    if continuation:
        original = {key: t for trips in published_lines().values() for t, key in trips}
        if published != original:
            raise ValueError("continuation requires the original published schedule")
        metadata["tail_launches_sha256"] = _digest(dict(frozen_tail_launches()))
    if timetable_launches is not None:
        if timetable_launches.keys() != published.keys():
            raise ValueError("redesigned timetable must cover exactly the core trip IDs")
        published = {key: float(timetable_launches[key]) for key in published}
    timetable = ET.parse(private.timetable_xml)
    objects = ET.parse(private.bus_xml)
    vehicles = {v.attrib["id"]: v for v in timetable.iter("vehicle")}
    lines = defaultdict(list)
    for bus in objects.iter("bus_obj"):
        line = bus.attrib["belong_line_id_s"]
        key = bus.attrib["bus_id_s"]
        if key != f"{line}_{len(lines[line]) + 1}":
            raise ValueError(f"inconsistent published trip {key}")
        lines[line].append(bus)
        if timetable_launches is not None:
            bus.set("start_time_n", str(published[key]))
            vehicles[key].set("depart", str(published[key]))
    if len(lines) != 12:
        raise ValueError("Changsha requires 12 directional lines")

    metadata["published_core_launches_sha256"] = _digest(published)
    skipped, tail_service = {}, {}
    for line, buses in lines.items():
        last = buses[-1]
        times = [published[b.attrib["bus_id_s"]] for b in buses]
        if (any(not math.isfinite(t) or t < 0 for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError(f"invalid published schedule on {line}")
        if not continuation:
            continue
        tail = extend_launches(times, line_id=line)[len(times):]
        if tail[0] - float(last.attrib["start_time_n"]) < MIN_TAIL_GAP:
            raise ValueError(f"operating delay violates the first tail gap on {line}")
        original_last = private.published_launches[last.attrib["bus_id_s"]]
        gap = original_last - private.published_launches[buses[-2].attrib["bus_id_s"]]
        tail_service[line] = dict(headway=gap, first_launch=tail[0], last_launch=tail[-1],
                                  trip_count=len(tail))
        if original_last + gap < CORE_END:
            skipped[line] = dict(last_core=original_last, headway=gap, first_tail=tail[0])
        for index, launch in enumerate(tail, len(times) + 1):
            key = f"{line}_{index}"
            bus = deepcopy(last)
            bus.set("bus_id_s", key)
            bus.set("start_time_n", str(launch))
            objects.getroot().append(bus)
            vehicles[key] = deepcopy(vehicles[last.attrib["bus_id_s"]])
            vehicles[key].set("id", key)
            vehicles[key].set("depart", str(launch))
            published[key] = launch

    definitions = [e for e in timetable.getroot() if e.tag != "vehicle"]
    timetable.getroot()[:] = definitions + sorted(
        vehicles.values(), key=lambda v: float(v.attrib["depart"])
    )
    objects.getroot()[:] = sorted(objects.getroot(), key=lambda b: float(b.attrib["start_time_n"]))
    _write_xml(objects, private.bus_xml)
    _write_xml(timetable, private.timetable_xml)
    # The inherited scheduled-arrival calculation indexes by published launch hour.
    path = private.root_dir / "initialize_obj/save_obj_line.add.xml"
    lines_xml = ET.parse(path)
    for speeds in lines_xml.iter("edge_average_speed"):
        for key, values in speeds.attrib.items():
            bins = values.split()
            speeds.set(key, " ".join(bins + [bins[-1]] * (8 - len(bins))))
    _write_xml(lines_xml, path)
    metadata.update(core_trip_count=CORE_TRIP_COUNT, tail_trip_count=len(published) - CORE_TRIP_COUNT,
                    tail_service_by_line=tail_service, published_launches_sha256=_digest(published),
                    trip_count=len(published), skipped_pre_core_end_launches=skipped,
                    redesigned_timetable=timetable_launches is not None,
                    operating_bus_objects_sha256=sha256(private.bus_xml.read_bytes()).hexdigest(),
                    operating_timetable_sha256=sha256(private.timetable_xml.read_bytes()).hexdigest())
    return published


@contextmanager
def prepared_scenario(scenario_dir, *, online_control=None, continuation=False,
                      shock_type="none", shift_seconds=0.0, timetable_launches=None):
    """Build one private SUMO root before reset. Source files remain untouched."""
    if shift_seconds and timetable_launches is not None:
        raise ValueError("choose delayed operation or a redesigned published timetable")
    manifest = json.loads((Path(scenario_dir) / "manifest.json").read_bytes())
    seed = manifest["selection_seed"]
    with shifted_scenario(scenario_dir, shift_seconds, online_control=online_control) as private:
        metadata = dict(private.metadata, continuation=continuation, shock=shock_metadata(shock_type),
                        demand_seed=seed, demand_scale=manifest["demand_scale"], core_end=CORE_END)
        if not shift_seconds:
            metadata.update(mode="published", shifted_trips=0, shifted_to_or_past_18000=0)
        if timetable_launches is not None:
            metadata.update(mode="redesigned", target_headways="redesigned_published_timetable")
        if continuation:
            metadata.update(tail_end=TAIL_END, drain_end=DRAIN_END)
        passengers, departures = _write_people(private, continuation, shock_type, seed, metadata)
        if metadata["core_count"] != manifest["scaled_total_persons"]:
            raise ValueError("core passenger count differs from scenario manifest")
        published = _write_trips(private, continuation, timetable_launches, metadata)
        yield PreparedScenario(private.root_dir, private.config_path, private.timetable_xml,
                               private.bus_xml, published, metadata, passengers, departures)


def fast_snapshot(env) -> dict:
    """Recover per-person wait and ride intervals from all legs, including transfers."""
    ledger = aggregate_passenger_time_snapshots(
        line.passenger_time_ledger.snapshot() for line in env.line_map.values()
    )
    now = ledger.time_seconds
    wait, ride = defaultdict(float), defaultdict(float)
    completed = {}
    for line in env.line_map.values():
        for station in line.stations:
            for passenger in station.total_passenger:
                pid = passenger.journey_id
                start = math.ceil(passenger.appear_time - 1e-9)
                board = passenger.boarding_time
                end = passenger.arrive_time
                wait[pid] += (board if board is not None else now) - start
                ride[pid] += (end if end is not None else now) - (board if board is not None else now)
                if end is not None and not passenger.remaining_legs:
                    completed[pid] = end
    if (wait.keys() != env._departed_journey_ids or completed.keys() != env._completed_journey_ids
            or sum(wait.values()) != ledger.accrued_wait_seconds
            or sum(ride.values()) != ledger.accrued_in_vehicle_seconds):
        raise RuntimeError("per-passenger timestamps do not reconcile with fast episode ledger")
    return {
        **ledger.to_dict(),
        "completion_clock": "tick_start",
        "registered_count": len(env._generated_journey_ids),
        "departed_count": len(wait), "completed_count": len(completed),
        "unfinished_count": len(wait) - len(completed),
        "missed_alighting_events": sum(bus.missed_alightings
                                        for line in env.line_map.values() for bus in line.bus_all),
        "registered_ids": sorted(env._generated_journey_ids),
        "departed_ids": sorted(wait), "completed_ids": sorted(completed),
        "unfinished_ids": sorted(wait.keys() - completed.keys()),
        "completed_passenger_times": completed, "wait_seconds_by_id": dict(wait),
        "in_vehicle_seconds_by_id": dict(ride),
        "passenger_seconds_by_id": {pid: 2 * w + ride[pid] for pid, w in wait.items()},
    }


def continuation_fleet(snapshot, expected_trip_ids) -> dict:
    """Require an actual launch and retirement for each scheduled trip by drain."""
    expected = set(expected_trip_ids)
    published = {key for trips in published_lines().values() for _, key in trips}
    if (snapshot["time_seconds"] != DRAIN_END or len(published) != CORE_TRIP_COUNT
            or expected != published.union(frozen_tail_launches())):
        raise RuntimeError("expected the 533 published core and tail trips at drain")
    for field in ("departed_trip_ids", "completed_trip_ids"):
        ids = snapshot[field]
        if len(ids) != len(expected) or set(ids) != expected:
            raise RuntimeError(f"incomplete {field} at drain, missing={sorted(expected - set(ids))}")
    if any(t > DRAIN_END for t in snapshot["completed_trip_times"].values()):
        raise RuntimeError("trip completed after drain")
    try:
        metrics = fleet_metrics_from_snapshot(snapshot, {k: k.rsplit("_", 1)[0] for k in expected})
    except (KeyError, ValueError) as exc:
        raise RuntimeError("fleet matching requires complete trip times at drain") from exc
    if not metrics or metrics.get("n_trips") != len(expected) or "matching_size" not in metrics:
        raise RuntimeError("missing fleet matching at drain")
    return metrics


def cohort_accounting(departures, final_snapshot, deadline_snapshot) -> dict:
    """Score each cohort on the actual departed set at each accounting boundary."""
    wait = final_snapshot["wait_seconds_by_id"]
    ride = final_snapshot["in_vehicle_seconds_by_id"]
    completed = set(final_snapshot["completed_ids"])
    if deadline_snapshot is None or deadline_snapshot["time_seconds"] != DEADLINE:
        raise ValueError("expected 24000 s accounting snapshot")
    departed = set(deadline_snapshot["departed_ids"])
    deadline = set(deadline_snapshot["completed_ids"])
    wait_at_deadline = deadline_snapshot["wait_seconds_by_id"]
    ride_at_deadline = deadline_snapshot["in_vehicle_seconds_by_id"]
    ids = set(departures)
    if (wait_at_deadline.keys() != departed or ride_at_deadline.keys() != departed
            or not deadline <= departed <= ids or not deadline <= completed <= ids
            or wait.keys() != ids or ride.keys() != ids
            or final_snapshot["time_seconds"] < DEADLINE
            or final_snapshot.get("missed_alighting_events", 0)):
        raise ValueError("expected all departures and physical completion records after service")
    core = {pid for pid in ids if not pid.startswith("bg_")}
    background = ids - core
    if (any(not 0 <= departures[i] < CORE_END for i in core)
            or any(not CORE_END <= departures[i] < TAIL_END for i in background)):
        raise ValueError("invalid exogenous cohort windows")

    def score(group):
        entered = group & departed
        m = len(entered)
        wd = sum(wait_at_deadline[i] for i in entered)
        vd = sum(ride_at_deadline[i] for i in entered)
        n = len(group)
        w = sum(wait[i] for i in group)
        v = sum(ride[i] for i in group)
        d = len(group & deadline)
        c = len(group & completed)
        return dict(N=n, registered_count=n, departed_count_24000=m,
                    W=w / n if n else None, V=v / n if n else None,
                    Y=(2 * w + v) / n if n else None,
                    W_24000=wd / m if m else None, V_24000=vd / m if m else None,
                    Y_24000=(2 * wd + vd) / m if m else None,
                    R_phys_24000=d / m if m else None, R_phys_final=c / n if n else None,
                    deadline_completed_count=d, completed_count=c,
                    accrued_wait_seconds=w, accrued_in_vehicle_seconds=v)

    return dict(core=score(core), background=score(background), combined=score(ids),
                entry_bands={f"{lo}-{hi}": score({i for i in core if lo <= departures[i] < hi})
                             for lo, hi in ENTRY_BANDS})


def fast_accounting(env) -> dict:
    """Score a finished fast run on the same basis as the SUMO audit."""
    departures = {row["journey_id"]: row["source_departure_time"]
                  for row in env._pending_initial_journeys}
    final = env.capture_full_system_snapshot()
    fleet = continuation_fleet(final, env.expected_trip_ids)
    scores = cohort_accounting(departures, final, env.deadline_snapshot)
    return dict(scores, fleet_blocks=fleet)
