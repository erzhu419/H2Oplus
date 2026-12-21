"""Read-only traces of the Batch 002 nominal Changsha sentinel episodes.

Run with LIBSUMO_AS_TRACI=1 python -B -m bus_h2o.phase3_changsha_bridge.j385_forensics
from the worktree root. One libsumo backend per worker. Inputs and runtime
output are isolated in temporary directories. The strict bus guard stays on.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing
import shutil
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a.continuation import ROUTE_NAMES, _background
from bus_h2o.sumo_provenance import sha256


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics"
BATCH = ROOT.parents[1] / "workflow/03_diagnosis/batch_002_service-v2-continuation-netb"
TABLE = BATCH / "F_closed_v2_s0.json"
TARGETS = {9101: ("705X_9", 11023), 9102: ("406X_14", 12509)}
ARMS = (*pilot.CORE_ARMS[:3], "F_closed_v2")


def network_path():
    return pilot.resolve_sumo_root() / "b_network/5g_changsha_bus_network_with_signal_d.net.xml"


def geometry():
    """Keep literal tags, including attribute order, line endings and whitespace."""
    raw = network_path().read_bytes().decode()
    junction = re.search(r'<junction id="J385" .*?</junction>', raw, re.S).group()
    logic = re.search(r'<tlLogic id="J385" .*?</tlLogic>', raw, re.S).group()
    links = re.findall(r'<connection [^>]*":J385_[^>]+/>', raw)
    edges = re.findall(r'<edge id=":J385_[^>]*>.*?</edge>', raw, re.S)
    approaches = ET.fromstring(junction).get("incLanes").split()
    internal = [l.get("id") for e in edges for l in ET.fromstring(e)]
    merge = "cluster_E_J389_J385.180_E_J389_J385.210"
    prefix = re.escape(merge)
    entry = re.search(r'<junction id="' + prefix + r'" .*?</junction>', raw, re.S).group()
    upstream = dict(junction=entry,
                    connections=re.findall(r'<connection [^>]*":' + prefix + r'_[^>]+/>', raw),
                    lanes=(ET.fromstring(entry).get("incLanes").split() +
                           ET.fromstring(entry).get("intLanes").split()))
    external = re.findall(r'<edge [^>]*(?:to|from)="J385"[^>]*>.*?</edge>', raw, re.S)
    upstream["edges"] = re.findall(r'<edge id="(?:E_J389_J385\.150|:' + prefix
                                   + r'_[^"]*)"[^>]*>.*?</edge>', raw, re.S)
    stops = (network_path().parent / "3_bus_station.add.xml").read_bytes().decode()
    calls = re.findall(r'<busStop id="(?:406X2[34]|705X1[67])"[^>]+/>', stops)
    return dict(merge=upstream, approach_exit_edges=external, bus_stops=calls,
                net_sha256=sha256(network_path()), junction=junction, tls=logic,
                connections=links, internal_edges=edges, lanes=approaches + internal)


def failure_envelope(registered, completed, accrued, remaining):
    """Bound final Y and completion using only the valid pre-failure ledger.

    remaining is an upper bound in unweighted person-seconds. A passenger can
    accrue at most two welfare seconds per tick, and costs never decrease.
    """
    if (not 0 <= completed <= registered or registered <= 0 or min(accrued, remaining) < 0
            or not all(map(math.isfinite, (accrued, remaining)))):
        raise ValueError("inconsistent cohort or passenger times")
    return dict(N=registered, completed=completed, accrued_2W_V=accrued,
                remaining_person_s=remaining, Y=[accrued / registered,
                (accrued + 2 * remaining) / registered], R=[completed / registered, 1.0])


def parse_trace(path):
    """Stream recorded frames. Reject clock reversals or missing focal vehicles."""
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as source:
        last = -1
        for raw in source:
            frame = json.loads(raw)
            if frame["t"] <= last or set(frame["focus"]) - frame["vehicles"].keys():
                raise ValueError("invalid J385 frame")
            last = frame["t"]
            yield frame


def _save_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n")


class Recorder:
    """Passive per-tick observations, with no state-changing TraCI calls."""

    def __init__(self, api, dst, block):
        self.api, self.dst = api, dst
        network = geometry()
        self.lanes = network["lanes"]
        self.extended = block == 9102
        if self.extended:
            self.lanes += network["merge"]["lanes"]
        self.previous = {}
        self.vehicles = {}
        self.teleports = []
        self.targets = set(t for t, _ in TARGETS.values())
        self.last = None
        self.rows = 0

    def _state(self, v):
        veh = self.api.vehicle
        if v not in self.vehicles:
            self.vehicles[v] = dict(insert=veh.getDeparture(v), route_id=veh.getRouteID(v),
                                    route=veh.getRoute(v), type=veh.getTypeID(v),
                                    length=veh.getLength(v), arrival=None)
        lane = veh.getLaneID(v)
        state = dict(lane=lane, pos=veh.getLanePosition(v), speed=veh.getSpeed(v),
                     wait=veh.getWaitingTime(v), stop=veh.getStopState(v),
                     xy=veh.getPosition(v), index=veh.getRouteIndex(v))
        if lane:
            state.update(leader=veh.getLeader(v, 100), links=veh.getNextLinks(v)[:3],
                         turns=self.api.lane.getLinks(lane), tls=veh.getNextTLS(v)[:1],
                         foes=veh.getJunctionFoes(v, 80), signals=veh.getSignals(v))
            if v in self.last.bus_obj_dic:
                stops = veh.getStops(v, 1)
                state.update(onboard=veh.getPersonNumber(v), in_service=v in self.last.service.active,
                             at_bus_stop=veh.isAtBusStop(v),
                             next_stop=stops[0].stoppingPlaceID if stops else None)
        return state

    def observe(self, bridge):
        self.last = bridge
        api = self.api
        sim = api.simulation
        t = int(sim.getTime())
        if t % 2000 == 0:
            print(self.dst.name, t, self.rows, flush=True)
        for v in sim.getArrivedIDList():
            if v in self.vehicles:
                self.vehicles[v]["arrival"] = t - 1
        starts = sim.getStartingTeleportIDList()
        ends = sim.getEndingTeleportIDList()
        here = {v: l for l in self.lanes for v in api.lane.getLastStepVehicleIDs(l)}
        focus, triggers = set(), []
        for v in starts:
            if v in self.previous or v in bridge.bus_obj_dic:
                self.teleports.append(dict(t=t-1, id=v, before=self.previous.get(v),
                                           bus=v in bridge.bus_obj_dic, end=None))
                triggers.append(v)
        for v in ends:
            for event in reversed(self.teleports):
                if event["id"] == v and event["end"] is None:
                    event["end"] = t-1
                    event["after"] = api.vehicle.getLaneID(v)
                    break
        for v in here:
            w = api.vehicle.getWaitingTime(v)
            if v in self.targets or w >= 59:
                focus.add(v)
        if self.extended and t >= 11950 and "406X_14" in bridge.active_bus_ids:
            focus.add("406X_14")
            here["406X_14"] = api.vehicle.getLaneID("406X_14")
        self.previous = here
        if not (triggers or focus):
            return
        focus.update(set(triggers) & set(api.vehicle.getIDList()))
        states = {v: self._state(v) for v in sorted(focus)}
        nearby = {f[0] for s in states.values() for f in s.get("foes", ())}
        nearby.update(s["leader"][0] for s in states.values() if s.get("leader"))
        nearby.update(v for v, lane in here.items() if lane.startswith(":"))
        if self.extended and t >= 11950:
            nearby.update(here)
        for v in sorted(nearby - states.keys()):
            if v:
                states[v] = self._state(v)
        tls = api.trafficlight
        frame = dict(t=t, focus=sorted(focus), teleports=triggers, vehicles=states,
                     signal=tls.getRedYellowGreenState("J385"), phase=tls.getPhase("J385"),
                     program=tls.getProgram("J385"), next_switch=tls.getNextSwitch("J385"))
        self.dst.write(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n")
        self.rows += 1


def _job(job):
    sys.dont_write_bytecode = True
    block, arm, horizon, scenario, output = job
    pilot.configure_runtime()
    import libsumo as api
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge

    stem = f"j385_b{block}_{arm}_{horizon}"
    state = output / (stem + ".json")
    trace = output / (stem + ".jsonl")
    provenance = dict(code=sha256(Path(__file__)), net=sha256(network_path()),
                      policy=sha256(TABLE), pilot=sha256(Path(pilot.__file__)),
                      backend=list(api.getVersion()), seed=pilot.BLOCKS[block])
    if state.exists() and trace.exists():
        try:
            prior = json.loads(state.read_bytes())
            if (prior.get("provenance") == provenance and prior.get("trace_sha256") == sha256(trace)
                    and (prior["block"], prior["arm"], prior["horizon"]) == (block, arm, horizon)):
                print("reused", stem, flush=True)
                return stem
        except (KeyError, ValueError):
            pass
    prefix = TARGETS[block][1]
    episode = dict(block=block, arm=arm, horizon=horizon, d=1., seed=pilot.BLOCKS[block],
                   backend=api.getVersion(), table_sha256=sha256(TABLE) if arm == ARMS[3] else None)
    original = SumoRLBridge._advance_one_step

    def traced(bridge):
        try:
            original(bridge)
        finally:
            tracer.observe(bridge)

    with (output / (stem + ".jsonl")).open("w") as dst, patch.object(
            SumoRLBridge, "_advance_one_step", traced):
        tracer = Recorder(api, dst, block)
        logs = output / stem
        try:
            result = pilot.run_episode(
                scenario, pilot.CORE_ARMS[3] if arm == ARMS[3] else arm,
                block=block, horizon=horizon, service_v2=True, continuation=horizon == 28800,
                snapshots=[prefix, 24000] if arm == ARMS[1] else [24000],
                custom_table_json=TABLE if arm == ARMS[3] else None, sumo_diagnostics_dir=logs,
            )
        except RuntimeError as exc:
            if not str(exc).startswith("SUMO bus teleport"):
                raise
            snap = tracer.last.snapshots[prefix]
            episode.update(failure=str(exc), valid_until=prefix,
                           prefix=dict(N=snap["registered_count"], entered=snap["departed_count"],
                                       completed=snap["completed_count"],
                                       accrued=2*snap["accrued_wait_seconds"]+snap["accrued_in_vehicle_seconds"]))
        else:
            snap = result["snapshots"][horizon]
            episode.update(failure=None, Y=snap["welfare_seconds_per_passenger"],
                           R=snap["completion_rate"], completed_trips=len(snap["completed_trip_ids"]),
                           missed=snap["missed_alighting_events"], cohorts=result.get("cohorts"))
    warnings = (logs / "errors.log").read_text().splitlines()
    lines = [line for line in warnings if "eleport" in line and ("J385" in line or
             any("'" + name + "'" in line for name in tracer.targets))]
    episode.update(teleports=tracer.teleports, warnings=lines, vehicles=tracer.vehicles,
                   rows=tracer.rows, end_tick=tracer.last.current_time,
                   visits=[r for r in tracer.last.service.log if r["bus_id"] in tracer.targets])
    episode.update(trace_sha256=sha256(trace), provenance=provenance)
    partial = state.with_suffix(".partial")
    _save_json(partial, episode)
    partial.replace(state)
    print("finished", stem, episode["failure"], flush=True)
    return stem


def run(output, workers):
    sys.dont_write_bytecode = True
    if not 1 <= workers <= 6:
        raise ValueError("require 1 to 6 workers")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="j385_") as tmp:
        scenarios = {b: pilot.generate_scenario(b, 1.0, scenario_root=tmp) for b in TARGETS}
        jobs = [(b, a, h, scenarios[b], output) for b in TARGETS
                for a in (ARMS if b == 9101 else (ARMS[1],)) for h in (24000, 28800)]
        jobs.sort(key=lambda job: job[1] != ARMS[1])
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            return list(pool.map(_job, jobs))


def _departures(block, folder):
    """Read the complete exogenous passenger tape, including never observed future entrants."""
    scenario = pilot.generate_scenario(block, 1., scenario_root=folder)
    manifest = json.loads((scenario / "manifest.json").read_bytes())
    initial = {p.get("id"): float(p.get("depart")) for name in ROUTE_NAMES
               for p in ET.parse(scenario / name).iter("person")}
    if len(initial) != manifest["scaled_total_persons"]:
        raise RuntimeError("incomplete core departure tape")
    bg = [t for _, _, t in _background(initial, pilot.BLOCKS[block])]
    hashes = {Path(k).name: v for k, v in manifest["scenario_sha256"].items()
              if not k.endswith("scenario.sumocfg")}
    return list(initial.values()), bg, hashes


def _bounds(row, core, background):
    prefix = row["prefix"]
    horizon, t = row["horizon"], row["valid_until"]
    n = len(core)
    if horizon == 24000:
        background = []
    if prefix["N"] != n + len(background) or t >= 18000:
        raise RuntimeError("failed-run envelope assumes a pre-background cutoff")

    def remaining(times, completed):
        # Floor the request time to avoid understating a rider's exposure.
        return (sum(horizon - max(t, math.floor(d)) for d in times)
                - completed * (horizon - t))

    done = prefix["completed"]
    accrued = prefix["accrued"]
    output = dict(core=failure_envelope(n, done, accrued, remaining(core, done)))
    if background:
        output.update(
            background=failure_envelope(len(background), 0, 0, remaining(background, 0)),
            all=failure_envelope(prefix["N"], done, accrued, remaining(core + background, done)),
        )
    return output


def _sentinels():
    """Reconstruct the planned denominator from both wave summaries and the failure register."""
    panel = []
    for block in TARGETS:
        source = BATCH / f"b{block}_live_sumo_waves_summary.json"
        for wave, data in json.loads(source.read_bytes()).items():
            h = 28800 if "continuation" in wave else 24000
            names = pilot.CORE_ARMS[1:4] if h == 28800 else pilot.CORE_ARMS[:3]
            for arm in names:
                for demand in (1., 1.25):
                    key = f"{block}_d{demand:.2f}_{arm}"
                    snap = data["episodes"].get(key, {}).get(str(h))
                    failed = arm == ARMS[1] and demand == 1.
                    if failed != (snap is None):
                        raise RuntimeError(f"Batch 002 sentinel register mismatch at {wave} {key}")
                    panel.append(dict(block=block, arm=ARMS[pilot.CORE_ARMS.index(arm)],
                                      horizon=h, d=demand, failure=failed, wave=wave,
                                      core_Y=None if failed else snap["core_Y"],
                                      core_R=None if failed else snap["core_R"]))
    if len(panel) != 24 or sum(x["failure"] for x in panel) != 4:
        raise RuntimeError("expected all 24 inherited sentinel episodes")
    return panel


def _archive(path, target):
    with path.open("rb") as src, gzip.GzipFile(str(target), "wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    return dict(file=target.name, sha256=sha256(target))


def _target_stats(frames, target, row):
    trace = [(f["t"], f["vehicles"][target]) for f in frames if target in f["focus"]]
    if not trace:
        return None
    peak_t, peak = max(trace, key=lambda pair: pair[1]["wait"])
    waiting = [(t, s) for t, s in trace if s["wait"] >= 60]
    visits = [r for r in row["visits"] if r["bus_id"] == target and
              r["realized_departure_time"] is not None and r["realized_departure_time"] <= peak_t]
    stop_keys = ("stop_id", "realized_departure_time", "commanded_hold", "door_close_time")
    observation = dict(id=target, insertion=row["vehicles"][target]["insert"],
                       arrival=row["vehicles"][target]["arrival"],
                       first_t=trace[0][0], last_t=trace[-1][0], peak_t=peak_t,
                       peak_wait_s=peak["wait"], peak_lane=peak["lane"],
                       first_at_60=waiting[0][0] if waiting else None,
                       prior_visit={k: visits[-1].get(k) for k in stop_keys} if visits else None,
                       cumulative_hold=sum(r.get("commanded_hold", 0.) for r in visits))
    if waiting:
        observation.update(
            stopped_at_bus_stop=any(s["at_bus_stop"] for _, s in waiting),
            active_visit=any(s["in_service"] for _, s in waiting),
            leaders=sorted({s["leader"][0] for _, s in waiting if s.get("leader")}),
            junction_foes=sorted({foe[0] for _, s in waiting for foe in s["foes"]}),
            next_link_states=sorted({s["links"][0][5] for _, s in waiting if s["links"]}),
            onboard_at_peak=peak["onboard"], next_stop=peak["next_stop"],
            position_at_peak=peak["pos"], speed_at_peak=peak["speed"],
        )
    return observation


def _analyze(output, stem, departures, inherited):
    meta = output / (stem + ".json")
    data = json.loads(meta.read_bytes())
    source = output / (stem + ".jsonl")
    frames = list(parse_trace(source))
    if len(frames) != data["rows"] or data["backend"][1] != "SUMO 1.25.0":
        raise RuntimeError(f"incomplete trace or version mismatch in {stem}")
    names = [v for v, _ in TARGETS.values()]
    targets = {v: _target_stats(frames, v, data) for v in names}
    escalations = [(f["t"], v, f["vehicles"][v]["lane"]) for f in frames
                   for v in f["focus"] if f["vehicles"][v]["wait"] == 60]
    block = data["block"]
    core, bg, hashes = departures[block]
    summary = {k: v for k, v in data.items() if k not in ("vehicles", "visits", "cohorts")}
    summary.update(targets=targets, count_at_60=len(escalations), scenario_sha256=hashes,
                   trace=_archive(source, OUT / (stem + ".jsonl.gz")),
                   manifest=_archive(meta, OUT / (stem + ".json.gz")))
    if data["failure"]:
        summary["envelope"] = _bounds(data, core, bg)
    else:
        completed = data["completed_trips"]
        if completed != (533 if data["horizon"] == 28800 else 389) or data["missed"]:
            raise RuntimeError(f"invalid service in {stem}")
        group = data["cohorts"]
        summary.update(core_Y=group["core"]["Y"] if group else data["Y"],
                       core_R=group["core"]["R_phys_final"] if group else data["R"])
    frozen = [r for r in inherited if all(r[k] == data[k] for k in ("block", "arm", "horizon", "d"))]
    summary["original_sentinel"] = bool(frozen)
    if frozen and bool(data["failure"]) != frozen[0]["failure"]:
        raise RuntimeError(f"failure status diverged for {stem}")
    if frozen and not data["failure"]:
        summary["replay_delta_Y"] = summary["core_Y"] - frozen[0]["core_Y"]
        summary["replay_delta_R"] = summary["core_R"] - frozen[0]["core_R"]
    return summary


def isolated_arrivals():
    """Sweep the signal offset in a road-only, zero-hold negative control.

    The two routes cross at J385. They use the original network, the original
    bus type, one pair at a time, and no upstream stop, social traffic or
    downstream queue. Offsets test sufficiency of two coincident arrivals.
    """
    sys.dont_write_bytecode = True
    pilot.configure_runtime()
    import libsumo as api

    net = network_path()
    before = sha256(net)
    timetable = net.parent.parent / "d_bus_rou/2_bus_timetable.rou.xml"
    routes = {"east": ("E_J422_J385.210", "E_J385_J370"),
              "north": ("E_J389_J385.210", "E_J385_J401")}
    bus = ET.parse(timetable).find('vType[@id="Bus"]')
    fixture = ET.Element("routes")
    fixture.append(bus)
    rows = []
    with tempfile.TemporaryDirectory(prefix="j385_fixture_") as tmp:
        types = Path(tmp) / "fixture.rou.xml"
        ET.ElementTree(fixture).write(types)
        api.start(["sumo", "-n", str(net), "-r", str(types), "--no-step-log",
                   "--seed", "9101", "--route-steps", "1"])
        try:
            for route, edges in routes.items():
                api.route.add(route, edges)
            for offset in range(90):
                t = int(api.simulation.getTime())
                begin = t + (offset - t) % 90
                if begin > t:
                    api.simulationStep(begin)
                ids = {f"{route}_{offset}": route for route in routes}
                for v, route in ids.items():
                    lane = routes[route][0] + "_1"
                    api.vehicle.add(v, route, typeID="Bus", departLane="1",
                                    departPos=str(api.lane.getLength(lane) - 25.))
                    api.vehicle.setSpeedFactor(v, 1.)
                waits = dict.fromkeys(ids, 0.)
                arrived = {}
                teleports = []
                entered = {}
                for step in range(1, 501):
                    api.simulationStep()
                    for v in api.simulation.getDepartedIDList():
                        entered[v] = api.vehicle.getDeparture(v)
                    for v in api.simulation.getStartingTeleportIDList():
                        teleports.append([v, begin + step - 1])
                    for v in api.simulation.getArrivedIDList():
                        arrived[v] = begin + step - 1
                    for v in api.vehicle.getIDList():
                        waits[v] = max(waits[v], api.vehicle.getWaitingTime(v))
                    if arrived.keys() == ids.keys():
                        break
                if arrived.keys() != ids.keys() or entered != dict.fromkeys(ids, begin):
                    raise RuntimeError("incomplete or unpaired local fixture")
                rows.append(dict(offset=offset, insert=begin, arrival=arrived, peak_wait=waits,
                                 teleports=teleports))
        finally:
            api.close()
    if sha256(net) != before:
        raise RuntimeError("source network changed")
    return dict(net_sha256=before, runs=rows, routes=routes, seed=9101,
                max_wait=max(max(x["peak_wait"].values()) for x in rows),
                teleports=sum(len(x["teleports"]) for x in rows))


TRACE_FIELDS = dict(
    t="Observation time in seconds. A teleport at t−1 is first observable at t.",
    focus="Both named bus IDs while on J385 approaches or internals. For all vehicles, "
          "wait 59+ s and teleports. Buses logged every "
          "tick from wait 59 s. The 9102 capture also follows 406X_14 from 11950 s and "
          "includes the upstream merge.",
    vehicles="Keys are vehicle IDs. Sidecar vehicles give route ID, full edge sequence, "
             "length in m, type, insertion and arrival. Null arrival means right-censored "
             "at end_tick. The index field is the zero-based route edge. pos and xy are in m, "
             "speed in m/s and wait in s. stop and signals are SUMO vehicle bitfields.",
    links="First three vehicle links. turns contains all current lane links. "
          "libsumo 1.25 order is [toLane, priority, open, hasFoe, viaLane, state, direction, length].",
    leader="Vehicle.getLeader within 100 m, [id, gap].",
    foes="Vehicle.getJunctionFoes within 80 m, [id, egoDist, foeDist, egoExitDist, "
         "foeExitDist, egoLane, foeLane, egoResponse, foeResponse]. Nearby actors include "
         "the focal vehicle's leader, reported foes and vehicles inside the junction. "
         "Conflicts do not on their own establish a causal blocker.",
    signal="J385 TLS state in linkIndex order. tls contains [TLS id, index, distance, state] "
           "for the next light. A light in view can be downstream of a priority merge.",
)


def _assemble(output, stems, fixture):
    inherited = _sentinels()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="j385_inputs_") as tmp:
        departures = {block: _departures(block, tmp) for block in TARGETS}
        episodes = [_analyze(output, stem, departures, inherited) for stem in sorted(stems)]
    if len(episodes) != 10:
        raise RuntimeError("expected 10 nominal runs")
    # Both horizons share a core tape. Retain both failed runs but avoid implying
    # that finite and continued operation before the failure are independent.
    for b in TARGETS:
        pair = [r for r in episodes if r["block"] == b and r["arm"] == ARMS[1]]
        if len(pair) != 2:
            raise RuntimeError("missing A1 horizon")
        for r in pair:
            events = [e for e in r["teleports"] if e["bus"]]
            if len(events) != 1 or (events[0]["id"], events[0]["t"]) != TARGETS[b]:
                raise RuntimeError(f"unexpected bus teleport on b{b}")
        for k in ("accrued", "completed", "entered"):
            if pair[0]["prefix"][k] != pair[1]["prefix"][k]:
                raise RuntimeError("A1 departure or passenger ledger mismatch between horizons")
    for r in inherited:
        if r["failure"]:
            match = next(x for x in episodes if all(x[k] == r[k] for k in ("block", "arm", "horizon")))
            r["core_Y_bounds"] = match["envelope"]["core"]["Y"]
            r["core_R_bounds"] = match["envelope"]["core"]["R"]
        else:
            r["core_Y_bounds"] = [r["core_Y"]] * 2
            r["core_R_bounds"] = [r["core_R"]] * 2
    a1 = [r for r in inherited if r["arm"] == ARMS[1]]
    bounds = {key: [sum(r[key][i] for r in a1) / len(a1) for i in range(2)]
              for key in ("core_Y_bounds", "core_R_bounds")}
    geometry_data = geometry()
    if fixture["net_sha256"] != geometry_data["net_sha256"]:
        raise RuntimeError("the isolated fixture used a different network")
    report = dict(
        episodes=episodes, geometry=geometry_data, inherited=inherited, fixture=fixture,
        trace_fields=TRACE_FIELDS, failed=4, planned=24,
        inherited_A1_equal_cell_bounds=bounds,
        inherited_by_arm={a: dict(planned=sum(r["arm"] == a for r in inherited),
                                 failed=sum(r["arm"] == a and r["failure"] for r in inherited))
                          for a in ARMS},
        convention="Hard failure on any bus teleport. Bounds use all original cohort members. "
                   "Each lower endpoint keeps only valid accrued 2W+V and completions. "
                   "Upper welfare adds 2 seconds per unresolved person-second until the "
                   "horizon, starting at the later of cutoff or floored entry. Upper "
                   "completion is 1. No recovery or subsequent service is imputed.",
        source="Batch 002 b9101 and b9102 live SUMO wave summaries, paired with strict "
               "pre-teleport Route A snapshots on the four nominal A1 failures.",
        assumptions="SUMO 1.25.0 via libsumo, service_v2, s_0, no shock or trip cap. "
                    "Common h_H after 18000 s in continued operations. Jitter 120 s. "
                    "This forensic grid is distinct from the cap refit.",
    )
    return report


def _interval(vals, percent=False):
    if percent:
        return f"[{100*vals[0]:.2f}%, {100*vals[1]:.2f}%]"
    return f"[{vals[0]:,.2f}, {vals[1]:,.2f}]"


def executive(report):
    lines = [
        "| A1 block | Horizon (s) | Bus | Actual approach | Teleport / abort (s) | "
        "Core Y envelope (s/person) | Core completion |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for r in report["episodes"]:
        if r["failure"]:
            event = next(e for e in r["teleports"] if e["bus"])
            bounds = r["envelope"]["core"]
            lines.append(f"| {r['block']} | {r['horizon']} | `{event['id']}` | "
                         f"`{event['before']}` | {event['t']} / {r['end_tick']:.0f} | "
                         f"{_interval(bounds['Y'])} | {_interval(bounds['R'], True)} |")
    return "\n".join(lines)


def _markdown(report):
    rows = [
        "## J385 live SUMO trajectory audit",
        "",
        report["assumptions"],
        "",
        "The inherited panel retains **4/24 failures**, all four nominal A1 runs. "
        "These are two days, each observed with two horizons. A1 failed 4/8 across both "
        "demand levels, A0 failed 0/4, A2 failed 0/8 and F failed 0/4. The extra A0 "
        "continued and F finite runs are paired checks outside that denominator.",
        "",
        "The inherited XML marks `J385` as a traffic light. Program 0 cycles through six "
        "phases over 90 s. The direct approaches include `E_J422_J385.210` and "
        "`E_J389_J385.210`. The earlier dossier's `E_J389_J385.150_1` is the bus-only "
        "lane serving `406X23`. Its next junction is a separate priority merge before "
        "the 334.36 m approach to the light. The JSON geometry retains exact XML for "
        "both junctions, their connections and the signal program.",
        "",
        "### Paired replays",
        "",
        "| Block | Horizon (s) | Arm | End tick | 60 s crossings | Local teleports "
        "(all vehicles) | 705X_9 peak wait | 406X_14 peak wait | Core Y |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["episodes"]:
        peaks = [str(int(target["peak_wait_s"])) if target else "unobserved"
                 for target in (r["targets"][v] for v, _ in TARGETS.values())]
        y = "failed" if r["failure"] else f"{r['core_Y']:.3f}"
        rows.append(f"| {r['block']} | {r['horizon']} | `{r['arm']}` | {r['end_tick']:.0f} | "
                    f"{r['count_at_60']} | {len(r['teleports'])} | {peaks[0]} | {peaks[1]} | {y} |")
    fixture = report["fixture"]
    rows.extend([
        "",
        "Counts are local to the recorded lanes and end at the strict guard or horizon. "
        "The b9102 recorder additionally covers the upstream merge. Waits are in seconds.",
        "",
        "### Isolated sensitivity on the unmodified map",
        "",
        "The negative control inserts a pair of buses simultaneously 25 m upstream on the "
        "two straight-through movements at each of the 90 signal offsets. It uses the native "
        "Bus type at speed factor 1 and removes stops, holds and other traffic. "
        f"There were {fixture['teleports']}/180 teleports and a maximum wait of "
        f"{fixture['max_wait']:.0f} s. This tests whether the crossing alone is sufficient. "
        "It neither identifies every incident cause nor changes any inherited outcome.",
        "",
        "### Conservative accounting",
        "",
        report["convention"],
        "",
        executive(report),
        "",
        "| Continued A1 | Background N | Background Y | Combined Y |",
        "|---|---:|---:|---:|",
    ])
    for r in report["episodes"]:
        if r["failure"] and r["horizon"] == 28800:
            bg = r["envelope"]["background"]
            rows.append(f"| {r['block']} | {bg['N']} | {_interval(bg['Y'])} | "
                        f"{_interval(r['envelope']['all']['Y'])} |")
    bounds = report["inherited_A1_equal_cell_bounds"]
    rows.extend([
        "",
        f"Weighting the eight inherited A1 episodes equally gives a core Y interval of "
        f"{_interval(bounds['core_Y_bounds'])} s/person and completion "
        f"{_interval(bounds['core_R_bounds'], True)}. These deterministic bounds "
        "express missing outcomes. They are not confidence intervals.",
        "",
        "Each `j385_b{block}_{arm}_{horizon}.jsonl.gz` contains time-ordered frames. "
        "The matching `.json.gz` holds full routes, insertion and arrival records, "
        "stop decisions, guard status and warnings. The summary records both SHA-256 "
        "digests and defines tuple fields under `trace_fields`. Null arrivals indicate "
        "censoring. The live elapsed-time convention places a teleport on the tick "
        "immediately before it is reported by TraCI.",
        "",
        "Reproduce from the project root using "
        "`LIBSUMO_AS_TRACI=1 OPENBLAS_NUM_THREADS=1 python -B -m "
        "bus_h2o.phase3_changsha_bridge.j385_forensics --workers 6`.",
        "",
    ])
    return "\n".join(rows)


def write_reports(report):
    _save_json(OUT / "j385_summary.json", report)
    (OUT / "j385_summary.md").write_text(_markdown(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/j385")
    args = parser.parse_args()
    if not 1 <= args.workers <= 6:
        parser.error("require 1 to 6 workers")
    output = args.cache_dir
    stems = run(output, args.workers)
    write_reports(_assemble(output, stems, isolated_arrivals()))


if __name__ == "__main__":
    main()
