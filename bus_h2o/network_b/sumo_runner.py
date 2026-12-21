"""Live service-v2 actuator and independent SUMO output reconciliation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

from .baselines import checked_hold
from .manifest import NetworkBManifest, ServiceTracker, require_clean_service, summarize
from .sumo_compiler import _speed, compile_scenario


@dataclass
class _Visit:
    arrival: float
    required: set
    decision: dict = None
    last_exchange: Optional[float] = None
    close: Optional[float] = None

    def release_time(self):
        deadline = self.decision["decision_time"] + ceil(self.decision["hold"])
        return deadline if self.last_exchange is None else max(deadline, self.last_exchange + 3)


class _Episode:
    def __init__(self, api, manifest, policy, can_use_cross_line, forecast_mode: str = "launch"):
        self.api = api
        self.policy = policy
        self.config = manifest.config
        self.tracker = (forecast_mode(manifest, can_use_cross_line) if callable(forecast_mode)
                        else ServiceTracker(manifest, can_use_cross_line, forecast_mode=forecast_mode))
        self.capacity = manifest.config.bus_capacity
        self.berths = manifest.config.berth_capacity
        self.berths_per_lane = manifest.config.berths_per_lane
        self.trips = {t.bus_id: t for t in manifest.trips}
        self.platforms = {(t.line, s): manifest.config.platform_id(t.line, s)
                          for t in manifest.trips for s in t.stops}
        self.people = {p.pid: p for p in manifest.passengers}
        if len(self.trips) != len(manifest.trips) or len(self.people) != len(manifest.passengers):
            raise ValueError("duplicate ID in Network B manifest")
        self.index = Counter()
        self.visits = {}
        self.loads = defaultdict(set)
        self.active = set()
        self.launched = set()
        self.entered = set()
        self.completed = set()
        self.boarded = {}
        self.alighted = {}
        self.carrier = {}
        self.denials = Counter()
        self.log = []
        self.terminal_log = {}
        self.bus_seconds = self.peak = self.missed = self.teleports = 0

    def _eligible(self, trip, stop):
        return {p for p in self.api.busstop.getPersonIDs(self.platforms[trip.line, stop])
                if trip.line in self.people[p].eligible_lines}

    def _arrive(self, bus, t):
        trip, i = self.trips[bus], self.index[bus]
        stop = trip.stops[i]
        vehicle = self.api.vehicle
        record = vehicle.getStops(bus, 1)[0]
        if (record.stoppingPlaceID != self.platforms[trip.line, stop]
                or record.arrival != t or bus in self.visits):
            raise RuntimeError(f"unexpected SUMO arrival for {bus} at {stop}")
        vehicle.setStopParameter(bus, 0, "duration", "3600.0")
        if hasattr(trip, "delay_link2_s") and i == 1:
            spacing, base = self.config.stop_spacing_m, self.config.approach_time_s
            vehicle.setSpeedFactor(bus, _speed(spacing, base + trip.delay_link2_s) / _speed(spacing, base))
        if (trip.delay_s or hasattr(trip, "delay_link2_s")) and i == 2:
            vehicle.setSpeedFactor(bus, 1.0)
        # Read the previous load before SUMO's arrival-tick exchanges.
        self.tracker.arrive(trip, i, t, len(self.loads[bus]))
        self.visits[bus] = _Visit(t, self._eligible(trip, stop))

    def _exchange(self, bus, t):
        # SUMO tripinfo ride.depart is the vehicle departure. Only the live
        # onboard IDs distinguish waiting from riding during an open-door hold.
        trip = self.trips[bus]
        stop = trip.stops[self.index[bus]]
        before = self.loads[bus]
        after = set(self.api.vehicle.getPersonIDList(bus))
        if len(after) > self.capacity or len(after) != self.api.vehicle.getPersonNumber(bus):
            raise RuntimeError(f"inconsistent load on {bus}")
        if after != before:
            visit = self.visits[bus]
            visit.last_exchange = t
            # A late boarding on the attempted close tick cancels the close.
            if visit.close is not None:
                self.api.vehicle.setStopParameter(bus, 0, "duration", "3600.0")
                visit.close = None
        for p in after - before:
            person = self.people[p]
            if (p in self.boarded or person.origin_stop != stop
                    or trip.line not in person.eligible_lines):
                raise RuntimeError(f"invalid boarding of {p} on {bus} at {stop}")
            self.boarded[p] = t
            self.carrier[p] = bus
        for p in before - after:
            if self.people[p].dest_stop != stop:
                raise RuntimeError(f"unexpected exit by {p} from {bus} at {stop}")
            self.alighted[p] = t
        self.loads[bus] = after

    def _decide(self, bus, visit, now):
        if visit.decision is not None or now < visit.arrival + 4:
            return
        trip, i = self.trips[bus], self.index[bus]
        stop = trip.stops[i]
        load = self.loads[bus]
        terminal = i == len(trip.stops) - 1
        if (terminal and load) or any(self.people[p].dest_stop == stop for p in load):
            return
        # Another line can serve a frozen flexible waiter during this visit.
        if len(load) < self.capacity and not visit.required <= self.boarded.keys():
            return
        hold = 0.0
        if not terminal:
            queue = self._eligible(trip, stop)
            obs = self.tracker.observe(trip, i, now, len(load), len(queue))
            hold = checked_hold(self.policy(obs))
            visit.decision = dict(obs, hold=hold, arrival_time=visit.arrival, decision_time=now)
            self.log.append(visit.decision)
        else:
            visit.decision = dict(bus_id=bus, stop_id=stop, stop_index=i,
                                  arrival_time=visit.arrival, decision_time=now, hold=hold)
            self.terminal_log[bus] = visit.decision

    def _depart(self, bus, t):
        visit = self.visits.pop(bus)
        trip, i = self.trips[bus], self.index[bus]
        stop = trip.stops[i]
        record = self.api.vehicle.getStops(bus, -1)[0]
        if (visit.close is None or record.stoppingPlaceID != self.platforms[trip.line, stop]
                or record.depart != t
                or t < visit.release_time()):
            raise RuntimeError(f"unprotected SUMO departure for {bus} at {stop}")
        visit.decision.update(departure_time=t, last_exchange=visit.last_exchange)
        load = self.loads[bus]
        self.missed += sum(self.people[p].dest_stop == stop for p in load)
        if len(load) == self.capacity:
            # Same-tick insertions first become boardable on the next step.
            self.denials.update(p for p in self._eligible(trip, stop)
                                if self.people[p].depart_time < t)
        self.tracker.depart(trip, i, t, len(load))
        self.index[bus] += 1

    def run(self, horizon):
        sim = self.api.simulation
        while sim.getTime() < horizon:
            self.api.simulationStep()
            # The step ending at 'now' reports native events timestamped now-1.
            now = sim.getTime()
            t = now - 1
            self.teleports += sim.getStartingTeleportNumber()
            self.entered.update(sim.getDepartedPersonIDList())
            self.completed.update(sim.getArrivedPersonIDList())
            for bus in sim.getDepartedIDList():
                self.active.add(bus)
                self.launched.add(bus)
                self.tracker.launch(self.trips[bus], t)
            for bus in sim.getArrivedIDList():
                self.active.remove(bus)
            self.bus_seconds += len(self.active)
            self.peak = max(self.peak, len(self.active))
            for bus in sim.getStopStartingVehiclesIDList():
                self._arrive(bus, t)
            for bus in self.visits:
                self._exchange(bus, t)
            for bus in sim.getStopEndingVehiclesIDList():
                self._depart(bus, t)
            for bus, visit in self.visits.items():
                self._decide(bus, visit, now)
                if visit.close is None and visit.decision is not None and now >= visit.release_time():
                    self.api.vehicle.setStopParameter(bus, 0, "duration", "0")
                    visit.close = now

        waiting = {p for stop in self.api.busstop.getIDList()
                   for p in self.api.busstop.getPersonIDs(stop)}
        if (self.entered != self.people.keys() or self.completed != self.alighted.keys()
                or waiting != self.entered - self.boarded.keys()
                or waiting != set(self.api.person.getIDList())):
            raise RuntimeError("SUMO person events, stops and onboard IDs disagree")
        if (self.launched != self.trips.keys() or self.active or self.visits
                or self.alighted.keys() != self.boarded.keys()
                or any(self.index[b] != len(trip.stops) for b, trip in self.trips.items())):
            raise RuntimeError("service did not drain by the configured horizon")

    def verify_outputs(self, stops, trips):
        # Reconstruct the last physical exchange independently of the door
        # controller. SUMO ride.depart records bus movement, not boarding.
        loads, exits = Counter(), Counter()
        last = {}
        for pid, bus in self.carrier.items():
            person = self.people[pid]
            origin, destination = (bus, person.origin_stop), (bus, person.dest_stop)
            loads[origin] += 1
            exits[destination] += 1
            last[origin] = max(last.get(origin, -1), self.boarded[pid])
            last[destination] = max(last.get(destination, -1), self.alighted[pid])
        visits = Counter((b, stop, loads[b, stop], exits[b, stop])
                         for b, trip in self.trips.items() for stop in trip.stops)
        rows = ET.parse(stops).findall("stopinfo")
        logical = {platform: stop for (_, stop), platform in self.platforms.items()}
        recorded = Counter((r.get("id"), logical[r.get("busStop")], int(r.get("loadedPersons")),
                            int(r.get("unloadedPersons"))) for r in rows)
        if recorded != visits:
            raise RuntimeError("SUMO stop output disagrees with observed passenger exchanges")
        # Half-open occupation intervals release a berth before admitting a
        # replacement at the same instant, regardless of XML row order.
        events = []
        for row in rows:
            stop = logical[row.get("busStop")]
            start, end = float(row.get("started")), float(row.get("ended"))
            if end - start < 4:
                raise RuntimeError(f"incomplete dwell at {stop}")
            exchange = last.get((row.get("id"), stop))
            if exchange is not None and end < exchange + 3:
                raise RuntimeError(f"SUMO released {row.get('id')} before exchange completion at {stop}")
            platform = row.get("busStop")
            events.extend(((start, 1, platform), (end, -1, platform)))
        occupancy = Counter()
        per_lane = Counter()
        peak = 0
        for t, delta, platform in sorted(events):
            stop = logical[platform]
            per_lane[platform] += delta
            occupancy[stop] += delta
            peak = max(peak, occupancy[stop])
            if occupancy[stop] > self.berths or per_lane[platform] > self.berths_per_lane:
                raise RuntimeError(f"berth capacity exceeded at {stop} at {t}")
        tree = ET.parse(trips)
        people, fleet = tree.findall("personinfo"), tree.findall("tripinfo")
        if (Counter(p.get("id") for p in people) != Counter(self.people.keys())
                or Counter(v.get("id") for v in fleet) != Counter(self.trips.keys())
                or sum(float(v.get("duration")) for v in fleet) != self.bus_seconds):
            raise RuntimeError("SUMO tripinfo disagrees with the manifest or fleet clock")
        for row in people:
            p, ride = row.get("id"), row.find("ride")
            if (float(row.get("depart")) != self.people[p].depart_time
                    or ride.get("vehicle") != self.carrier.get(p, "NULL")
                    or float(ride.get("arrival")) != self.alighted.get(p, -1)):
                raise RuntimeError(f"SUMO ride disagrees with live events for {p}")
        return peak


def run_sumo_episode(manifest: NetworkBManifest, policy, output_dir, *, can_use_cross_line=True,
                     policy_factory=None, include_passenger_ledger=False, forecast_mode: str = "launch"):
    """Compile and audit a live run, optionally binding policy to the native tracker.

    All XML and warnings stay in output_dir. The optional exchange ledger is
    returned only after the independent native stop and trip checks pass.
    """
    import libsumo

    if (policy is None) == (policy_factory is None):
        raise ValueError("Provide either policy or policy_factory")
    version = libsumo.getVersion()[1]
    if version != "SUMO 1.25.0":
        raise RuntimeError(f"expected SUMO 1.25.0, found {version}")
    cfg = compile_scenario(manifest, Path(output_dir).resolve())
    stops, trips, errors = (cfg.parent / n for n in ("stops.xml", "tripinfo.xml", "errors.log"))
    run = _Episode(libsumo, manifest, policy, can_use_cross_line, forecast_mode=forecast_mode)
    if policy_factory is not None:
        run.policy = policy_factory(run.tracker)
    libsumo.start(["sumo", "-c", str(cfg)])
    try:
        run.run(manifest.config.horizon_s)
    finally:
        libsumo.close()
        # Preserve the native evidence even when a teleport disrupted the
        # normal end-of-episode reconciliation.
        if run.missed or run.teleports:
            diagnostic = dict(version=version, manifest_sha256=manifest.sha256,
                              missed_alightings=run.missed, teleports=run.teleports,
                              stop_output=str(stops), tripinfo_output=str(trips), error_log=str(errors))
            (cfg.parent / "rejection.json").write_text(json.dumps(diagnostic, indent=2) + "\n",
                                                      encoding="utf-8")
            require_clean_service(run.missed, run.teleports)
    peak_occupancy = run.verify_outputs(stops, trips)
    warnings = errors.read_text().splitlines()
    metrics = summarize(manifest, run.boarded, run.alighted, run.denials, run.peak,
                        run.bus_seconds, run.missed, run.teleports)
    if include_passenger_ledger:
        metrics["passenger_ledger"] = (run.boarded, run.alighted, run.denials)
        metrics["passenger_carrier"] = run.carrier
    return dict(metrics, stop_output=str(stops), tripinfo_output=str(trips), error_log=str(errors),
                stop_visits=sum(run.index.values()), passenger_ids_reconciled=len(run.entered),
                peak_berth_occupancy=peak_occupancy,
                version=version, warnings=len(warnings), log=run.log, terminal_log=run.terminal_log)


# Keep the established screen and live-test entry point.
run_sumo = run_sumo_episode
