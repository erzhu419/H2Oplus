"""Live service-v2 actuator and independent SUMO output reconciliation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from .baselines import checked_hold
from .manifest import NetworkBManifest, ServiceTracker, summarize
from .sumo_compiler import compile_scenario


@dataclass
class _Visit:
    arrival: float
    required: set
    decision: dict = None


class _Episode:
    def __init__(self, api, manifest, policy, can_use_cross_line):
        self.api = api
        self.policy = policy
        self.tracker = ServiceTracker(manifest, can_use_cross_line)
        self.capacity = manifest.config.bus_capacity
        self.berths = manifest.config.berth_capacity
        self.trips = {t.bus_id: t for t in manifest.trips}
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
        self.bus_seconds = self.peak = self.missed = self.teleports = 0

    def _eligible(self, trip, stop):
        return {p for p in self.api.busstop.getPersonIDs(stop)
                if trip.line in self.people[p].eligible_lines}

    def _arrive(self, bus, t):
        trip, i = self.trips[bus], self.index[bus]
        stop = trip.stops[i]
        vehicle = self.api.vehicle
        record = vehicle.getStops(bus, 1)[0]
        if record.stoppingPlaceID != stop or record.arrival != t or bus in self.visits:
            raise RuntimeError(f"unexpected SUMO arrival for {bus} at {stop}")
        vehicle.setStopParameter(bus, 0, "duration", "3600.0")
        if trip.delay_s and i == 2:
            vehicle.setSpeedFactor(bus, 1.0)
        self.tracker.arrive(trip, i, t)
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
            visit.decision = dict(decision_time=now, hold=hold)
        # SUMO 1.25 subtracts one tick before its first release test.
        duration = hold + 1 if hold > 0 else 0
        self.api.vehicle.setStopParameter(bus, 0, "duration", str(duration))

    def _depart(self, bus, t):
        visit = self.visits.pop(bus)
        trip, i = self.trips[bus], self.index[bus]
        stop = trip.stops[i]
        record = self.api.vehicle.getStops(bus, -1)[0]
        if (visit.decision is None or record.stoppingPlaceID != stop or record.depart != t
                or t < visit.decision["decision_time"] + round(visit.decision["hold"], 3)):
            raise RuntimeError(f"unprotected SUMO departure for {bus} at {stop}")
        visit.decision["departure_time"] = t
        load = self.loads[bus]
        self.missed += sum(self.people[p].dest_stop == stop for p in load)
        if len(load) == self.capacity:
            # Same-tick insertions first become boardable on the next step.
            self.denials.update(p for p in self._eligible(trip, stop)
                                if self.people[p].depart_time < t)
        self.tracker.depart(trip, i, t)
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
        loads = Counter((bus, self.people[p].origin_stop) for p, bus in self.carrier.items())
        exits = Counter((self.carrier[p], self.people[p].dest_stop) for p in self.alighted)
        visits = Counter((b, stop, loads[b, stop], exits[b, stop])
                         for b, trip in self.trips.items() for stop in trip.stops)
        rows = ET.parse(stops).findall("stopinfo")
        recorded = Counter((r.get("id"), r.get("busStop"), int(r.get("loadedPersons")),
                            int(r.get("unloadedPersons"))) for r in rows)
        if recorded != visits:
            raise RuntimeError("SUMO stop output disagrees with observed passenger exchanges")
        # Half-open occupation intervals release a berth before admitting a
        # replacement at the same instant, regardless of XML row order.
        events = []
        for row in rows:
            stop = row.get("busStop")
            start, end = float(row.get("started")), float(row.get("ended"))
            if end - start < 4:
                raise RuntimeError(f"incomplete dwell at {stop}")
            events.extend(((start, 1, stop), (end, -1, stop)))
        occupancy = Counter()
        peak = 0
        for t, delta, stop in sorted(events):
            occupancy[stop] += delta
            peak = max(peak, occupancy[stop])
            if occupancy[stop] > self.berths:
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


def run_sumo(manifest: NetworkBManifest, policy, output_dir, *, can_use_cross_line=True):
    """Compile, execute and audit one manifest. Keep all XML and warnings in output_dir."""
    import libsumo

    version = libsumo.getVersion()[1]
    if version != "SUMO 1.25.0":
        raise RuntimeError(f"expected SUMO 1.25.0, found {version}")
    cfg = compile_scenario(manifest, Path(output_dir).resolve())
    stops, trips, errors = (cfg.parent / n for n in ("stops.xml", "tripinfo.xml", "errors.log"))
    run = _Episode(libsumo, manifest, policy, can_use_cross_line)
    libsumo.start(["sumo", "-c", str(cfg)])
    try:
        run.run(manifest.config.horizon_s)
    finally:
        libsumo.close()
    peak_occupancy = run.verify_outputs(stops, trips)
    warnings = errors.read_text().splitlines()
    metrics = summarize(manifest, run.boarded, run.alighted, run.denials, run.peak,
                        run.bus_seconds, run.missed, run.teleports)
    return dict(metrics, stop_output=str(stops), tripinfo_output=str(trips), error_log=str(errors),
                stop_visits=sum(run.index.values()), passenger_ids_reconciled=len(run.entered),
                peak_berth_occupancy=peak_occupancy,
                version=version, warnings=len(warnings), log=run.log)
