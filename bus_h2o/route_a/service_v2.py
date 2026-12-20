"""Physical stop visits in SUMO 1.25 on the one-second Route A clock.

An exchange at physical time t appears in the observation at t+1, possibly
already on arrival. Protect it through t+3, including during a hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path


def diagnostic_options(directory=None, stop_output=None, tripinfo_output=None):
    """Keep warnings enabled and write diagnostics separately from inputs."""
    options = []
    if directory is not None:
        directory = Path(directory)
        stop_output = stop_output or directory / "stops.xml"
        tripinfo_output = tripinfo_output or directory / "tripinfo.xml"
    for flag, path in (
        ("--stop-output", stop_output),
        ("--tripinfo-output", tripinfo_output),
        ("--error-log", directory / "errors.log" if directory is not None else None),
    ):
        if path is not None:
            path = Path(path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            options.extend((flag, str(path)))
    if tripinfo_output is not None:
        options.append("--tripinfo-output.write-unfinished")
    return options


def eligible_waiters(api, stop_id, line_id):
    return {pid for pid in api.busstop.getPersonIDs(stop_id)
            if line_id in api.person.getStage(pid).line.split()}


@dataclass
class Visit:
    bus_id: str
    stop_id: str
    arrival: float
    terminal: bool
    capacity: int
    due: set[str]
    queue: set[str]
    onboard: set[str]
    exchange_end: float
    ready: float | None = None
    deadline: float | None = None
    close: float | None = None
    row: dict | None = None

    def command(self, api, hold, row):
        if self.ready is None or self.deadline is not None:
            raise RuntimeError(f"invalid hold epoch on {self.bus_id} at {self.stop_id}")
        self.deadline = self.ready + ceil(hold)
        self.row = row
        row.update(
            arrival_time=self.arrival, service_ready_time=self.ready,
            base_dwell_actual=self.ready - self.arrival,
            commanded_hold=hold, quantized_hold=ceil(hold),
            due_alight_at_arrival=len(self.due), eligible_wait_at_arrival=len(self.queue),
            terminal=self.terminal, missed_alighting_events=0,
            realized_departure_time=None, realized_additional_hold=None,
            exchange_overrun_seconds=None, blocked_seconds=None, door_close_time=None,
            last_exchange_end=self.exchange_end,
        )
        self.release_if_safe(api, self.ready)

    def release_if_safe(self, api, now):
        if self.close is None and now >= max(self.deadline, self.exchange_end):
            api.vehicle.setStopParameter(self.bus_id, 0, "duration", "0")
            self.close = now
            self.row.update(door_close_time=now, exchange_overrun_seconds=now - self.deadline,
                            last_exchange_end=self.exchange_end)


class MandatoryService:
    """Per-episode physical visit ledger, including uncontrolled and terminal visits."""

    def __init__(self):
        self.active = {}
        self.log = []
        self.destinations = {}
        self.served = {}
        self.exits = []
        self.transferred = set()
        self.completed = set()

    def observe(self, bridge, api, bus, now):
        bid, line = bus.bus_id_s, bus.belong_line_id_s
        vehicle = api.vehicle
        bus.distance_n = vehicle.getDistance(bid)
        bus.bus_speed_n = vehicle.getSpeed(bid)
        visit = self.active.get(bid)
        if not vehicle.isAtBusStop(bid):
            if visit is not None:
                self._departed(bridge, api, bus, visit)
            bus.bus_state_s = "Edge"
            return

        onboard = set(vehicle.getPersonIDList(bid))
        if visit is None:
            stop = vehicle.getStops(bid, 1)[0]
            sid = stop.stoppingPlaceID
            stops = bridge.line_obj_dic[line].stop_id_l
            index = self.served.get(bid, 0)
            if index >= len(stops) or stops[index] != sid or stop.arrival != now - 1:
                raise RuntimeError(f"unexpected stop or arrival tick on {bid} at {sid} ({now})")
            vehicle.setStopParameter(bid, 0, "duration", "3600.0")
            bridge._protected_base_service_visits.add((line, bid, sid))
            before = self.destinations.get(bid, {})
            # Recover first-tick exits from exact ride stages at the last
            # departure. The old stage may no longer exist when observed.
            due = bridge._missed_alightings(sid, onboard) | (before.keys() - onboard)
            # The first boarding may already be visible at t0. It belonged
            # to the arrival queue and is already resolved for readiness.
            queue = eligible_waiters(api, sid, line) | (onboard - before.keys())
            visit = self.active[bid] = Visit(
                bid, sid, stop.arrival, index == len(stops) - 1,
                vehicle.getPersonCapacity(bid), due, queue, set(before), stop.arrival,
            )
            bus.bus_state_s = "Stop"
            bus.just_server_stop_data_d = {sid: [stop.arrival, None]}
            bus.arriver_stop_time_d[sid] = stop.arrival
            bus.trajectory_dict.setdefault(sid, []).append(stop.arrival)
        sid = visit.stop_id
        if visit.close is None and (now - visit.arrival) % 1800 == 0:
            # A blocked or unresolved visit must never expire by timeout.
            vehicle.setStopParameter(bid, 0, "duration", "3600.0")
        if visit.onboard != onboard:
            # Native boarding precedes SUMO's release test on the close tick.
            # A new acceptance cancels the attempted close, even for hold 0.
            if visit.close is not None:
                vehicle.setStopParameter(bid, 0, "duration", "3600.0")
                visit.close = None
                visit.row.update(door_close_time=None, exchange_overrun_seconds=None)
            for pid in sorted(visit.onboard - onboard):
                person = bridge.passenger_obj_dic[pid]
                transfer = person.transfer_stop_id_s and pid not in self.transferred
                expected = person.transfer_stop_id_s if transfer else person.end_stop_id_s
                if pid in self.completed or self.destinations[bid].get(pid) != sid or expected != sid:
                    raise RuntimeError(f"wrong-stop exit for {pid} from {bid} at {sid}")
                (self.transferred if transfer else self.completed).add(pid)
                self.exits.append((pid, bid, sid, now - 1))
            visit.exchange_end = now + 2
            visit.onboard = onboard
            if visit.row is not None:
                visit.row["last_exchange_end"] = visit.exchange_end
        if visit.deadline is not None:
            visit.release_if_safe(api, now)
            return
        if visit.ready is not None:
            raise RuntimeError(f"unanswered decision on {bid} at {sid}")
        if now < max(visit.arrival + 4, visit.exchange_end):
            return
        if bridge._missed_alightings(sid, onboard):
            return
        if visit.terminal:
            if onboard:
                raise RuntimeError(f"rider with a different destination at terminal {bid} {sid}")
        elif len(onboard) < visit.capacity and not visit.queue.isdisjoint(api.busstop.getPersonIDs(sid)):
            return
        visit.ready = now
        bus.just_server_stop_data_d[sid][1] = now

    def uncontrolled(self, api, bus_id):
        visit = self.active[bus_id]
        row = dict(bus_id=bus_id, stop_id=visit.stop_id, controlled=False)
        visit.command(api, 0.0, row)
        self.log.append(row)

    def _departed(self, bridge, api, bus, visit):
        bid, sid = visit.bus_id, visit.stop_id
        stop = api.vehicle.getStops(bid, -1)[0]
        onboard = set(api.vehicle.getPersonIDList(bid))
        if (stop.stoppingPlaceID != sid or visit.close is None
                or stop.depart < max(visit.close, visit.exchange_end)
                or onboard != visit.onboard):
            raise RuntimeError(f"unprotected departure on {bid} at {sid}")
        missed = bridge._missed_alightings(sid, onboard)
        bridge._audit.departed(bus, sid, api, onboard, missed)
        if missed or (visit.terminal and onboard):
            raise RuntimeError(f"incomplete physical alighting on {bid} at {sid}")
        self.destinations[bid] = {pid: api.person.getStage(pid).destStop for pid in onboard}
        bus.depart_stop_time_d[sid] = stop.depart
        visit.row.update(realized_departure_time=stop.depart,
                         realized_additional_hold=stop.depart - visit.ready,
                         blocked_seconds=stop.depart - visit.close)
        self.served[bid] = self.served.get(bid, 0) + 1
        del self.active[bid]

    def retired(self, bridge, bid):
        line = bridge.bus_obj_dic[bid].belong_line_id_s
        if (bid in self.active or self.destinations.get(bid)
                or self.served.get(bid) != len(bridge.line_obj_dic[line].stop_id_l)):
            raise RuntimeError(f"vehicle removed without complete terminal service on {bid}")
