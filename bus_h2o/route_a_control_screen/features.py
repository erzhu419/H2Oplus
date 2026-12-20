"""Causal Changsha sensors for decisions after mandatory service.

Install Sensors immediately after reset. Each eligible FIFO records arrivals
on insertion, including transfers and shared-service entries. A flexible
arrival contributes once to each eligible line. Track 1's nominal prior
allocates flexible traffic by scheduled frequency, so innovations at shared
stops can have nonzero means even without a shock. Boarding removes riders
from the FIFO while leaving that sensor history intact. The histories live
in the simulator snapshot so a branch cannot observe a sibling's events.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from copy import deepcopy
from math import ceil, exp, floor, inf, sqrt
from typing import NamedTuple

from bus_h2o.mdp_contract_v7 import RAW_EVENT_STATE_INDEX as IDX
from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
from bus_h2o.route_a.causal_prior import CausalArrivalRatePrior


ABSENT = 1e6
CAPACITY = 50  # Published Changsha vehicle type.
DWELL = 10.0   # Nominal elapsed seconds between arrival and motion.


class Z(NamedTuple):
    """Raw headway feedback and common pre-decision feasibility information."""

    line: str
    trip: int
    stop: int
    now: float
    launch: float
    headway: float
    b: float
    p: float
    remaining: float
    # Time between the estimated arrival at the route terminus and the
    # published controller change. No handover in a finite-service episode.
    handover_slack: float = inf
    downstream_rate: float = 0.

    @property
    def floor_active(self):
        return int(self.p > self.b)

    def project(self, hold):
        """Preview the trip-budget mask and actuator without debiting the trip."""
        return int(min(60, self.remaining, max(0, ceil(hold))))

    @property
    def b_tick(self):
        return self.project(self.b)

    @property
    def p_tick(self):
        return self.project(self.p)


def safe_grid(z: Z) -> tuple[int, ...]:
    """The simulator applies CausalResourceMask.project once at execution."""
    b = z.b
    values = (b, 0, 15, 30, 45, 60, b - 5, b + 5, b - 15, b + 15, z.p)
    return tuple(sorted({z.project(a) for a in values}))


class X(NamedTuple):
    x1: float
    x2: float
    x3: float


class Stop(NamedTuple):
    """Travel excludes dwell. ETAs are seconds from now, negative if departed.

    The competitor must have available seats and a common downstream stop.
    The positive ABSENT sentinel means no such service is expected.
    """

    travel: float
    rate: float
    queue: float
    leader: float
    follower: float
    competitor: float
    seats: float


class Corridor(NamedTuple):
    load: float
    capacity: float
    speed: float
    stops: tuple[Stop, ...]


def expected_300(prior: CausalArrivalRatePrior, line: str, stop: str, now: float) -> float:
    """Integrate the frozen rate across hour boundaries and the drain."""
    left = max(0.0, now - 300)
    end = min(now, prior.hours * 3600)
    result = 0.0
    while left < end:
        right = min(end, (int(left // 3600) + 1) * 3600)
        result += (right - left) * prior.required_rate(stop, line, left)
        left = right
    return result


class ArrivalQueue(list):
    """Line-eligible FIFO with an independent arrival counter on (t-300, t]."""

    def __init__(self):
        super().__init__()
        self.times = []
        self.last = None
        self.ema_ratio = 1.0

    def append(self, passenger):
        # Different input streams (e.g. transfers) can interleave within a tick.
        insort(self.times, passenger.appear_time)
        super().append(passenger)

    def count_300(self, now):
        return bisect_right(self.times, now) - bisect_right(self.times, now - 300)

    def rate(self, prior, line, stop, now):
        """Update a 300 s EMA of smoothed count ratios, half shrunk to nominal."""
        if self.last != now:
            if self.last is not None and self.last > now:
                raise ValueError("arrival history requires chronological observations")
            expected = expected_300(prior, line, stop, now)
            ratio = (1 + self.count_300(now)) / (1 + expected)
            keep = 0.0 if self.last is None else exp(-(now - self.last) / 300)
            self.ema_ratio = keep * self.ema_ratio + (1 - keep) * ratio
            self.last = now
        return prior.required_rate(stop, line, now) * (1 + self.ema_ratio) / 2

    def __deepcopy__(self, memo):
        # Reconstructing by append would count queued riders twice.
        clone = type(self)()
        memo[id(self)] = clone
        clone.extend(deepcopy(list(self), memo))
        clone.times = list(self.times)
        clone.last, clone.ema_ratio = self.last, self.ema_ratio
        return clone

    def __reduce__(self):
        return type(self), (), (list(self), self.times, self.last, self.ema_ratio)

    def __setstate__(self, state):
        passengers, self.times, self.last, self.ema_ratio = state
        self.extend(passengers)


class Placebo:
    """Use a separate donor day with exact published line/trip/visit matching."""

    def __init__(self):
        self.draws = {}
        self.unmatched = 0
        self.trips = defaultdict(list)

    def record(self, z: Z, x: X):
        self.draws[z.line, z.trip, z.stop] = (x.x2, x.x3)
        insort(self.trips[z.line, z.stop], z.trip)

    def shuffle(self, z: Z, x: X) -> X:
        donor = self.draws.get((z.line, z.trip, z.stop))
        if donor is None:
            # No decision was emitted at this visit on the donor day. Retain
            # the nearest scheduled trip at the same line and stop, if any.
            self.unmatched += 1
            trips = self.trips[z.line, z.stop]
            i = bisect_left(trips, z.trip)
            if trips:
                k = min(trips[max(0, i - 1):i + 1], key=lambda k: abs(k - z.trip))
                donor = self.draws[z.line, k, z.stop]
            else:
                donor = (0.0, 0.0)
        return X(x.x1, *donor)


class Sensors:
    """Keep schedule data separate from the live state provided at each call."""

    def __init__(self, env):
        self.prior = env.prior
        self._loads = {}
        self._downstream_rates = {}
        self.handover = 18000 if getattr(env, 'continuation', False) else inf
        self.launches, self.stop_ids, self.travel, self.offsets = {}, {}, {}, {}
        origins = defaultdict(list)
        for lid, line in env.line_map.items():
            self.launches[lid] = tuple(float(t.launch_time) for t in line.timetables)
            self.stop_ids[lid] = tuple(s.physical_stop_id for s in line.stations)
            travel = [0.0]
            offsets = [0.0]
            for route in line.routes:
                # Frozen pooled calibration, independent of the operating day.
                travel.append(float(route.runtime_calibration["all_periods"]["median_seconds"]))
                offsets.append(offsets[-1] + travel[-1] + DWELL)
            self.travel[lid], self.offsets[lid] = travel, offsets
            for j, station in enumerate(line.stations):
                if station.waiting_passengers or station.total_passenger:
                    raise ValueError("install arrival counters immediately after reset")
                station.waiting_passengers = ArrivalQueue()
                origins[station.physical_stop_id].append((lid, j))

        # Sharing a berth alone does not establish substitutability. Require
        # at least one common reachable destination as well as a common origin.
        self.alternatives, self.targets = {}, {}
        for lid, stops in self.stop_ids.items():
            target = None
            for j in reversed(range(len(stops) - 1)):
                downstream = set(stops[j + 1:])
                options = tuple((other, k) for other, k in origins[stops[j]]
                                if other != lid and downstream.intersection(
                                    self.stop_ids[other][k + 1:]))
                if options:
                    target = j
                self.alternatives[lid, j] = options
                self.targets[lid, j] = j if target is None else target

    def restricted(self, env, key, raw, floor=0.0) -> Z:
        """Read only the schedule, clock, raw h_H inputs and trip account."""
        line, trip = key  # The one-directional v2 fleet launches IDs in order.
        stop = int(raw[IDX["station_index"]])
        b = compute_uncompressed_h_H(
            raw[IDX["forward_headway_seconds"]], raw[IDX["target_forward_headway_seconds"]],
            raw[IDX["forward_bus_present"]], raw[IDX["backward_headway_seconds"]],
            raw[IDX["target_backward_headway_seconds"]], raw[IDX["backward_bus_present"]])
        return self.from_headway(env, line, trip, stop, raw[IDX["sim_time_seconds"]], b, floor)

    def from_headway(self, env, line, trip, stop, now, b, overlay=0.0) -> Z:
        """Accept a previously computed uncompressed h_H on the same event."""
        times = self.launches[line]
        headway = (times[trip + 1] - times[trip] if trip + 1 < len(times)
                   else times[trip] - times[trip - 1])
        mask = env.resource_mask
        remaining = inf
        if mask is not None and mask.max_trip_hold_s is not None:
            remaining = max(0, floor(mask.max_trip_hold_s - mask.spent[f"{line}_{trip + 1}"]))
        offsets = self.offsets[line]
        slack = self.handover - now - (offsets[-1] - offsets[stop])
        key = line, stop, int(now // 3600)
        if key not in self._downstream_rates:
            self._downstream_rates[key] = sum(
                self.prior.required_rate(s, line, now) for s in self.stop_ids[line][stop+3:-1])
        return Z(line, trip, stop, now, times[trip], headway, b, max(b, overlay), remaining,
                 slack, self._downstream_rates[key] if self.handover < inf else 0.)

    def _speed(self, bus, line, j):
        """Blend measured speed on the last completed link with nominal speed."""
        if not j:
            return 1.0
        elapsed = max(1.0, bus._stop_start_time - bus.stop_records[j - 1][2])
        return 0.4 + 0.6 * min(1.6, max(0.4, self.travel[line][j] / elapsed))

    def _eta(self, bus, line, j, now):
        """Interpolate current AVL position with published link-time medians."""
        k = bus.last_station.station_id
        if k > j or (k == j and not bus.in_station):
            return bus.stop_records[j][2] - now
        if k == j:
            return 0.0
        offsets = self.offsets[line]
        duration = offsets[j] - offsets[k] - DWELL
        if bus.in_station:
            return duration + max(0.0, DWELL - (now - bus._stop_start_time))
        length = bus.next_station_dis + bus.last_station_dis
        return max(0.0, duration - self.travel[line][k + 1] * bus.last_station_dis / max(1, length))

    def _nominal_load(self, line, j, now, headway):
        """Prior-only occupancy with a geometric six-stop mean ride."""
        key = (line, j, int(now // 3600), headway)
        if key in self._loads:
            return self._loads[key]
        load = 0.0
        for stop in self.stop_ids[line][max(0, j - 14):j + 1]:
            load = (5 / 6) * load + headway * self.prior.required_rate(stop, line, now)
        self._loads[key] = min(CAPACITY, load)
        return self._loads[key]

    def _service(self, env, line, j, now, after, live, exclude=None):
        """Nearest available bus after a predicted arrival, including future slots."""
        best, seats = ABSENT, 0
        times = self.launches[line]
        offset = self.offsets[line][j]
        if live:
            fleet = env.line_map[line]
            for bus in fleet.active_buses:
                if bus.trip_id == exclude or len(bus.passengers) >= bus.capacity:
                    continue
                eta = self._eta(bus, line, j, now)
                if after <= eta < best:
                    best, seats = eta, bus.capacity - len(bus.passengers)
            first = fleet.next_launch
        else:
            first = 0
        k = bisect_left(times, now + after - offset, lo=first)
        if exclude is not None and k == exclude:
            k += 1
        while k < len(times):
            eta = times[k] + offset - now
            if eta >= best:
                break
            headway = times[k] - times[k - 1] if k else times[1] - times[0]
            free = CAPACITY - self._nominal_load(line, j, now, headway)
            if free >= 1:
                return eta, free
            k += 1
        return best, seats

    def _competitor(self, env, z, j, after, live):
        eta, free = ABSENT, 0
        for line, k in self.alternatives[z.line, j]:
            t, seats = self._service(env, line, k, z.now, after, live)
            if t < eta:
                eta, free = t, seats
        return eta, free

    def next_gap(self, env, key, z: Z) -> tuple[float, float]:
        """Observed ETA and plan gap at the current or next compatible stop.

        A final trip without a later planned service uses its last published
        headway. Without a usable ETA the planned gap is the forecast.
        """
        line = z.line
        target = self.targets[line, z.stop]
        offsets = self.offsets[line]
        plan = z.headway
        planned_time = z.launch + offsets[target]
        for other, j in self.alternatives[line, target]:
            slots = self.launches[other]
            threshold = planned_time - self.offsets[other][j]
            index = bisect_right(slots, threshold)
            if index < len(slots):
                plan = min(plan, slots[index] - threshold)
        eta = 0.0
        if target > z.stop:
            bus = env.line_map[line].bus_all[key[1]]
            speed = self._speed(bus, line, z.stop)
            eta = (offsets[target] - offsets[z.stop] - DWELL) / speed
        own, _ = self._service(env, line, target, z.now, eta, True, z.trip)
        other, _ = self._competitor(env, z, target, eta, True)
        best = min(own, other)
        return (best - eta if best < ABSENT else plan), plan

    def live(self, env, key, z: Z) -> X:
        line = env.line_map[z.line]
        bus = line.bus_all[key[1]]
        station = line.stations[z.stop]
        expected = expected_300(self.prior, z.line, station.physical_stop_id, z.now)
        arrivals = station.waiting_passengers.count_300(z.now)
        gap, plan = self.next_gap(env, key, z)
        return X(1 - len(bus.passengers) / bus.capacity,
                 (arrivals - expected) / sqrt(1 + expected),
                 max(-2, min(2, (gap - plan) / max(1, plan))))

    def corridor(self, env, key, z: Z, live=True) -> Corridor:
        """Build three controllable stops, truncating before the terminal.

        In restricted mode even neighboring trips and current occupancy come
        solely from published slots and the frozen prior. No bus or station
        object is accessed in that mode.
        """
        line = z.line
        times = self.launches[line]
        offsets, travel = self.offsets[line], self.travel[line]
        if live:
            fleet = env.line_map[line]
            bus = fleet.bus_all[key[1]]
            speed = self._speed(bus, line, z.stop)
            load, capacity = len(bus.passengers), bus.capacity
        else:
            speed, capacity = 1.0, CAPACITY
            load = self._nominal_load(line, z.stop, z.now, z.headway)
        stops = []
        for j in range(z.stop, min(z.stop + 3, len(offsets) - 1)):
            sid = self.stop_ids[line][j]
            leader = follower = ABSENT
            if z.trip:
                leader = (self._eta(fleet.bus_all[z.trip - 1], line, j, z.now)
                          if live else times[z.trip - 1] + offsets[j] - z.now)
            if z.trip + 1 < len(times):
                follower = (self._eta(fleet.bus_all[z.trip + 1], line, j, z.now)
                            if live and z.trip + 1 < fleet.next_launch
                            else times[z.trip + 1] + offsets[j] - z.now)
            if live:
                queue = fleet.stations[j].waiting_passengers
                rate = queue.rate(self.prior, line, sid, z.now)
                waiting = len(queue)
            else:
                rate = self.prior.required_rate(sid, line, z.now)
                age = -leader if leader < 0 else z.headway / 2
                waiting = 0.0 if j == z.stop else rate * min(z.headway, age)
            competitor, seats = self._competitor(env, z, j, 0, live)
            stops.append(Stop(0.0 if j == z.stop else travel[j] / speed,
                              rate, waiting, leader, follower, competitor, seats))
        return Corridor(load, capacity, speed, tuple(stops))
