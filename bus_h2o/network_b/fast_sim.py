"""Deterministic, forkable Network B simulation on SUMO's one-second grid."""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional, Tuple

from .baselines import checked_hold
from .manifest import NetworkBManifest, ServiceTracker, summarize


# Order simultaneous events before the door clocks. Break remaining ties by
# insertion order, including simultaneous passenger arrivals in manifest order.
_PASSENGER, _DECIDE, _FINISH, _LAUNCH, _MOVE, _REAR, _ARRIVE, _YIELD, _ADMIT, _DOOR = range(10)


@dataclass
class _Visit:
    arrival: float
    due: deque
    exchange_clock: float
    ready: float
    last_exchange: Optional[float] = None
    release: Optional[float] = None
    wake: Optional[Tuple[float, int]] = None
    decision: Optional[dict] = None

    def command(self, now, hold):
        self.release = now + math.ceil(hold)
        if self.last_exchange is not None:
            self.release = max(self.release, self.last_exchange + 3)


class FastSimulator:
    """Pause at service completion with doors open, before choosing the hold."""

    def __init__(self, manifest: NetworkBManifest, can_use_cross_line: bool = True,
                 forecast_mode: str = "launch"):
        self.manifest = manifest
        self.trips = {t.bus_id: t for t in manifest.trips}
        self.people = {p.pid: p for p in manifest.passengers}
        if len(self.people) != len(manifest.passengers) or len(self.trips) != len(manifest.trips):
            raise ValueError("Duplicate ID in Network B manifest")
        self.tracker = ServiceTracker(manifest, can_use_cross_line, forecast_mode=forecast_mode)
        self.now = 0.0
        self.events = []
        self.sequence = 0
        self.position = {}
        self.launched = {}
        self.retired = set()
        self.riders = {}
        self.visits = {}
        self.berths = defaultdict(list)
        self.priority_arrivals = set()
        self.entering = set()
        self.last_release = {}
        self.rear = set()
        self.waiting_to_move = {}
        self.blocked = defaultdict(deque)
        self.waiting = defaultdict(list)
        self.boarded = {}
        self.carrier = {}
        self.alighted = {}
        self.denials = Counter()
        self.peak = 0
        self.bus_seconds = 0.0
        self.berth_wait_seconds = 0.0
        self.stop_visits = 0
        self.pending = None
        self.log = []
        self.terminal_log = {}
        for trip in manifest.trips:
            self._schedule(trip.depart_time, _LAUNCH, trip.bus_id)
        for p in manifest.passengers:
            # SUMO inserts people after vehicle service for their departure tick.
            self._schedule(p.depart_time + 1, _PASSENGER, p.pid)

    def _copy(self, state):
        # The manifest and individual records are frozen. The two indices
        # themselves must be independent on both clone and restore.
        memo = {id(self.manifest): self.manifest}
        for key in ("trips", "people"):
            memo[id(state[key])] = state[key].copy()
        return deepcopy(state, memo)

    def clone_state(self):
        return self._copy(vars(self))

    def restore_state(self, snapshot):
        if snapshot["manifest"] is not self.manifest:
            raise ValueError("Snapshot belongs to another manifest")
        self.__dict__ = self._copy(snapshot)

    def _schedule(self, when, event, key):
        self.sequence += 1
        heapq.heappush(self.events, (when, event, self.sequence, key))

    def _wake(self, bus, when, *, physical=False):
        visit = self.visits[bus]
        if visit.wake is None or when < visit.wake[0]:
            # Observations at t see completed vehicle events through t - 1.
            check = not physical and visit.release is None and when >= visit.ready
            self._schedule(when, _DECIDE if check else _DOOR, bus)
            visit.wake = (when, self.sequence)

    def _travel(self, bus, index):
        self.position[bus] = index
        cfg = self.manifest.config
        seconds = cfg.travel_s(index, self.trips[bus].delay_s)
        # Trunk signals are just downstream of the preceding platform.
        if cfg.signals and cfg.n_approach_stops < index < cfg.n_approach_stops + cfg.n_trunk_stops:
            phase = (self.now + 2) % cfg.signal_cycle_s
            if phase >= 2 * cfg.signal_cycle_s / 3:
                seconds += cfg.signal_cycle_s - phase
        if cfg.independent_lanes and index >= cfg.n_approach_stops:
            # At 10 m/s the rear position is reached one tick earlier
            # from the front berth. Rear to rear keeps the full spacing.
            self._schedule(self.now + seconds - int(bus not in self.rear), _REAR, bus)
        elif cfg.native_merge_priority and cfg.berth_capacity == 1 and index == cfg.n_approach_stops:
            # netconvert marks these two incoming movements as major (M).
            # Register a crossing only after the bus has actually departed.
            if self.trips[bus].line in ("B_EB", "A_WB"):
                self.priority_arrivals.add((self._platform(bus), self.now + seconds))
                self._schedule(self.now + seconds, _ARRIVE, bus)
            else:
                self._schedule(self.now + seconds, _YIELD, bus)
        else:
            self._schedule(self.now + seconds, _ARRIVE, bus)

    def _stop(self, bus):
        return self.trips[bus].stops[self.position[bus]]

    def _platform(self, bus):
        return self.manifest.config.platform_id(self.trips[bus].line, self._stop(bus))

    def _approach(self, bus, since):
        """Enter a cleared berth on the native one-second motion grid."""
        stop = self._platform(bus)
        cfg = self.manifest.config
        if stop in self.entering or len(self.berths[stop]) >= cfg.berths_per_lane:
            self.blocked[stop].append((bus, since))
            return
        delay = 0
        if cfg.berths_per_lane <= 2 and stop in self.last_release and bus not in self.rear:
            # With a 12 m leader and 2.5 m standstill gap the queued bus
            # accelerates and brakes over 14.5 m before it can start service.
            # SUMO 1.25.0, 2.5 m/s², 10 m/s: 5 s from rest. Moving arrivals
            # inside the braking interval clear at 6 or 7 s depending on
            # the link's free-flow clock (54 s at the merge, 53 s beyond).
            gap = self.now - self.last_release[stop]
            if gap <= 3:
                delay = 5 - gap
            elif gap < 6:
                delay = 6 - gap
            elif gap == 6 and self.position[bus] > cfg.n_approach_stops:
                delay = 1
        self.berth_wait_seconds += self.now + delay - since
        if delay:
            self.entering.add(stop)
            self._schedule(self.now + delay, _ADMIT, bus)
        else:
            self._admit(bus)

    def _admit(self, bus):
        stop = self._stop(bus)
        platform = self._platform(bus)
        self.entering.discard(platform)
        self.berths[platform].append(bus)
        self.tracker.arrive(self.trips[bus], self.position[bus], self.now, len(self.riders[bus]))
        due = deque(pid for pid in self.riders[bus] if self.people[pid].dest_stop == stop)
        self.visits[bus] = _Visit(self.now, due, self.now, self.now + 4)
        self._wake(bus, self.now)

    def _eligible(self, bus):
        # A single physical FIFO gives both captive and flexible passengers
        # their original priority. Boarding instantly removes all eligibility.
        line = self.trips[bus].line
        return (pid for pid in self.waiting[self._stop(bus)]
                if line in self.people[pid].eligible_lines)

    def _exchange(self, bus, pid):
        visit = self.visits[bus]
        if pid is None:
            leaving = visit.due.popleft()
            self.riders[bus].remove(leaving)
            self.alighted[leaving] = self.now
        else:
            self.waiting[self._stop(bus)].remove(pid)
            self.riders[bus].append(pid)
            self.boarded[pid] = self.now
            self.carrier[pid] = bus
        # One serial clock for both directions of flow. A SUMO step can
        # start work due in the next second (offsets 0, 2, 4, 7, 9, ...).
        # Preserve fractional work until a whole idle step has elapsed.
        if self.now >= visit.exchange_clock + 1:
            visit.exchange_clock = self.now
        visit.exchange_clock += 2.5
        visit.last_exchange = self.now
        if visit.release is not None:
            visit.release = max(visit.release, self.now + 3)
        self._wake(bus, self.now + 1)

    def _service(self, bus, event):
        visit = self.visits[bus]
        trip = self.trips[bus]
        index = self.position[bus]
        load = len(self.riders[bus])
        pid = next(self._eligible(bus), None) if load < self.manifest.config.bus_capacity else None
        # Only the arrival cohort is mandatory. With concurrent berths, a
        # flexible rider already served elsewhere drops out of this set.
        mandatory = visit.due or (pid is not None and self.people[pid].depart_time <= visit.arrival)
        if event == _DECIDE:
            if not mandatory and index < len(trip.stops) - 1:
                obs = self.tracker.observe(trip, index, self.now, load, sum(1 for _ in self._eligible(bus)))
                self.pending = (bus, obs)
                return
            if not mandatory:
                visit.command(self.now, 0)
                visit.decision = dict(bus_id=bus, stop_id=trip.stops[index], stop_index=index,
                                      arrival_time=visit.arrival, decision_time=self.now, hold=0.0)
                self.terminal_log[bus] = visit.decision
            self._wake(bus, self.now, physical=True)
            return

        available = math.inf
        if pid is not None or visit.due:
            available = math.ceil(visit.exchange_clock - 1)
            if self.now >= available:
                # Native boarding has priority whenever there is a free seat.
                self._exchange(bus, pid)
                return
        if visit.release is not None and self.now >= visit.release:
            self._depart(bus)
            return
        deadline = visit.release if visit.release is not None else max(visit.ready, self.now + 1)
        self._wake(bus, available if mandatory else min(available, deadline))

    def _depart(self, bus):
        trip = self.trips[bus]
        index = self.position[bus]
        stop = trip.stops[index]
        terminal = index == len(trip.stops) - 1
        visit = self.visits[bus]
        if visit.due or (terminal and self.riders[bus]):
            raise RuntimeError(f"Unserved exit at {stop} on {bus}")
        if visit.last_exchange is not None and self.now < visit.last_exchange + 3:
            raise RuntimeError(f"Unfinished exchange at {stop} on {bus}")
        if len(self.riders[bus]) == self.manifest.config.bus_capacity:
            self.denials.update(self._eligible(bus))
        visit.decision.update(departure_time=self.now, last_exchange=visit.last_exchange)
        self.stop_visits += 1
        self.tracker.depart(trip, index, self.now, len(self.riders[bus]))
        del self.visits[bus]
        platform = self._platform(bus)
        self.berths[platform].remove(bus)
        previous = self.last_release.get(platform)
        self.last_release[platform] = self.now
        if self.blocked[platform]:
            following, since = self.blocked[platform].popleft()
            self._approach(following, since)
        # Native end-of-service and physical departure can differ in an
        # inline pair. A rear bus can close first but cannot pass its leader.
        if bus in self.waiting_to_move:
            self._schedule(self.now + 1, _MOVE, self.waiting_to_move.pop(bus))
        if bus in self.rear and self.berths[platform]:
            self.waiting_to_move[self.berths[platform][0]] = bus
        elif bus in self.rear and previous == self.now:
            self._schedule(self.now + 1, _MOVE, bus)
        else:
            self._move(bus)

    def _move(self, bus):
        index = self.position[bus]
        if index == len(self.trips[bus].stops) - 1:
            self._schedule(self.now + (3 if bus in self.rear else 2), _FINISH, bus)
            self.rear.discard(bus)
        else:
            self._travel(bus, index + 1)

    def next_decision(self):
        """Return the pending observation, or None after draining to the horizon."""
        end = self.manifest.config.horizon_s
        while self.pending is None:
            # SUMO's last step ends at 'end' and emits events stamped end - 1.
            # A vehicle retiring at 'end' is still active at the drain check.
            if not self.events or self.events[0][0] >= end:
                self.now = end
                if self.retired != self.trips.keys() or self.launched or self.riders or self.visits:
                    raise RuntimeError("service did not drain by the configured horizon "
                                       f"({len(self.retired)}/{len(self.trips)} retired, "
                                       f"{sum(map(len, self.riders.values()))} onboard)")
                return None
            self.now, event, sequence, key = heapq.heappop(self.events)
            if event == _PASSENGER:
                person = self.people[key]
                self.waiting[person.origin_stop].append(key)
                platform = self.manifest.config.platform_id(person.eligible_lines[0], person.origin_stop)
                for bus in self.berths[platform]:
                    if self.trips[bus].line in person.eligible_lines:
                        self._wake(bus, self.now)
            elif event == _LAUNCH:
                self.launched[key] = self.now
                self.peak = max(self.peak, len(self.launched))
                self.riders[key] = []
                self.tracker.launch(self.trips[key], self.now)
                self._travel(key, 0)
            elif event == _MOVE:
                self._move(key)
            elif event == _REAR:
                if self.berths[self._platform(key)]:
                    self.rear.add(key)
                    self._approach(key, self.now)
                else:
                    extra = 2 if key in self.rear else 1
                    self.rear.discard(key)
                    self._schedule(self.now + extra, _ARRIVE, key)
            elif event == _ARRIVE:
                self._approach(key, self.now)
            elif event == _YIELD:
                # At a shared junction SUMO 1.25 gives the major movement
                # priority on ties and when the minor bus leads by one tick.
                # _ARRIVE precedes _YIELD on the tie, then normal berth
                # clearance determines when service can actually start.
                if (self._platform(key), self.now + 1) in self.priority_arrivals:
                    self.berth_wait_seconds += 1
                    self._schedule(self.now + 1, _YIELD, key)
                else:
                    self._approach(key, self.now)
            elif event == _ADMIT:
                self._admit(key)
            elif event in (_DOOR, _DECIDE):
                # Earlier arrivals can supersede scheduled wake-ups.
                if key in self.visits and self.visits[key].wake == (self.now, sequence):
                    self.visits[key].wake = None
                    self._service(key, event)
            elif event == _FINISH:
                self.bus_seconds += self.now - self.launched.pop(key)
                self.retired.add(key)
                del self.riders[key]
                del self.position[key]
        return dict(self.pending[1])

    def apply_hold(self, hold):
        if self.pending is None:
            raise RuntimeError("No pending decision")
        bus, obs = self.pending
        hold = checked_hold(hold)
        visit = self.visits[bus]
        visit.decision = dict(obs, hold=hold, arrival_time=visit.arrival, decision_time=self.now)
        self.log.append(visit.decision)
        self.pending = None
        visit.command(self.now, hold)
        self._wake(bus, self.now)

    def _reconcile(self):
        waiting = [pid for queue in self.waiting.values() for pid in queue]
        riding = [pid for riders in self.riders.values() for pid in riders]
        future = [pid for _, event, _, pid in self.events if event == _PASSENGER]
        partition = waiting + riding + list(self.alighted) + future
        if (len(partition) != len(self.people) or set(partition) != self.people.keys()
                or set(riding).union(self.alighted) != self.boarded.keys()):
            raise RuntimeError("Inconsistent passenger IDs after simulation")

    def run(self, policy):
        """Continue from any prefix, including a pending decision."""
        while True:
            obs = self.next_decision()
            if obs is None:
                break
            self.apply_hold(policy(obs))
        self._reconcile()
        result = summarize(self.manifest, self.boarded, self.alighted, self.denials,
                           self.peak, self.bus_seconds, 0, 0)
        result.update(log=self.log, terminal_log=self.terminal_log, stop_visits=self.stop_visits,
                      berth_wait_seconds=self.berth_wait_seconds, passenger_ids_reconciled=len(self.people))
        return result


def run_fast(manifest, policy, *, can_use_cross_line=True, forecast_mode: str = "launch"):
    return FastSimulator(manifest, can_use_cross_line, forecast_mode=forecast_mode).run(policy)
