"""Opt-in Phase 4 motion on top of the source-bound Pilot 1C event engine."""

from collections import defaultdict

from bus_h2o.network_b.fast_sim import (
    FastSimulator as LegacySimulator, _ADMIT, _ARRIVE, _DECIDE, _DOOR, _FINISH, _PASSENGER,
)
from .physics import link_delay, mechanisms


class FastSimulator(LegacySimulator):
    """Preserve the legacy path for inline single bays and split carriageways."""

    def __init__(self, manifest, can_use_cross_line=True, forecast_mode="link_one"):
        self.parking = getattr(manifest.config, "parking", False)
        self.approaching = defaultdict(dict)
        self.rear_check = set()
        self.parked_rear = set()
        self.rear_release = {}
        self.from_rear = set()
        self.red_queue = {}
        self.red_approach = set()
        self.deep_check = {}
        self.bay_depth = {}
        self.refilling = {}
        self.pending_refills = defaultdict(set)
        self.simultaneous_exit = {}
        self.deciding = False
        if forecast_mode == "link_one" and any(t.bus_id.startswith("recovery_") for t in manifest.trips):
            from .forecasts import Sensor
            forecast_mode = Sensor().factory()
        super().__init__(manifest, can_use_cross_line,
                         "link_one" if callable(forecast_mode) else forecast_mode)
        if callable(forecast_mode):
            self.tracker = forecast_mode(manifest, can_use_cross_line)

    def _schedule(self, when, event, key):
        # The inherited approach and signal paths also schedule delayed entries.
        if event == _ADMIT:
            platform = self._platform(key)
            reserved = self.pending_refills[platform]
            if key in reserved or self._full(platform):
                raise RuntimeError(f"invalid berth reservation at {platform} at {self.now}")
            reserved.add(key)
        # A parked vehicle can board a new entry on the insertion tick.
        super()._schedule(when - int(self.parking and event == _PASSENGER), event, key)

    def _full(self, platform):
        return (len(self.berths[platform]) + len(self.pending_refills[platform])
                >= self.manifest.config.berths_per_lane)

    def _travel(self, bus, index):
        cfg = self.manifest.config
        if index in (1, 2):
            self.position[bus] = index
            seconds = cfg.approach_time_s + link_delay(self.trips[bus], index)
            self._schedule(self.now + seconds, _ARRIVE, bus)
            return
        if index < 3 or cfg.independent_lanes:
            return super()._travel(bus, index)
        self.position[bus] = index
        platform = self._platform(bus)
        arrival = self.now + cfg.travel_s(index)
        if cfg.signals and 3 < index < 3 + cfg.n_trunk_stops:
            # Measured one-second discharge bins for the 10 m runout.
            phase = (self.now - cfg.signal_offset(index)) % cfg.signal_cycle_s
            if phase >= 2 * cfg.signal_cycle_s / 3 - 5:
                self.red_approach.add(bus)
                green = self.now + cfg.signal_cycle_s - phase
                arrival += green - self.now - int(phase >= cfg.signal_cycle_s - 3)
        if self.parking and bus in self.parked_rear:
            # Coordinated exit across a diverge or an occupied entry lane
            # delays the rear bus's first acceleration increment.
            previous = self.trips[bus].stops[index-1]
            if ((index == 7 and self.simultaneous_exit.get(bus) == self.now)
                    or self.refilling.get(previous) == self.now):
                arrival += 1
        if self.parking:
            self.approaching[platform][bus] = arrival + 2 * (bus in self.parked_rear)
        if cfg.berth_capacity > 1:
            if index == 3 and self.trips[bus].line in ("B_EB", "A_WB"):
                self.priority_arrivals.add((platform, arrival))
            self.rear_check.add(bus)
            depth = self.bay_depth.pop(bus, 0)
            if depth >= 2:
                self.approaching[platform][bus] += depth - 1
                # Travel from the third and fourth positions adds 3 and 4
                # ticks to a front-to-front traversal at 10 m/s.
                arrival += 1 if depth == 2 else 3
            if self.parking and cfg.berth_capacity == 4 and index == 3:
                self.deep_check[bus] = arrival
                self._schedule(arrival - 4, _ARRIVE, bus)
            else:
                self._schedule(arrival - int(bus not in self.parked_rear and bus not in self.rear), _ARRIVE, bus)
        elif cfg.signals and 3 < index < 3 + cfg.n_trunk_stops:
            self._schedule(arrival, _ARRIVE, bus)
        else:
            super()._travel(bus, index)

    def _approach(self, bus, since):
        if bus in self.deep_check:
            front = self.deep_check.pop(bus)
            stop = self._platform(bus)
            depth = len(self.berths[stop])
            if depth < 2:
                self._schedule(front - 1, _ARRIVE, bus)
                return
            # The third and fourth slots are 29 and 43.5 m upstream.
            # A simultaneous minor movement still yields at the junction.
            self.bay_depth[bus] = depth
            self.rear_check.remove(bus)
            self.parked_rear.add(bus)
            minor = self.trips[bus].line in ("A_EB", "B_WB")
            if minor and (stop, front) in self.priority_arrivals:
                self.bay_depth[bus] += 1
                self._schedule(front - 1, _ARRIVE, bus)
                return
            if depth == 2:
                self._schedule(front - 3, _ARRIVE, bus)
                return
        if bus in self.rear_check:
            stop = self._platform(bus)
            minor = self.position[bus] == 3 and self.trips[bus].line in ("A_EB", "B_WB")
            if minor and any((stop, self.now+j) in self.priority_arrivals for j in (0, 1, 2)):
                self._schedule(self.now + 1, _ARRIVE, bus)
                return
            if minor and (stop, self.now-1) in self.priority_arrivals and (
                    self.approaching[stop].get(bus, self.now) <= self.now):
                self._schedule(self.now + 1, _ARRIVE, bus)
                return
            self.rear_check.remove(bus)
            rear = self.parked_rear if self.parking else self.rear
            if not self.berths[stop]:
                # A simultaneously reinserted leader reaches the front bay
                # on this tick, after the rear-position check in heap order.
                if bus in rear and any(t == self.now for b, t in self.approaching[stop].items() if b != bus):
                    self._schedule(self.now + 1, _ARRIVE, bus)
                    return
                extra = 2 if bus in rear else 1
                if bus in rear:
                    self.from_rear.add(bus)
                rear.discard(bus)
                self._schedule(self.now + extra, _ARRIVE, bus)
                return
            rear.add(bus)
        platform = self._platform(bus)
        if self._full(platform):
            self.blocked[platform].append((bus, since))
            return
        if (self.parking and self.manifest.config.berth_capacity == 2 and since < self.now
                and bus in self.parked_rear and len(self.berths[platform]) == 1):
            # From rest behind a full pair, cover two berth spacings
            # before occupying the newly vacated front position.
            self.parked_rear.discard(bus)
            self.entering.add(platform)
            self.refilling[platform] = self.now + 7
            self._schedule(self.now + 7, _ADMIT, bus)
            return
        if platform in self.red_queue and not self.berths[platform] and platform not in self.entering:
            green, phase = self.red_queue[platform]
            # Measured release bins for a 12 m leader at a 10 m runout.
            gap = self.now - green
            clearance = 4
            if phase in (35, 57, 58) and gap <= 1 + (phase == 57):
                clearance = 3
            elif (gap == 4 and phase not in (57, 58)) or (gap == 3 and phase == 59):
                clearance = 5
            if gap < clearance:
                self.entering.add(platform)
                self._schedule(green + clearance, _ADMIT, bus)
                return
        if (bus in self.red_approach and self.position[bus] == 6 and not self.berths[platform]
                and self.now - self.last_release.get(platform, -100) in (4, 5, 6)):
            # A restart at the last light reaches the discharge platform
            # one tick closer to its leader than a rolling approach.
            if self.now - self.last_release[platform] == 4:
                self._schedule(self.now + 1, _ARRIVE, bus)
            else:
                self._admit(bus)
        elif bus in self.from_rear and not self.berths[platform]:
            self._admit(bus)
        elif (self.parking and self.manifest.config.berth_capacity == 4 and bus not in self.parked_rear
              and self.position[bus] > 3 and self.now == self.last_release.get(platform, -100) + 6):
            self._schedule(self.now + 1, _ARRIVE, bus)
        elif (bus in self.parked_rear and
                len(self.berths[self._platform(bus)]) < self.manifest.config.berths_per_lane):
            self._admit(bus)
        else:
            super()._approach(bus, since)

    def _admit(self, bus):
        # Convert the reservation into [arrival, departure) occupancy atomically.
        # All entry paths, including immediate rear entries and ledger-free
        # simulations, reach this check before the only append to berths.
        platform = self._platform(bus)
        reserved = self.pending_refills[platform]
        scheduled = bus in reserved
        if scheduled:
            reserved.remove(bus)
            if not reserved:
                self.entering.discard(platform)
        if self._full(platform):
            queue = self.blocked[platform]
            if scheduled:
                queue.appendleft((bus, self.now))
            else:
                queue.append((bus, self.now))
            return
        self.red_approach.discard(bus)
        self.from_rear.discard(bus)
        self.approaching[platform].pop(bus, None)
        super()._admit(bus)
        if reserved:
            self.entering.add(platform)

    def _eligible(self, bus):
        eligible = super()._eligible(bus)
        if not self.parking:
            return eligible
        visit = self.visits[bus]
        if self.deciding or self.now == visit.arrival or (
                self.now == visit.release and not self._reinsertion_blocked(bus)):
            return (pid for pid in eligible if self.people[pid].depart_time < self.now)
        return eligible

    def _service(self, bus, event):
        visit = self.visits[bus]
        if event == _DOOR and self.parking and self.now > visit.arrival:
            # The moving arrival exchanges first. Parked buses then update
            # in vehicle insertion order when their door clocks coincide.
            for other in list(self.berths[self._platform(bus)]):
                if other not in self.visits or other == bus:
                    continue
                peer = self.visits[other]
                if (peer.wake and peer.wake[0] == self.now and
                        (peer.arrival == self.now or self.trips[other].depart_time < self.trips[bus].depart_time)):
                    peer.wake = None
                    self._service(other, _DOOR)
        if self.parking and visit.arrival == self.now:
            self._wake(bus, self.now + 1)
        self.deciding = event == _DECIDE
        super()._service(bus, event)
        self.deciding = False
        if self.parking and event == _DECIDE and visit.release is not None:
            visit.release += 1

    def _exchange(self, bus, pid):
        super()._exchange(bus, pid)
        if pid is not None and self.parking and len(self.people[pid].eligible_lines) == 2:
            for other in self.berths[self._platform(bus)]:
                if other != bus and self.visits[other].decision is None:
                    self._wake(other, self.now + 1)
        visit = self.visits[bus]
        if self.parking and visit.release is not None:
            visit.release = max(visit.release, self.now + 4)

    def apply_hold(self, hold):
        bus = self.pending[0] if self.pending else None
        super().apply_hold(hold)
        if self.parking:
            self.visits[bus].release += 1

    def _reinsertion_blocked(self, bus):
        platform = self._platform(bus)
        if self.now < self.refilling.get(platform, -1):
            return True
        return self.parking and bus not in self.parked_rear and (
                0 < self.now - self.rear_release.get(platform, -100) < 5
                or any(0 < t - self.now <= 5 for t in self.approaching[platform].values())
                or any(self.visits[b].arrival == self.now for b in self.berths[platform]))

    def _depart(self, bus):
        if self._reinsertion_blocked(bus):
            # A moving follower prevents safe reinsertion until it brakes.
            self.visits[bus].release += 1
            self._wake(bus, self.now + 1)
            return
        cfg = self.manifest.config
        i = self.position[bus]
        if cfg.signals and 3 <= i < 6:
            # A bus stopped at the next red still obstructs the previous bay.
            phase = (self.now - cfg.signal_offset(i+1)) % cfg.signal_cycle_s
            if phase >= 35:
                self.red_queue[self._platform(bus)] = (self.now + cfg.signal_cycle_s - phase, phase)
        if bus in self.parked_rear:
            self.rear_release[self._platform(bus)] = self.now
            if self.last_release.get(self._platform(bus)) == self.now:
                self.simultaneous_exit[bus] = self.now
        super()._depart(bus)

    def _move(self, bus):
        if bus in self.parked_rear and self.position[bus] == len(self.trips[bus].stops)-1:
            self._schedule(self.now + 3, _FINISH, bus)
            self.parked_rear.remove(bus)
        else:
            super()._move(bus)

    def run(self, policy, *, ledger=True):
        result = super().run(policy)
        if ledger:
            result.update(passenger_ledger=(self.boarded, self.alighted, self.denials),
                          passenger_carrier=self.carrier)
            result["mechanisms"] = mechanisms(self.manifest, result)
            if hasattr(self.tracker, "score"):
                result["forecast_errors"] = self.tracker.score()
        return result
