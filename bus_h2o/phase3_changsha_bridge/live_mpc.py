"""Map native SUMO stop and vehicle observations into the Changsha MPC sensors."""
from __future__ import annotations

from types import SimpleNamespace

from bus_h2o.route_a.causal_prior import load_prior
from bus_h2o.route_a.continuation import CORE_END, frozen_tail_launches
from bus_h2o.route_a_control_screen import run_changsha_screen as screen
from bus_h2o.route_a_control_screen.features import DWELL, Sensors
from bus_h2o.route_a_control_screen.rolling_mpc import RollingMPC


class _Fleet:
    """Resolve neighbors lazily from AVL, never from a future SUMO stop."""

    def __init__(self, bridge, line, queues):
        self.bridge, self.line = bridge, line
        self.stations = [SimpleNamespace(waiting_passengers=q) for q in queues]
        self.bus_all = self

    def __getitem__(self, trip):
        import traci

        bid = f'{self.line}_{trip + 1}'
        active = bid in self.bridge.active_bus_ids
        return SimpleNamespace(
            trip_id=trip, vehicle=self.bridge.bus_obj_dic[bid],
            passengers=range(traci.vehicle.getPersonNumber(bid) if active else 0),
            capacity=traci.vehicle.getPersonCapacity(bid) if active else 50)

    @property
    def active_buses(self):
        for bid in sorted(self.bridge.active_bus_ids):
            line, trip = bid.rsplit('_', 1)
            if line == self.line:
                yield self[int(trip) - 1]

    @property
    def next_launch(self):
        return sum(bid.startswith(self.line + '_') for bid in self.bridge.departed_trip_ids)


class LiveMPC(Sensors):
    """Keep the 18k controller change and its forecast fixed even on finite runs.

    Only the live twin subscribes to arrivals or queries vehicles. The
    restricted twin's corridor is imputed by the original Sensors code.
    """

    def __init__(self, bridge, mask, plan, overlay, config):
        # A fresh lightweight view avoids sharing queues or any demand realization.
        calibration = screen.engine()
        lines = {}
        for lid, line in calibration.line_map.items():
            ids = tuple(s.physical_stop_id for s in line.stations)
            if ids != tuple(bridge.line_obj_dic[lid].stop_id_l):
                raise ValueError(f'incompatible stop sequence on {lid}')
            times = [t for line_id, _, t, _, _ in plan.rows if line_id == lid]
            times.extend(screen.tails()[lid])
            stations = [SimpleNamespace(physical_stop_id=s, waiting_passengers=[], total_passenger=[])
                        for s in ids]
            lines[lid] = SimpleNamespace(routes=line.routes, stations=stations,
                                         timetables=screen._trips(times))
        super().__init__(SimpleNamespace(prior=load_prior(continuation=True),
                                         line_map=lines, continuation=True))
        published = dict(plan.launches, **frozen_tail_launches())
        if any(published[k] != t for k, t in bridge._audit.published.items()):
            raise ValueError('published slots and MPC plan disagree')
        self.bridge, self.resource_mask = bridge, mask
        self.overlay, self.model = overlay, RollingMPC(**config)
        if self.model.live:
            self.queues = {(lid, s.physical_stop_id): s.waiting_passengers
                           for lid, line in lines.items() for s in line.stations}
            self.line_map = {lid: _Fleet(bridge, lid, [s.waiting_passengers for s in line.stations])
                             for lid, line in lines.items()}
            self._observe = bridge._audit.observe
            bridge._audit.observe = self._observe_arrivals

    def _observe_arrivals(self, bridge, api, tc, now):
        """Count observed FIFO entries, including shared stops and transfers.

        Use the preceding walk's actual destination and current ride's
        eligible lines. A same-tick boarding can bypass the waiting set.
        """
        audit = bridge._audit
        if now < CORE_END:
            waiting, riding = audit.current_ids
            entered = (waiting - audit.waiting) | (riding - audit.onboard - audit.waiting)
            for pid in entered:
                stop = api.person.getStage(pid, -1).destStop
                for line in api.person.getStage(pid).line.split():
                    self.queues[line, stop].times.append(now)
        self._observe(bridge, api, tc, now)

    def _speed(self, bus, line, j):
        if not j:
            return 1.
        stops = self.stop_ids[line]
        vehicle = bus.vehicle
        elapsed = vehicle.arriver_stop_time_d[stops[j]] - vehicle.depart_stop_time_d[stops[j - 1]]
        return .4 + .6 * min(1.6, max(.4, self.travel[line][j] / max(1., elapsed)))

    def _eta(self, bus, line, j, now):
        vehicle = bus.vehicle
        stops = self.stop_ids[line]
        arrivals, departures = vehicle.arriver_stop_time_d, vehicle.depart_stop_time_d
        # Legacy sim_obj stores observation ticks. V2 stores physical times.
        delay = 0 if self.bridge.route_a_service_v2 else 1
        if stops[j] in departures:
            return departures[stops[j]] - delay - now
        if stops[j] in arrivals:
            return 0.
        if not arrivals:
            return self.offsets[line][j]
        k = len(arrivals) - 1
        duration = self.offsets[line][j] - self.offsets[line][k] - DWELL
        if stops[k] not in departures:
            return duration + max(0., DWELL - (now + delay - arrivals[stops[k]]))
        positions = self.bridge.line_stop_distances[line]
        length = max(1., positions[stops[k+1]] - positions[stops[k]])
        fraction = min(1., max(0., (vehicle.distance_n - positions[stops[k]]) / length))
        return max(0., duration - self.travel[line][k+1] * fraction)

    def __call__(self, event):
        line, trip, stop = event.line_id, event.metadata['trip_idx'], event.stop_idx
        if (event.bus_id != f'{line}_{trip+1}' or self.stop_ids[line][stop] != event.stop_id
                or event.sim_time >= CORE_END):
            raise ValueError('unexpected MPC visit')
        z = self.from_headway(self, line, trip, stop, event.sim_time, event.metadata['b_x'],
                              self.overlay.get((line, trip, stop), 0))
        if z.remaining < 1 or self.model.handover(z):
            return self.model.act(z, None)
        if self.model.live:
            import traci
            from bus_h2o.route_a.service_v2 import eligible_waiters
            for sid in self.stop_ids[line][stop:stop+3]:
                # Update the current queue length without double-counting entries.
                self.queues[line, sid][:] = eligible_waiters(traci, sid, line)
        state = self.corridor(self if self.model.live else None, (line, trip), z, self.model.live)
        return self.model.act(z, state)
