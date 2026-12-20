"""Physical Route A decision contract and retrospective SUMO accounting."""

from __future__ import annotations

from collections import Counter, defaultdict
import math


def compute_uncompressed_h_H(
    forward_headway, target_forward_headway, forward_present,
    backward_headway, target_backward_headway, backward_present, max_hold=60.0,
) -> float:
    """Use physical seconds before any ratio clipping or float32 encoding."""
    forward = float(forward_headway) - float(target_forward_headway) if forward_present else 0.0
    backward = float(backward_headway) - float(target_backward_headway) if backward_present else 0.0
    if not all(map(math.isfinite, (forward, backward, max_hold))) or max_hold < 0:
        raise ValueError("invalid physical headway or hold limit")
    return min(float(max_hold), max(0.0, (backward - forward) / 2))


def backward_subreason(follower, present, decision_time, departed_trip_ids):
    if present:
        return "active"
    if follower is None:
        return "no_later_trip"
    if follower.bus_id_s in departed_trip_ids:
        return "retired_or_other"
    if follower.start_time_n > decision_time:
        return "future_scheduled_launch"
    return "due_but_unlaunched"


def vehicle_load(vehicle, bus_id):
    try:
        onboard = int(vehicle.getPersonNumber(bus_id))
        capacity = float(vehicle.getPersonCapacity(bus_id))
        if onboard < 0 or not math.isfinite(capacity) or capacity <= 0:
            raise ValueError(f"invalid load {onboard}/{capacity}")
        return onboard, capacity
    except Exception as exc:
        raise RuntimeError(f"failed passenger count or capacity for {bus_id}") from exc


class RouteAAudit:
    """One episode. ID sets and costs here never enter the controller's input."""

    def __init__(self, bridge, published_launches):
        self.log = []
        self.snapshots = {}
        self.open_visits = {}
        self.denied = Counter()
        self.missed_alightings = Counter()
        self.bus_seconds = self.peak_buses = 0
        self.waiting = set()
        self.onboard = set()
        self.wait_start = {}
        self.ride_start = {}
        self.cost = Counter()
        self.wait_seconds = Counter() if getattr(bridge, "route_a_service_v2", False) else None
        self.trip_index = {}
        self.neighbors = {}
        buses = bridge.bus_obj_dic
        self.published = (dict(published_launches) if published_launches is not None
                          else {key: obj.start_time_n for key, obj in buses.items()})
        if self.published.keys() != buses.keys():
            raise ValueError("published and operating trip IDs differ")
        lines = defaultdict(list)
        for bus in buses.values():
            lines[bus.belong_line_id_s].append(bus)
        self.ordered_buses = []
        for line, trips in sorted(lines.items()):
            trips.sort(key=lambda b: (b.start_time_n, b.bus_id_s))
            for i, bus in enumerate(trips):
                key = bus.bus_id_s
                prev = trips[i - 1] if i else None
                nxt = trips[i + 1] if i + 1 < len(trips) else None
                if prev and self.published[key] <= self.published[prev.bus_id_s]:
                    raise ValueError(f"inverted published schedule on {line}")
                self.neighbors[key] = prev, nxt
                self.trip_index[key] = i
                self.ordered_buses.append((key, bus))

    def annotate(self, event, bridge, follower):
        bus = bridge.bus_obj_dic[event.bus_id]
        event.metadata.update(
            b_x=compute_uncompressed_h_H(
                event.forward_headway, event.target_forward_headway, event.forward_bus_present,
                event.backward_headway, event.target_backward_headway, event.backward_bus_present,
            ),
            I_b_subreason=backward_subreason(
                follower, event.backward_bus_present, event.sim_time, bridge.departed_trip_ids
            ),
            final_trip=follower is None,
            trip_idx=self.trip_index[event.bus_id],
            published_launch_time=self.published[event.bus_id],
            scheduled_arrival_time=bus.arriver_timetable_d[event.stop_id],
            causal_lambda=event.eligible_arrival_rate_per_second,
        )

    def commanded(self, event, hold, duration, traci):
        meta = event.metadata
        ids = set(traci.vehicle.getPersonIDList(event.bus_id))
        if len(ids) != event.onboard_passengers:
            raise RuntimeError("onboard count drift between observation and actuation")
        row = dict(
            decision_time=event.sim_time, line_id=event.line_id, bus_id=event.bus_id,
            trip_idx=meta["trip_idx"], stop_index=event.stop_idx, stop_id=event.stop_id,
            arrival_time=meta["arrive_time"], service_completion_time=meta["service_completion_time"],
            published_launch_time=meta["published_launch_time"],
            b_h_H=meta["b_x"], commanded_hold=hold, sumo_duration=duration,
            realized_departure_time=None, realized_additional_hold=None,
            onboard_at_decision=len(ids), capacity=event.bus_capacity,
            waiting_at_decision=event.waiting_passengers, boarded_during_hold=0,
            boarded_during_hold_ids=[], capacity_denied_ids=[],
            missed_alighting_events=0, distinct_missed_alighting_passengers=0,
            missed_alighting_ids=[],
            capacity_denied_count=0, I_f=int(event.forward_bus_present),
            I_b=int(event.backward_bus_present), I_b_subreason=meta["I_b_subreason"],
            causal_lambda=meta["causal_lambda"],
            forward_headway=event.forward_headway, backward_headway=event.backward_headway,
            target_forward_headway=event.target_forward_headway,
            target_backward_headway=event.target_backward_headway,
        )
        self.log.append(row)
        self.open_visits[event.bus_id] = (row, ids)

    def departed(self, bus, stop_id, traci, onboard, missed_ids):
        """Record boarding denials and missed alightings, including uncontrolled stops."""
        bus_id = bus.bus_id_s
        load, capacity = vehicle_load(traci.vehicle, bus_id)
        if len(onboard) != load or not missed_ids <= onboard:
            raise RuntimeError(f"inconsistent departure load on {bus_id}")
        self.missed_alightings.update(missed_ids)
        denied = []
        if load >= capacity:
            for pid in self.waiting.intersection(traci.busstop.getPersonIDs(stop_id)):
                if bus.belong_line_id_s in traci.person.getStage(pid).line.split():
                    denied.append(pid)
            self.denied.update(denied)
        if bus_id not in self.open_visits:  # Isolated stop with no decision.
            return
        row, initial = self.open_visits.pop(bus_id)
        stop = traci.vehicle.getStops(bus_id, -1)[0]
        if stop.stoppingPlaceID != row["stop_id"] or stop.depart < row["decision_time"]:
            raise RuntimeError(f"invalid SUMO departure for {bus_id} at {stop_id}")
        row.update(
            realized_departure_time=stop.depart,
            realized_additional_hold=stop.depart - row["decision_time"],
            boarded_during_hold=len(onboard - initial),
            boarded_during_hold_ids=sorted(onboard - initial),
            capacity_denied_count=len(denied), capacity_denied_ids=sorted(denied),
            missed_alighting_events=len(missed_ids),
            distinct_missed_alighting_passengers=len(missed_ids),
            missed_alighting_ids=sorted(missed_ids),
        )

    def passenger_counts(self, stops, bus_ids, traci, tc):
        """Reject missing subscriptions and disagreement at any individual stop or bus."""
        waiting, onboard = set(), set()
        sources = (
            (traci.busstop.getAllSubscriptionResults(), stops, waiting,
             tc.VAR_BUS_STOP_WAITING, tc.VAR_BUS_STOP_WAITING_IDS),
            (traci.vehicle.getAllSubscriptionResults(), bus_ids, onboard,
             tc.VAR_PERSON_NUMBER, tc.LAST_STEP_PERSON_ID_LIST),
        )
        for results, keys, target, count_var, ids_var in sources:
            for key in keys:
                values = results.get(key, {})
                ids = values.get(ids_var)
                if ids is None or len(ids) != values.get(count_var) or not target.isdisjoint(ids):
                    raise RuntimeError(f"missing or inconsistent passenger subscription for {key}")
                target.update(ids)
        if not waiting.isdisjoint(onboard):
            raise RuntimeError("simultaneous waiting and riding for the same passenger")
        self.current_ids = waiting, onboard
        return len(waiting), len(onboard)

    def _transition(self, before, after, starts, weight, now):
        for pid in before - after:
            elapsed = now - starts.pop(pid)
            self.cost[pid] += weight * elapsed
            if self.wait_seconds is not None and starts is self.wait_start:
                self.wait_seconds[pid] += elapsed
        for pid in after - before:
            starts[pid] = now

    def observe(self, bridge, traci, tc, now):
        # Open/close intervals only on ID changes. Use the same clock as
        # PassengerTimeLedger and independently check its aggregate counts.
        waiting, onboard = self.current_ids
        self._transition(self.waiting, waiting, self.wait_start, 2, now)
        self._transition(self.onboard, onboard, self.ride_start, 1, now)
        self.waiting, self.onboard = waiting, onboard
        self.peak_buses = max(self.peak_buses, len(bridge.active_bus_ids))
        self.bus_seconds += len(bridge.active_bus_ids) * bridge.time_step
        if bridge.steps == bridge.max_steps:
            # Censored visits have no departure yet. Count boardings so far.
            for bus_id, (row, initial) in self.open_visits.items():
                ids = set(traci.vehicle.getPersonIDList(bus_id)) - initial
                row.update(boarded_during_hold=len(ids), boarded_during_hold_ids=sorted(ids))
        if now in bridge.snapshot_times:
            self.snapshots[int(now)] = self.snapshot(bridge, traci, tc, now)

    def fleet_metrics(self):
        return {"peak_active_vehicles": self.peak_buses, "bus_hours": self.bus_seconds / 3600}

    def snapshot(self, bridge, traci, tc, now):
        registered = set(bridge.passenger_obj_dic)
        departed = set(bridge.departed_passenger_ids)
        completed = set(bridge.completed_passenger_times)
        active = set(traci.person.getIDList())
        if (active != bridge.active_passenger_ids or completed | active != departed
                or not (self.waiting | self.onboard) <= active):
            raise RuntimeError(f"unreconciled SUMO person events at {now}")
        walking, access = set(), set()
        other = active - self.waiting - self.onboard
        for pid in other:
            # A walk between rides is a transfer. Initial access walks are
            # other_active, even when the person will later change buses.
            if traci.person.getStage(pid).type == tc.STAGE_WALKING:
                if traci.person.getStage(pid, -1).type == tc.STAGE_DRIVING:
                    walking.add(pid)
                else:
                    access.add(pid)
        groups = dict(
            completed=completed, waiting_at_stop=self.waiting, onboard_bus=self.onboard,
            transfer_walking=walking, not_yet_departed=registered - departed,
            other_active=other - walking,
        )
        counts = {k: len(v) for k, v in groups.items()}
        if set().union(*groups.values()) != registered or sum(counts.values()) != len(registered):
            raise RuntimeError(f"non-disjoint or missing passenger IDs at {now}")
        departed_ids = sorted(departed)
        costs = {pid: self.cost[pid] for pid in departed_ids}
        for starts, weight in ((self.wait_start, 2), (self.ride_start, 1)):
            for pid, t in starts.items():
                costs[pid] += weight * (now - t)
        ledger = bridge.passenger_time_ledger.snapshot()
        total = 2 * ledger.accrued_wait_seconds + ledger.accrued_in_vehicle_seconds
        if sum(costs.values()) != total:
            raise RuntimeError(f"per-ID welfare differs from aggregate ledger at {now}")
        if (bridge.departed_trip_times.keys() != bridge.departed_trip_ids
                or not bridge.completed_trip_times.keys() <= bridge.departed_trip_ids):
            raise RuntimeError(f"unreconciled SUMO trip events at {now}")
        n = len(departed)
        details = {}
        if self.wait_seconds is not None:
            wait = {pid: self.wait_seconds[pid] + now - self.wait_start.get(pid, now)
                    for pid in departed_ids}
            ride = {pid: costs[pid] - 2 * wait[pid] for pid in departed_ids}
            if (sum(wait.values()) != ledger.accrued_wait_seconds
                    or sum(ride.values()) != ledger.accrued_in_vehicle_seconds
                    or any(seconds < 0 for seconds in ride.values())):
                raise RuntimeError(f"unreconciled passenger intervals at {now}")
            residual = groups["other_active"] - access
            details = dict(
                background_vehicle_teleport_count=len(bridge.background_vehicle_teleports),
                completed_trip_times=dict(sorted(bridge.completed_trip_times.items())),
                completed_passenger_times=dict(sorted(bridge.completed_passenger_times.items())),
                wait_seconds_by_id=wait, in_vehicle_seconds_by_id=ride,
                other_active_breakdown={"access_walking": len(access), "other": len(residual)},
                access_walking_ids=sorted(access), other_ids=sorted(residual),
            )
        return {
            **ledger.to_dict(), **details, "counts": counts,
            "registered_count": len(registered), "registered_ids": sorted(registered),
            "departed_count": n, "departed_ids": departed_ids,
            "completed_count": len(completed), "unfinished_count": n - len(completed),
            **{name + "_ids": sorted(ids) for name, ids in groups.items()},
            "unfinished_ids": sorted(departed - completed),
            "departed_trip_ids": sorted(bridge.departed_trip_ids),
            "departed_trip_times": dict(sorted(bridge.departed_trip_times.items())),
            "completed_trip_ids": sorted(bridge.completed_trip_times),
            "capacity_denied_count": sum(self.denied.values()),
            "distinct_denied_passengers": len(self.denied),
            "denials_by_id": dict(sorted(self.denied.items())),
            "missed_alighting_events": sum(self.missed_alightings.values()),
            "distinct_missed_alighting_passengers": len(self.missed_alightings),
            "missed_alightings_by_id": dict(sorted(self.missed_alightings.items())),
            "completion_rate": len(completed) / n if n else None,
            "welfare_seconds_per_passenger": total / n if n else None,
            "wait_seconds_per_passenger": ledger.accrued_wait_seconds / n if n else None,
            "in_vehicle_seconds_per_passenger": ledger.accrued_in_vehicle_seconds / n if n else None,
            "passenger_seconds_by_id": costs,
            "fleet_metrics": self.fleet_metrics(),
        }
