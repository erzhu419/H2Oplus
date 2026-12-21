"""Live Changsha accounting bridge on a fixed policy and demand design.

Run as a module with LIBSUMO_AS_TRACI=1 and PYTHONDONTWRITEBYTECODE=1.
Temporary scenarios and resumable private checkpoints stay out of the report.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import as_completed
from decimal import Decimal
import gc
import inspect
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a.causal_prior import _digest, load_prior
from bus_h2o.route_a.continuation import (
    CORE_END, DEADLINE, DRAIN_END, cohort_accounting, continuation_fleet, prepared_scenario,
)
from bus_h2o.route_a.fleet_blocks import CausalResourceMask
from bus_h2o.sumo_provenance import load_validated_scenario

OUTPUT = Path(__file__).parent / "diagnostics" / "bridge"
BLOCK = 9101
F = "F_closed_v2"
SCHEDULE = "A6_schedule_earliness"
BASELINES = (*pilot.CORE_ARMS[:3], F, SCHEDULE)
TWINS = ("L0_MPC_cap180", "L_MPC_cap180")
ARMS = BASELINES + TWINS
LEGACY, V2, TAIL = "legacy", "v2", "continued"
MODES = LEGACY, V2, TAIL
DEFAULT_CACHE = OUTPUT.parent.parent / ".cache" / "bridge"


def completed_legs(passengers):
    """Match offline-sumo/env/sumo_env/rl_bridge.py::get_passenger_stats.

    Legacy object records can close before an actual exit. Keep this metric
    separate from the SUMO stop and vehicle subscription ledger.
    """
    records = []
    for pid, passenger in passengers.items():
        for leg in passenger.travel_data_l:
            if len(leg) < 6:
                continue
            try:
                board, exit_time, wait, travel = map(float, leg[1:5])
            except (TypeError, ValueError):
                continue
            if wait >= 0 and travel >= 0:
                records.append((pid, wait, max(0., exit_time - board)))
    n = len(records)
    if not n:
        raise ValueError("native passenger records are missing")
    w = math.fsum(r[1] for r in records)
    v = math.fsum(r[2] for r in records)
    return dict(n_completed_legs=n, n_completed_persons=len({r[0] for r in records}),
                W=w/n, V=v/n, W_plus_V=(w+v)/n, two_W_plus_V=(2*w+v)/n,
                legs_sha256=_digest(sorted(records)))


class LegacyObserver:
    """Read two independent leg clocks from a single strict legacy trajectory.

    Reproduce the sibling's active-person polling without mutating SUMO's
    controller-side passenger objects. Also resolve every interval from
    subscriptions for a high-coverage check against the full system ledger.
    """

    def __init__(self):
        self.state = {}
        self.sampled = defaultdict(lambda: SimpleNamespace(travel_data_l=[]))
        self.all_legs = defaultdict(lambda: SimpleNamespace(travel_data_l=[]))
        self.waiting, self.riding = set(), set()
        self.arrivals, self.boards, self.wait = {}, {}, defaultdict(float)

    def sample(self, api, active, t):
        # offline-sumo/env/sumo_env/sim_obj/passenger.py::passenger_run
        # uses three consecutive tests. A sample can cross two states.
        for pid in active:
            arrival, board = self.state.get(pid, (None, None))
            if arrival is None and not api.person.getLaneID(pid):
                arrival = t
            if arrival is not None and board is None and api.person.getVehicle(pid):
                board = t
            if board is not None and not api.person.getLaneID(pid):
                self.sampled[pid].travel_data_l.append(
                    (arrival, board, t, board-arrival, t-arrival, None))
                arrival, board = t, None
            self.state[pid] = arrival, board

    def tick(self, api, bridge):
        t = bridge.current_time
        # Sibling steps observe 0, 10, ..., H-10 before advancing SUMO.
        if t % 10 == 0 and t < bridge.max_steps:
            self.sample(api, bridge.active_passenger_ids, t)
        waiting, riding = bridge._audit.waiting, bridge._audit.onboard
        for pid in self.riding - riding:
            board, wait = self.boards.pop(pid), self.wait.pop(pid, 0.)
            self.all_legs[pid].travel_data_l.append((board-wait, board, t, wait, t-board+wait, None))
        for pid in self.waiting - waiting:
            self.wait[pid] += t - self.arrivals.pop(pid)
        for pid in waiting - self.waiting:
            self.arrivals[pid] = t
        for pid in riding - self.riding:
            self.boards[pid] = t
        self.waiting, self.riding = waiting, riding

    def finish(self, bridge, final):
        h = final["time_seconds"]
        raw = bridge.passenger_obj_dic
        wrong = sum(1 for pid, p in raw.items() if p.travel_data_l and p.travel_data_l[0][0] == 0
                    and bridge.departed_passenger_times[pid] > 0)
        full = completed_legs(self.all_legs)
        n = full["n_completed_legs"]
        w = n*full["W"] + sum(self.wait.values()) + sum(h-t for t in self.arrivals.values())
        v = n*full["V"] + sum(h-t for t in self.boards.values())
        if (abs(w-final["accrued_wait_seconds"]) > 1e-6
                or abs(v-final["accrued_in_vehicle_seconds"]) > 1e-6):
            raise ValueError("leg clock differs from full passenger ledger")
        return dict(legacy_legs=completed_legs(self.sampled), subscription_legs=full,
                    invalid_object_diagnostic=dict(zero_arrival_origin_count=wrong,
                                                   raw_legacy_object=completed_legs(raw)))


def _score(snapshot, core_ids):
    core_ids = set(core_ids)
    costs = snapshot["passenger_seconds_by_id"]
    if not core_ids <= costs.keys():
        raise ValueError("unmatched core departures")
    n = len(core_ids)
    completed = core_ids.intersection(snapshot["completed_ids"])
    total = sum(costs[i] for i in core_ids)
    if core_ids == costs.keys():
        w = snapshot["accrued_wait_seconds"]
        v = snapshot["accrued_in_vehicle_seconds"]
    else:
        w = sum(snapshot["wait_seconds_by_id"][i] for i in core_ids)
        v = sum(snapshot["in_vehicle_seconds_by_id"][i] for i in core_ids)
    if 2*w + v != total:
        raise ValueError("person and system cost disagree")
    return dict(N=n, completed=len(completed), unfinished=n-len(completed),
                unfinished_rate=(n-len(completed))/n, R=len(completed)/n,
                W=w/n, V=v/n, Y=total/n, completed_only_Y=sum(costs[i] for i in completed)/len(completed),
                completed_ids_sha256=_digest(sorted(completed)), core_costs_sha256=_digest(
                    {i: costs[i] for i in core_ids}))


def _mpc_adapter(bridge, mask, arm, result, schedule="s_0"):
    from .changsha_cap180_refit import fitted
    from .live_mpc import LiveMPC
    plan, _, overlay, configs = fitted(schedule)
    config = configs[arm.split("_cap")[0]]
    result.update(table_sha256=overlay.sha256, mpc_config=config)
    return LiveMPC(bridge, mask, plan, overlay, config)


def _run(job, *, sentinel_plan=None):
    """Run one native episode. Legacy steps 0 and 1 share this single run."""
    folder, demand, arm, mode = job
    sys.dont_write_bytecode = True
    online = pilot.configure_runtime()
    pilot._verify_host_schedule(online)
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge
    from bus_h2o.route_a_control_screen.run_b9101_fast_counterpart import _table
    from bus_h2o.route_a_control_screen.run_changsha_screen import remaining_hold
    import traci

    class LegacyGuard(SumoRLBridge):
        """Extend the v2 road-teleport failure rule to the inherited simulator."""

        def _advance_one_step(self):
            super()._advance_one_step()
            for bid in traci.simulation.getStartingTeleportIDList():
                if bid in self.bus_obj_dic:
                    raise RuntimeError(f"SUMO bus teleport at {self.current_time}: {bid}")
            self.observer.tick(traci, self)
            if self.steps % 3000 == 0:
                print("Legacy", demand, arm, self.steps, "sampled people",
                      len(self.observer.sampled), flush=True)

    _, manifest = load_validated_scenario(folder / "manifest.json")
    if (manifest["selection_seed"], manifest["demand_scale"],
            manifest["depart_jitter_seconds"]) != (pilot.BLOCKS[BLOCK], demand, 120):
        raise ValueError("scenario seed, demand or jitter changed")
    v2 = mode != LEGACY
    tail = mode == TAIL
    horizon = DRAIN_END if tail else DEADLINE
    table = _table() if arm == F else None
    timetable = None
    if sentinel_plan is not None:
        from .changsha_cap180_refit import FIT_DIR
        from bus_h2o.route_a_control_screen import run_changsha_screen as screen
        if not tail or sentinel_plan not in ("s_0", "s_star") or arm not in (*TWINS, F, screen.A0):
            raise ValueError("unexpected cap sentinel")
        if sentinel_plan == "s_star":
            timetable = screen.selected_plan(FIT_DIR).launches
        if arm == F:
            table = screen.unpack(json.loads((FIT_DIR / "F_closed_v2.json").read_bytes())[sentinel_plan])
    mask = CausalResourceMask(180 if arm in TWINS or sentinel_plan is not None else None)
    print("Starting", demand, arm, mode, flush=True)
    with prepared_scenario(folder, online_control=online, continuation=tail,
                           timetable_launches=timetable) as scenario:
        core = {k: t for k, t in scenario.departures.items() if t < CORE_END}
        result = dict(mode=mode, arm=arm, demand=demand, horizon_s=horizon,
                      core_departures_sha256=_digest(core), manifest=scenario.metadata,
                      table_sha256=table.sha256 if table else None, max_trip_hold_s=mask.max_trip_hold_s)
        bridge_type = SumoRLBridge if v2 else LegacyGuard
        bridge = bridge_type(
            root_dir=str(scenario.root_dir), sumo_cfg=str(scenario.config_path),
            passenger_obj_xml=str(scenario.passenger_obj_xml), seed=BLOCK,
            max_steps=horizon, route_a_strict=True, route_a_service_v2=v2,
            snapshot_times=(DEADLINE, DRAIN_END) if tail else (DEADLINE,),
            published_launches=scenario.published_launches,
            causal_arrival_rate_prior=load_prior(continuation=tail) if v2 else None,
            resource_mask=mask if v2 else None,
        )
        if not v2:
            bridge.observer = LegacyObserver()
            # The two v2 SUMO switches are independent of door mechanics.
            # Match them before Step 0 to isolate the service intervention.
            bridge._diagnostics = ["--route-steps", "1", "--time-to-teleport.ride", "-1",
                                   "--no-warnings", "--log", "/dev/null"]
        try:
            bridge.reset()
            if arm in TWINS:
                mpc = _mpc_adapter(bridge, mask, arm, result, sentinel_plan or "s_0")
            while not bridge.done:
                events, _, _ = bridge.fetch_events()
                for event in events:
                    baseline = event.metadata["b_x"]
                    if event.stop_id == bridge.line_obj_dic[event.line_id].stop_id_l[-1]:
                        # Legacy emits terminal decisions. v2 disallows them.
                        hold = 0.
                    elif event.sim_time >= CORE_END:
                        hold = min(baseline, remaining_hold(mask, event.bus_id))
                    elif arm in TWINS:
                        hold = mpc(event)
                    elif arm == SCHEDULE and not v2:
                        # Legacy sim_obj stamps the observation tick, one second
                        # later than physical arrival. Use the same clock as v2.
                        arrival = event.metadata["arrive_time"] - 1
                        hold = min(60., max(0., event.metadata["scheduled_arrival_time"] - arrival))
                    else:
                        hold = pilot.choose_hold(pilot.CORE_ARMS[3] if arm == F else arm,
                                                 event, table=table)
                        if sentinel_plan is not None:
                            hold = min(hold, remaining_hold(mask, event.bus_id))
                    if not v2:
                        hold = mask.project(event.bus_id, hold, baseline, now=event.sim_time)
                    bridge.apply_action(event, hold)
            final = bridge.snapshots[horizon]
            if set(final["departed_ids"]) != scenario.departures.keys():
                raise ValueError("registered riders differ from departures")
            trips = set(scenario.published_launches)
            if trips != set(final["completed_trip_ids"]) or trips != set(final["departed_trip_ids"]):
                raise ValueError("missing scheduled trips")
            if v2:
                audit = bridge.audit_bus_service_semantics(
                    require_all_departed_trips_completed=True, expected_trip_ids=trips)
                if not audit["passed"] or final["missed_alighting_events"]:
                    raise ValueError("v2 service did not reconcile")
            if mask.max_trip_hold_s is not None and max(mask.spent.values()) > mask.max_trip_hold_s:
                raise ValueError("cap exceeded")
            if mask.projection_count:
                raise ValueError("controller submitted an infeasible action")
            if arm in TWINS:
                result["mpc_stats"] = mpc.model.stats()
                if mpc.model.fallbacks:
                    raise RuntimeError("MPC fallback invalidates the fixed-controller comparison")
            result.update(status="ok", score=_score(final, core.keys()), trips=len(trips),
                          decision_count=len(mask.log), max_trip_spent_s=max(mask.spent.values()),
                          actions_sha256=_digest([(r["bus_id"], r["decision_time"], r["projected_hold"])
                                                  for r in mask.log]),
                          missed_alightings=final["missed_alighting_events"],
                          distinct_missed=final["distinct_missed_alighting_passengers"])
            if not v2:
                result.update(**bridge.observer.finish(bridge, final),
                              completed_costs={i: final["passenger_seconds_by_id"][i]
                                               for i in final["completed_ids"]})
            if tail:
                fleet = continuation_fleet(final, trips)
                cohorts = cohort_accounting(scenario.departures, final, bridge.snapshots[DEADLINE])
                if result["score"]["Y"] != cohorts["core"]["Y"]:
                    raise ValueError("continued cost mismatch")
                result.update(background=cohorts["background"], continued_at_24k=cohorts["core"]["Y_24000"],
                              cohorts=cohorts, fleet_blocks=fleet, departures_sha256=_digest(scenario.departures),
                              departed_trip_times=final["departed_trip_times"],
                              completed_trip_times=final["completed_trip_times"],
                              quantized_hold=sum(mask.spent.values()), projection_count=mask.projection_count)
        except RuntimeError as exc:
            if not str(exc).startswith("SUMO bus teleport at "):
                raise
            result.update(status="failed", failure=str(exc), failed_observation_s=bridge.current_time)
        finally:
            bridge.shutdown()
    print("Finished", demand, arm, mode, result["status"], flush=True)
    return result


def decompose(step0, step1, step2, step3):
    """Telescope the four scores, preserving any failed step as undefined."""
    steps = [step0, step1, step2, step3]
    if any(v is not None and not math.isfinite(v) for v in steps):
        raise ValueError("invalid bridge value")
    result = {f"step{i}": v for i, v in enumerate(steps)}
    names = ("delta_metric", "delta_service", "delta_continuation")
    for name, old, new in zip(names, steps, steps[1:]):
        result[name] = None if old is None or new is None else new - old
    # Each finite binary64 endpoint has an exact power-of-two denominator.
    # Compare integer numerators so cancellation in a small paired contrast
    # cannot turn the identity into a tolerance-based numerical test.
    denominator = max((v.as_integer_ratio()[1] for v in steps if v is not None), default=1)
    numerators = {}
    display = {}
    for i, value in enumerate(steps):
        if value is not None:
            n, d = value.as_integer_ratio()
            numerators[f"step{i}"] = n * (denominator // d)
            display[f"step{i}"] = format(value, ".2f")
    for i, name in enumerate(names):
        if result[name] is not None:
            before, after = f"step{i}", f"step{i+1}"
            numerators[name] = numerators[after] - numerators[before]
            if numerators[name] / denominator != result[name]:
                raise ValueError(f"inexact bridge difference for {name}")
            display[name] = format(Decimal(display[after]) - Decimal(display[before]), "+.2f")
    result.update(exact_denominator=denominator, exact_numerators=numerators, display=display)
    if None not in steps:
        if numerators["step0"] + sum(numerators[k] for k in names) != numerators["step3"]:
            raise ValueError("bridge terms do not reconcile")
        result["roundoff_s"] = math.fsum([step0] + [result[k] for k in names]) - step3
    return result


def _difference(first, second):
    return [second[0] - first[1], second[1] - first[0]]


def _bridge_path(episodes):
    """Keep the point-valued bridge and interval evidence distinct."""
    legacy, finite, continued = episodes
    base = legacy.get("legacy_legs", {}).get("W_plus_V")
    values = [base] + [e.get("score", {}).get("Y") for e in episodes]
    result = decompose(*values)
    if legacy["status"] == "ok":
        full = legacy.get("subscription_legs", legacy["legacy_legs"])
        result["all_completed_leg_path"] = decompose(full["W_plus_V"], *values[1:])
        wtd = full["two_W_plus_V"]
        complete = legacy["score"]["completed_only_Y"]
        result["metric_components"] = dict(
            completed_leg_clock_and_coverage=full["W_plus_V"] - base,
            wait_weight_at_completed_leg_level=wtd - full["W_plus_V"],
            to_completed_journeys_on_subscription_ledger=complete - wtd,
            include_unfinished_journeys=values[1] - complete,
        )
        if abs(math.fsum(result["metric_components"].values()) - result["delta_metric"]) > 1e-9:
            raise ValueError("metric components do not reconcile")
    if continued["status"] == "ok" and finite["status"] == "ok":
        interim = continued["continued_at_24k"]
        result["continuation_components"] = dict(
            tail_operations_by_24k=interim - values[2], additional_accrual_to_28k8=values[3] - interim)
    if any(e["status"] != "ok" for e in episodes):
        intervals = [[v, v] if v is not None else e["envelope"]["Y"]
                     for v, e in zip(values[1:], episodes)]
        result["bounds"] = dict(step1=intervals[0], step2=intervals[1], step3=intervals[2],
                                delta_service=_difference(*intervals[:2]),
                                delta_continuation=_difference(*intervals[1:]))
    return result


def _matched(reference, candidate):
    """Two completed-only contrasts with different units and denominators."""
    original, alternative = reference[LEGACY], candidate[LEGACY]
    if original["status"] != "ok" or alternative["status"] != "ok":
        return None
    if original["core_departures_sha256"] != alternative["core_departures_sha256"]:
        raise ValueError("legacy trajectories had different registered entrants")
    left, right = original["completed_costs"], alternative["completed_costs"]
    both = left.keys() & right.keys()
    cost = sum(right[i] - left[i] for i in both)
    if not both:
        raise ValueError("no shared completed journeys")
    ref, cand = reference["path"], candidate["path"]
    steps = []
    for i in range(4):
        a, b = ref[f"step{i}"], cand[f"step{i}"]
        steps.append(None if a is None or b is None else b-a)
    result = dict(reference=original["arm"], candidate=alternative["arm"], both_complete=len(both),
                  both_complete_ids_sha256=_digest(sorted(both)),
                  both_complete_delta_per_completer=cost/len(both),
                  both_complete_contribution_per_entrant=cost/original["score"]["N"],
                  completed_leg_path=decompose(*steps),
                  both_complete_path=decompose(cost/len(both), *steps[1:]))
    result["all_completed_leg_path"] = decompose(
        cand["all_completed_leg_path"]["step0"] - ref["all_completed_leg_path"]["step0"], *steps[1:])
    if "bounds" in ref or "bounds" in cand:
        def interval(path, name):
            return path["bounds"][name] if "bounds" in path else [path[name]] * 2
        result["bounds"] = {
            k: _difference(interval(ref, k), interval(cand, k))
            for k in ("step1", "step2", "step3", "delta_service", "delta_continuation")
        }
    return result



def _schedule():
    """Recover the inherited schedule rule's exact per-stop reference times."""
    import xml.etree.ElementTree as ET
    from bus_h2o.route_a.continuation import published_lines
    online = pilot.resolve_sumo_root() / "online_control"
    pilot._verify_host_schedule(online)
    slots = {}
    for line in ET.parse(online / "initialize_obj/save_obj_line.add.xml").iter("line_obj"):
        lid = line.get("line_id_s")
        by_stop = line.find("edge_between_stop")
        speeds = line.find("edge_average_speed")
        lengths = line.find("edge_length")
        for trip, (t, _) in enumerate(published_lines()[lid]):
            hour = int(t // 3600)
            for stop, sid in enumerate(line.get("stop_id_l").split()):
                for edge in by_stop.get("s_" + sid).split():
                    t += float(lengths.get(edge)) / (float(speeds.get(edge).split()[hour]) * .8)
                slots[lid, trip, stop] = t
    return slots


def _legacy_bus():
    """Use Pilot 1B doors on the v2 scheduler without changing link travel.

    The original aligned environment also varies motion, demand RNG and
    observation clocks. Only the inherited dwell prediction, exchange,
    departure and terminal ride handling are switched here.
    """
    from sim_core.bus import Bus

    class LegacyDoors(Bus):
        def _open_doors(self, station, now):
            self._initial_eligible_waiters = ()
            self.route_a_service_v2 = False
            super()._open_doors(station, now)
            self.route_a_service_v2 = True

        def _finish_mandatory_service(self, now):
            if now >= self._base_completion:
                self._base_completion = now
                self.service_completion_history[self.last_station.station_name].append(now)
                self.decision_pending = True

        def _process_dwelling(self, current_time):
            self.route_a_service_v2 = False
            super()._process_dwelling(current_time)
            self.route_a_service_v2 = True

        def arrive_station(self, current_time, bus_all, debug):
            self.route_a_service_v2 = False
            super().arrive_station(current_time, bus_all, debug)
            self.route_a_service_v2 = True

    return LegacyDoors


def _fast_legs(env):
    records = defaultdict(lambda: SimpleNamespace(travel_data_l=[]))
    for line in env.line_map.values():
        for p in line.last_episode_passengers:
            if p.arrive_time is not None:
                t = math.ceil(p.appear_time - 1e-9)
                records[p.journey_id].travel_data_l.append(
                    [t, p.boarding_time, p.arrive_time, p.boarding_time-t, p.arrive_time-t, line.line_id])
    return completed_legs(records)


def fast_episode(job):
    """Separate calibrated sensitivity including controllers that failed natively."""
    from unittest.mock import patch
    from bus_h2o.route_a.continuation import fast_snapshot
    from bus_h2o.route_a_control_screen import run_changsha_screen as screen
    from bus_h2o.route_a_control_screen.rolling_mpc import RollingMPC
    from bus_h2o.route_a_control_screen.run_b9101_fast_counterpart import _table
    from .changsha_cap180_refit import _tape as passenger_tape, fitted
    import sim_core.sim as sim

    folder, demand, arm, mode = job
    live = arm in TWINS
    tail = mode == TAIL
    env = screen.start((BLOCK, demand, "none"), screen.BASE, 180 if live else None, tail, live,
                       scenario=passenger_tape(folder.parent, BLOCK, demand))
    if any(l.runtime_seed != BLOCK for l in env.line_map.values()):
        raise ValueError("unexpected link motion seed")
    table = _table() if arm == F else screen.EMPTY
    if arm == SCHEDULE:
        slots = _schedule()
    if live:
        _, _, table, configs = fitted("s_0")
        mpc = RollingMPC(**configs[arm.split("_cap")[0]])
        # Identical schedule forecast and handover clock in both finite and
        # continued operations. Tail buses physically launch only in Step 3.
        sensors = env.sensors
        sensors.handover = CORE_END
        sensors.prior = load_prior(continuation=True)
        if not tail:
            for lid, times in sensors.launches.items():
                sensors.launches[lid] = times + tuple(screen.tails()[lid])

    bus_type = _legacy_bus() if mode == LEGACY else sim.Bus
    with patch.object(sim, "Bus", bus_type):
        while not env.done:
            if env.clock >= CORE_END:
                actions = screen.planned(env, screen.A1, screen.EMPTY, cap_inside_opt=live)
            elif arm == SCHEDULE:
                actions = {key: min(60., max(0., slots[key[0], b.trip_id, b.last_station.station_id]
                                           - b._stop_start_time)) for key, b in env.state.items()}
            elif live:
                actions = {}
                for key, b in env.state.items():
                    visit = key[0], b.trip_id, b.last_station.station_id
                    z = sensors.from_headway(env, *visit, env.clock, screen.base(b), table.get(visit, 0.))
                    corridor = None
                    if z.remaining >= 1 and not mpc.handover(z):
                        corridor = sensors.corridor(env if mpc.live else None, key, z, live=mpc.live)
                    actions[key] = mpc.act(z, corridor)
            else:
                actions = screen.planned(env, arm, table)
            env.advance(actions)
    env.close_ledgers()
    snapshot = fast_snapshot(env)
    dep = {r["journey_id"]: r["source_departure_time"] for r in env._pending_initial_journeys}
    core = {i: t for i, t in dep.items() if t < CORE_END}
    if (set(dep) != set(snapshot["departed_ids"]) or env.resource_mask.projection_count
            or set(env.departed_trip_times) != env.expected_trip_ids
            or set(env.completed_trip_times) != env.expected_trip_ids):
        raise ValueError("unreconciled event simulation")
    if mode != LEGACY and snapshot["missed_alighting_events"]:
        raise ValueError("missed v2 exits")
    result = dict(mode=mode, arm=arm, demand=demand, status="ok", source="calibrated",
                  horizon_s=env.episode_seconds,
                  score=_score(snapshot, core), core_departures_sha256=_digest(core),
                  departures_sha256=_digest(dep), missed_alightings=snapshot["missed_alighting_events"],
                  trips=len(env.completed_trip_times), decision_count=len(env.resource_mask.log),
                  max_trip_spent_s=max(env.resource_mask.spent.values()),
                  max_trip_hold_s=env.resource_mask.max_trip_hold_s,
                  table_sha256=table.sha256 if live or arm == F else None)
    if live:
        if mpc.fallbacks:
            raise RuntimeError("MPC fallback invalidates the calibrated comparison")
        result.update(mpc_config=configs[arm.split("_cap")[0]], mpc_stats=mpc.stats())
    if mode == LEGACY:
        result.update(legacy_legs=_fast_legs(env),
                      completed_costs={i: snapshot["passenger_seconds_by_id"][i]
                                       for i in snapshot["completed_ids"]})
    if tail:
        group = cohort_accounting(dep, snapshot, env.deadline_snapshot)
        result.update(background=group["background"], continued_at_24k=group["core"]["Y_24000"])
    return result



def _tape(folder):
    """Hash the exact scenario after generation, excluding path-bearing SUMO config."""
    import xml.etree.ElementTree as ET
    from bus_h2o.route_a.continuation import ROUTE_NAMES, _background, published_lines, frozen_tail_launches
    _, manifest = load_validated_scenario(folder / "manifest.json")
    core = {p.get("id"): float(p.get("depart"))
            for name in ROUTE_NAMES for p in ET.parse(folder / name).iter("person")}
    bg = {i: t for i, _, t in _background(core, pilot.BLOCKS[BLOCK])}
    if len(core) != manifest["scaled_total_persons"] or any(t >= CORE_END for t in core.values()):
        raise ValueError("invalid core")
    slots = {i: t for line in published_lines().values() for t, i in line}
    return dict(N=len(core), background_N=len(bg), core_sha256=_digest(core),
                continued_sha256=_digest({**core, **bg}), core_launches_sha256=_digest(slots),
                continued_launches_sha256=_digest({**slots, **frozen_tail_launches()}),
                inputs_sha256={Path(k).name: v for k, v in manifest["scenario_sha256"].items()
                               if not k.endswith("scenario.sumocfg")},
                generator_sha256=manifest["generator_sha256"])


def _summary(n, r, w, v, y):
    c = round(n*r)
    if abs(c - n*r) > 1e-8 or abs(2*w + v - y) > 1e-9:
        raise ValueError("archived passenger counts or costs do not reconcile")
    return dict(N=n, completed=c, unfinished=n-c, unfinished_rate=(n-c)/n, R=r, W=w, V=v, Y=y)


def _archives(tapes):
    """Use only frozen b9101 native cells matching all decision clocks.

    A0 and F may issue different post-core commands in the old finite runs.
    A1 already equals the handover policy. A2's additional trigger requires
    t < 18000. Every continued episode hands over by construction.
    """
    import gzip
    from bus_h2o.route_a.fixed_table import FixedFloorTable
    from bus_h2o.route_a_control_screen.run_b9101_fast_counterpart import _table
    root = Path(__file__).resolve().parents[2]
    batch = root / "workflow/03_diagnosis/batch_002_service-v2-continuation-netb"
    summary = batch / "b9101_live_sumo_waves_summary.json"
    evidence = root / "bus_h2o/route_a_control_screen/diagnostics/changsha_b9101_fast_counterpart.json"
    if pilot.sha256(summary) != "1cb29a5795236eafad7cb9324968091e428b79954fc33fcc4719d8df72c274fb":
        raise ValueError("Batch 002 summary changed")
    if _table().sha256 != FixedFloorTable.from_json(batch / "F_closed_v2_s0.json").sha256:
        raise ValueError("Batch 002 floor mismatch")
    for day in json.loads(evidence.read_bytes())["cells"]:
        t = tapes[day["demand"]]
        name = "core_sha256" if day["mode"] == "finite" else "continued_sha256"
        if (any(day["scenario_sha256"][k] != v for k, v in t["inputs_sha256"].items())
                or {e["departures_sha256"] for e in day["episodes"]} != {t[name]}):
            raise ValueError("counterpart input tape is different")
    series = json.loads(summary.read_bytes())
    episodes = {}
    for d in (1., 1.25):
        for mode, name, arms in (
            (V2, "wave1_dservice_b9101", BASELINES[1:3]),
            (TAIL, "wave2_continuation_b9101", BASELINES[1:4]),
        ):
            continued = mode == TAIL
            h = DRAIN_END if continued else DEADLINE
            for arm in arms:
                if d == 1. and arm == BASELINES[1]:
                    continue  # Both failures come from the independent J385 traces.
                key = f"{BLOCK}_d{d:.2f}_{pilot.CORE_ARMS[3] if arm == F else arm}"
                old = series[name]["episodes"][key]
                last = old[str(h)]
                trips = 533 if continued else 389
                if (last["completed_trip_count"] != trips or last["departed_trip_count"] != trips
                        or last["missed_alighting_events"]):
                    raise ValueError("archived service check failed")
                row = dict(mode=mode, arm=arm, demand=d, horizon_s=h, status="ok",
                           source=summary.name, row=key, max_trip_hold_s=None,
                           core_departures_sha256=tapes[d]["core_sha256"],
                           tape_check="matched archived scenario and counterpart, aggregate SUMO rows",
                           table_sha256=_table().sha256 if arm == F else None,
                           score=_summary(*(last["core_" + k] for k in ("N", "R", "W", "V", "Y"))),
                           trips=trips, missed_alightings=0, distinct_missed=0)
                if continued:
                    row.update(continued_at_24k=old["24000"]["core_Y"],
                               background={k: last["bg_" + k] for k in ("N", "R", "Y")})
                episodes[d, arm, mode] = row

    trace = OUTPUT.parent / "j385_summary.json"
    for item in json.loads(trace.read_bytes())["episodes"]:
        h, arm = item["horizon"], item["arm"]
        if item["block"] != BLOCK or (arm != BASELINES[1] and (arm != BASELINES[0] or h != DRAIN_END)):
            continue
        if item["scenario_sha256"] != tapes[1.]["inputs_sha256"]:
            raise ValueError("J385 passenger files differ from bridge inputs")
        mode = TAIL if h == DRAIN_END else V2
        row = dict(mode=mode, arm=arm, demand=1., horizon_s=h, source=trace.name, max_trip_hold_s=None,
                   core_departures_sha256=tapes[1.]["core_sha256"], tape_check="matched J385 passenger XML")
        if item["failure"]:
            row.update(status="failed", failure=item["failure"], envelope=item["envelope"]["core"])
        else:
            archive = OUTPUT.parent / item["manifest"]["file"]
            if pilot.sha256(archive) != item["manifest"]["sha256"]:
                raise ValueError("J385 archive changed")
            with gzip.open(archive) as source:
                group = json.load(source)["cohorts"]
            c = group["core"]
            row.update(status="ok", continued_at_24k=c["Y_24000"], background=group["background"],
                       score=_summary(c["N"], c["R_phys_final"], c["W"], c["V"], c["Y"]),
                       trips=item["completed_trips"], missed_alightings=item["missed"])
        episodes[1., arm, mode] = row
    if len(episodes) != 11:
        raise ValueError("incomplete frozen service evidence")
    return episodes



def _source(folders, calibrated):
    """Invalidate stale trajectories when a clock, actor or input changes."""
    from .changsha_cap180_refit import FIT_DIR, _source as cap_source
    from bus_h2o.route_a_control_screen.run_b9101_fast_counterpart import _table
    functions = ([fast_episode, _schedule, _fast_legs, _legacy_bus] if calibrated
                 else [LegacyObserver, _run, _mpc_adapter])
    return _digest(dict(simulator=cap_source(folders, live=not calibrated),
                        policies={p.name: pilot.sha256(p) for p in FIT_DIR.glob("*_v2.json")},
                        table=_table().sha256, engine="calibrated" if calibrated else "native",
                        block=BLOCK, code=[inspect.getsource(f) for f in (*functions, _score, completed_legs)]))


def _cached(job):
    """Checkpoint inside the worker so later jobs survive an interrupted batch."""
    path, signature, calibrated, inputs = job
    row = (fast_episode if calibrated else _run)(inputs)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(dict(signature=signature, row=row, row_sha256=_digest(row)), tmp,
                  allow_nan=False, separators=(",", ":"))
    Path(tmp.name).replace(path)
    if not calibrated:
        # The live sensor callback retains a cycle through the bridge audit.
        gc.collect()
    return row


def _check_episode(row, key, tape, tables):
    d, arm, mode = key
    expected_cap = 180 if arm in TWINS else None
    n = tape["N"]
    if (key != (row["demand"], row["arm"], row["mode"])
            or row["horizon_s"] != (DRAIN_END if mode == TAIL else DEADLINE)
            or row["max_trip_hold_s"] != expected_cap
            or row["core_departures_sha256"] != tape["core_sha256"]
            or row.get("table_sha256") != tables.get(arm)):
        raise ValueError(f"changed controller or core tape in {key}")
    if "manifest" in row:
        m = row["manifest"]
        launch_key = "continued_launches_sha256" if mode == TAIL else "core_launches_sha256"
        if (m["demand_seed"] != pilot.BLOCKS[BLOCK] or m["demand_scale"] != d
                or m["continuation"] != (mode == TAIL) or m["shock"]["shock_type"] != "none"
                or m["published_launches_sha256"] != tape[launch_key]
                or m["core_count"] != n or m["shifted_passengers"] or m["redesigned_timetable"]):
            raise ValueError(f"wrong operating plan or shock in {key}")
    if row["status"] == "failed":
        # Use the stronger pre-failure J385 trace if available. Otherwise
        # retain the run with the trivial horizon-wide passenger bound.
        row.setdefault("envelope", dict(N=n, Y=[0., 2. * row["horizon_s"]], R=[0., 1.]))
        return
    score = row["score"]
    if (row["status"] != "ok" or score["N"] != n or score["completed"] + score["unfinished"] != n
            or abs(2 * score["W"] + score["V"] - score["Y"]) > 1e-9
            or row["trips"] != (533 if mode == TAIL else 389)
            or mode != LEGACY and row["missed_alightings"]
            or expected_cap and row["max_trip_spent_s"] > expected_cap
            or expected_cap and row["mpc_stats"]["fallback_rate"]
            or mode == LEGACY and len(row["completed_costs"]) != score["completed"]):
        raise ValueError(f"invalid operating or accounting result in {key}")
    if mode == TAIL and (row["background"]["N"] != tape["background_N"]
                         or row.get("departures_sha256", tape["continued_sha256"]) != tape["continued_sha256"]):
        raise ValueError(f"wrong tail in {key}")


def summarize(episodes, tapes):
    from .changsha_cap180_refit import fitted
    from bus_h2o.route_a_control_screen.run_b9101_fast_counterpart import _table
    _, _, overlay, configs = fitted("s_0")
    tables = {F: _table().sha256, **{k: overlay.sha256 for k in TWINS}}
    if set(episodes) != set(product(pilot.DEMANDS, ARMS, MODES)):
        raise ValueError("bridge design has missing or extra cells")
    rows, pairs = [], []
    for d in pilot.DEMANDS:
        by_arm = {}
        for arm in ARMS:
            trajectory = {}
            for mode in MODES:
                key = (d, arm, mode)
                row = dict(episodes[key])
                row.setdefault("source", "native")
                _check_episode(row, key, tapes[d], tables)
                if arm in TWINS and row["mpc_config"] != configs[arm.split("_cap")[0]]:
                    raise ValueError("MPC parameters changed")
                for name in ("cohorts", "manifest", "fleet_blocks", "departed_trip_times", "completed_trip_times"):
                    row.pop(name, None)
                trajectory[mode] = row
            trajectory["path"] = _bridge_path([trajectory[k] for k in MODES])
            by_arm[arm] = trajectory
            rows.append(dict(demand=d, arm=arm, **trajectory))
        for left, right in combinations(ARMS, 2):
            result = _matched(by_arm[left], by_arm[right])
            if result is None:
                result = dict(reference=left, candidate=right, failure="legacy trajectory failed")
            pairs.append(dict(demand=d, **result))
        for entry in by_arm.values():
            entry[LEGACY].pop("completed_costs", None)
    identified = [r["path"] for r in rows if "roundoff_s" in r["path"]]
    contrasts = [p["completed_leg_path"] for p in pairs if "roundoff_s" in p.get("completed_leg_path", {})]
    return dict(rows=rows, paired_contrasts=pairs, scheduled_episodes=len(episodes),
                failed_episodes=sum(e["status"] != "ok" for e in episodes.values()),
                additivity=dict(exact_paths=len(identified), undefined_paths=len(rows)-len(identified),
                                exact_contrasts=len(contrasts), undefined_contrasts=len(pairs)-len(contrasts),
                                max_float_roundoff_s=max((abs(p["roundoff_s"]) for p in identified + contrasts),
                                                         default=None)),
                controller_tables=tables, mpc_configs=configs)



def _steps(path):
    return " | ".join(path["display"].get(key, "—" if key.startswith("delta") else "failed") for key in (
        "step0", "delta_metric", "step1", "delta_service", "step2", "delta_continuation", "step3"))


def _unfinished(row):
    if row["status"] != "ok":
        return "failed"
    s = row["score"]
    return f"{s['unfinished']} ({s['unfinished_rate']:.2%})"


def executive(report):
    lines = ["| Engine | Demand | Contrast | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | Δcontinuation | Step 3 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    names = {(BASELINES[1], BASELINES[2]): "A2 − A1", TWINS: "L − L0"}
    for engine, group in report["engines"].items():
        for pair in group["paired_contrasts"]:
            contrast = names.get((pair["reference"], pair["candidate"]))
            if contrast:
                values = (_steps(pair["completed_leg_path"]) if "completed_leg_path" in pair
                          else "failed | — | — | — | — | — | —")
                lines.append(f"| {engine} | {pair['demand']:.2f} | {contrast} | {values} |")
    return "\n".join(lines)


PROTOCOL = (
    "Block 9101 fixes SUMO and calibrated motion seed 9101, core selection seed 9201, "
    "departure jitter ±120 s, background seed 109201, published timetable s_0 and no shock. "
    "All four steps keep each controller and intervention cutoff fixed. At 18,000 s all "
    "arms switch to h_H. Terminal holds are zero. F uses the frozen Batch 002 table. Only the "
    "MPC twins use the refitted overlay and 180 s trip account. Both use the same 18,000 s "
    "handover forecast and published tail slots even in finite runs. Each row changes the "
    "evaluation protocol within one controller. Differences between controllers can also "
    "reflect different trip budgets.",
    "Step 0 applies the tdag059 completed-leg statistic to a 24,000 s legacy trajectory. "
    "The numerator sums recorded wait plus nonnegative alight-minus-board time over valid "
    "completed legs. A transfer may count twice and an unfinished journey may contribute its "
    "first leg. The inherited dwell prediction is 4 + max(1.5 A, 2.5 B). A recorded completion "
    "can mask a missed physical exit. This comparison keeps the Route A controller and horizon "
    "design. The published tdag059 experiment ran for 18,000 s with its own observations. "
    "Its sibling code removes arrived riders before sampling active riders every 10 s.",
    "Step 1 reuses that exact run. It counts every registered core entrant before 18,000 s, "
    "including unfinished riders. Y is the sum of twice waiting time plus onboard time divided "
    "by this fixed count. The ledger stops accruing at the horizon. Walking is outside W and V. "
    "The JSON separates leg-clock coverage, the wait weight, completed-journey accounting and inclusion of unfinished "
    "journeys. Both-complete is a separate matched subset of journey IDs, with weighted time "
    "divided by its own count. Its contribution divided by all entrants is recorded separately.",
    "Step 2 measures D_service by changing service to mandatory serial exchange with physical exits, a four-second minimum "
    "and protection through the last exchange. The same controller acts at the resulting service-ready "
    "epoch. Step 3 changes the operating window to include the common two-hour continuation, "
    "144 additional trips on top of 389 core trips, a separate background cohort through 25,200 s "
    "and accounting through 28,800 s. The JSON separates tail effects by 24,000 s from subsequent "
    "accrual. No background riders enter the core denominator.",
    "The bridge fixes the SUMO route lookup interval at 1 s and ride timeout at −1 in both door "
    "modes. The schedule baseline A6 uses scheduled minus physical arrival, clipped to [0, 60] s. "
    "Legacy SUMO records the observation tick while v2 records the preceding physical tick. "
    "A6 and the MPC adapter correct the legacy timestamp offset. Published historical sensor streams and action epochs are not "
    "interchangeable. The v19/v20 realized arrival-rate and horizon inputs prevent an unchanged "
    "causal replay. Panel 1 accounts for those archives separately.",
    "Step 0 uses seconds per completed leg. Steps 1–3 use seconds per core entrant. The metric "
    "difference crosses denominators and cannot be interpreted as a rider benefit. The remaining "
    "differences are new minus old on the same registered cohort. For every complete path, "
    "Step 0 + Δmetric + Δservice + Δcontinuation = Step 3 exactly. The JSON stores integer "
    "numerators against one denominator for the four recorded endpoints and their differences. "
    "Table differences use the displayed endpoints, rounded to 0.01 s, so each printed row also "
    "adds exactly. A failed cell has no point estimate. All failures remain in the grid.",
)


def markdown(report):
    lines = ["## Panel 2. Changsha accounting bridge", ""]
    for p in PROTOCOL:
        lines.extend([p, ""])
    for name, group in report["engines"].items():
        title = "Native SUMO 1.25.0" if name == "native" else "Calibrated event simulator"
        checks = group["additivity"]
        lines.extend([f"### {title}", "",
                      f"{group['failed_episodes']} failures among {group['scheduled_episodes']} scheduled "
                      f"trajectories. Exact addition holds for {checks['exact_paths']} controller paths and "
                      f"{checks['exact_contrasts']} paired contrasts. Failures leave "
                      f"{checks['undefined_paths']} paths and {checks['undefined_contrasts']} contrasts undefined. "
                      "The three unfinished counts and rates refer to Steps 1, 2 and 3.", ""])
        if name == "native":
            lines.extend([
                "Native Step 0 uses a passive copy of the sibling's active-rider observer at "
                "0, 10, …, 23,990 s. The observer tracks lane and vehicle states without changing "
                "routing or decisions. The recording and filters follow "
                "offline-sumo/env/sumo_env/sim_obj/passenger.py, lines 42–81, and "
                "offline-sumo/env/sumo_env/rl_bridge.py, lines 254–309 and 600–634. "
                "Final arrivals leave the active set before sampling. These records therefore "
                "strongly favor observed transfers. The all-completed-leg alternative independently "
                "integrates every stop and vehicle subscription interval by ID on the same run. "
                "Its completed and unresolved intervals must reproduce both full ledger totals. "
                "Legacy completion refers to SUMO person arrival. A v2 completion requires a "
                "physical final exit.", "",
                "A direct read of Route A's legacy travel_data_l is unsafe. passenger_activate "
                "leaves the first stop arrival at zero until passenger_run, which the strict "
                "bridge replaces with stop-boundary synchronization. A recorded first wait "
                "can include the entire day before entry. The JSON quarantines these readings "
                "under invalid_object_diagnostic. Neither bridge uses them.", ""])
            if report.get("archives"):
                lines.extend(["The native series reuses compatible Batch 002 A1 and A2 finite "
                              "results, A1, A2 and F continued results, and the independent J385 "
                              "replays. Archive labels appear on the individual JSON rows. The "
                              "counterpart passenger files and departure hashes match. The archived "
                              "native summary contains aggregates, so individual trajectories "
                              "cannot be rechecked from that summary alone. Finite A0 and F need "
                              "fresh runs because of the common handover.", ""])
            if report.get("shared_cap_arms"):
                shared = ", ".join(report["shared_cap_arms"])
                lines.extend([f"The continued 1.25× cells for {shared} share the identical published-plan "
                              "cap sentinel trajectories. Each is a single observation.", ""])
        else:
            lines.extend([
                "This separate sensitivity preserves the calibrated travel draws, positions, "
                "one-second scheduler, demand tapes and decision clocks across both door models. "
                "The legacy variant uses Pilot 1B door and terminal handling. Completed legs use "
                "event-simulator timestamps. There is no microscopic road-teleport mechanism. "
                "These estimates cannot replace any failed native episode.", ""])
        lines.extend([
            "| Demand | Arm | Legs | Legacy misses | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | "
            "Δcontinuation | Step 3 | Unfinished 1 / 2 / 3 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for r in group["rows"]:
            legs = r[LEGACY].get("legacy_legs", {}).get("n_completed_legs", "failed")
            missed = r[LEGACY].get("missed_alightings", "failed")
            rates = " / ".join(_unfinished(r[k]) for k in MODES)
            lines.append(f"| {r['demand']:.2f} | {r['arm']} | {legs} | {missed} | "
                         f"{_steps(r['path'])} | {rates} |")
        lines.append("")
        if name == "native":
            lines.extend(["The all-leg alternative changes only the first metric on the same legacy run. "
                          "The last column counts first legs stamped at zero despite a positive person departure.", "",
                          "| Demand | Arm | Sampled legs | All closed legs | All-leg W + V | "
                          "Δmetric from all legs | Invalid zero origins |",
                          "|---:|---|---:|---:|---:|---:|---:|"])
            for r in group["rows"]:
                legacy = r[LEGACY]
                if legacy["status"] != "ok":
                    lines.append(f"| {r['demand']:.2f} | {r['arm']} | failed | — | — | — | — |")
                    continue
                full = legacy["subscription_legs"]
                lines.append(f"| {r['demand']:.2f} | {r['arm']} | {legacy['legacy_legs']['n_completed_legs']} | "
                             f"{full['n_completed_legs']} | {full['W_plus_V']:.2f} | "
                             f"{r['path']['all_completed_leg_path']['delta_metric']:+.2f} | "
                             f"{legacy['invalid_object_diagnostic']['zero_arrival_origin_count']} |")
            lines.append("")
        for r in group["rows"]:
            if "bounds" in r["path"]:
                b = r["path"]["bounds"]
                values = ", ".join(f"{k} [{v[0]:.2f}, {v[1]:.2f}]" for k, v in b.items())
                lines.extend([f"Conservative bounds for {r['arm']} at {r['demand']:.2f}× are "
                              f"{values} s per entrant. The endpoint differences permit all "
                              "values inside each envelope.", ""])
        lines.extend([
            "For A2 minus A1, the following comparison shows how changing the denominator "
            "changes the reported contrast on the same legacy trajectories. Negative values "
            "favor A2. All pairwise contrasts are in the JSON.", "",
            "| Demand | Matched complete N | ΔW+V per completed leg | ΔY per matched completer | "
            "Matched contribution per entrant | ΔY per entrant |",
            "|---:|---:|---:|---:|---:|---:|"])
        for p in group["paired_contrasts"]:
            if (p["reference"], p["candidate"]) != BASELINES[1:3]:
                continue
            if "failure" in p:
                lines.append(f"| {p['demand']:.2f} | failed | — | — | — | — |")
            else:
                lines.append(f"| {p['demand']:.2f} | {p['both_complete']} | "
                             f"{p['completed_leg_path']['step0']:+.2f} | "
                             f"{p['both_complete_delta_per_completer']:+.2f} | "
                             f"{p['both_complete_contribution_per_entrant']:+.2f} | "
                             f"{p['completed_leg_path']['step1']:+.2f} |")
        lines.append("")
    return "\n".join(lines)


def run(cache, workers, engines, reuse_archives, cap_cache=None):
    if not 1 <= workers <= 6:
        raise ValueError("expected 1 to 6 workers")
    from .changsha_cap180_refit import _load, _pool, cached_live
    cache.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="bridge-scenario-") as tmp:
        folders = {d: pilot.generate_scenario(BLOCK, d, scenario_root=tmp) for d in pilot.DEMANDS}
        tapes = {d: _tape(folder) for d, folder in folders.items()}
        result = dict(block=BLOCK, demand_seed=pilot.BLOCKS[BLOCK], background_seed=109201,
                      timetable="s_0", shock="none", core_end_s=CORE_END, horizon_s=[DEADLINE, DRAIN_END],
                      protocol=PROTOCOL, tapes=tapes, engines={}, archives=reuse_archives,
                      shared_cap_arms=[])
        for name in engines:
            calibrated = name == "calibrated"
            records = _archives(tapes) if reuse_archives and not calibrated else {}
            if not calibrated and cap_cache is not None:
                for arm in TWINS:
                    row = cached_live(cap_cache, folders[1.25], "s_0", arm.split("_cap")[0])
                    if row is not None:
                        records[1.25, arm, TAIL] = dict(row, source="cap180 live sentinel")
                        result["shared_cap_arms"].append(arm)
            source = _source(folders.values(), calibrated)
            jobs = {}
            for key in product(pilot.DEMANDS, ARMS, MODES):
                if key in records:
                    continue
                d, arm, mode = key
                path = cache / f"{name}_{d}_{arm}_{mode}.json"
                signature = _digest([source, key, tapes[d]])
                row = _load(path, signature)
                if row is not None:
                    records[key] = row
                else:
                    jobs[key] = (path, signature, calibrated, (folders[d], d, arm, mode))
            print(name, "pending", len(jobs), "reused", len(records), flush=True)
            if jobs:
                with _pool(min(workers, len(jobs))) as pool:
                    # Start long, high-demand episodes first. Report completed
                    # cells immediately, including a worker error and its exact key.
                    order = sorted(jobs, key=lambda k: (-k[0], k[2] == V2, k[1]))
                    active = {pool.submit(_cached, jobs[k]): k for k in order}
                    for i, future in enumerate(as_completed(active), 1):
                        key = active[future]
                        try:
                            row = future.result()
                        except Exception:
                            print("Worker error", name, key, flush=True)
                            for queued in active:
                                queued.cancel()
                            raise
                        records[key] = row
                        print(name, i, "/", len(jobs), key, row["status"], flush=True)
            result["engines"][name] = dict(summarize(records, tapes), source_sha256=source)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--engine", choices=("calibrated", "native", "both"), default="both")
    parser.add_argument("--reuse-archives", action="store_true", help="Requires completed J385 diagnostics")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Private episode checkpoints")
    parser.add_argument("--cap-cache-dir", type=Path, help="Reuse verified s_0 cap180 live twin checkpoints")
    parser.add_argument("--compile-dir", type=Path, help="Build the fused MPC stage before forking")
    args = parser.parse_args()
    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6")
    if args.compile_dir:
        from bus_h2o.route_a_control_screen.rolling_mpc import enable_compiled_stage
        enable_compiled_stage(args.compile_dir)
    engines = ("native", "calibrated") if args.engine == "both" else (args.engine,)
    result = run(args.cache_dir, args.workers, engines, args.reuse_archives, args.cap_cache_dir)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    OUTPUT.with_suffix(".md").write_text(markdown(result) + "\n")


if __name__ == "__main__":
    main()
