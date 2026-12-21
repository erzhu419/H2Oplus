"""Paired Changsha opportunity screen on the repaired v7 event simulator."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache, partial
import gc
from hashlib import sha256
from itertools import product
import io
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'bus_h2o.route_a_control_screen'

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.passenger_time import aggregate_passenger_time_snapshots
from bus_h2o.route_a import planned_comparators as pc
from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
from bus_h2o.route_a.causal_prior import _digest, load_prior
from bus_h2o.route_a.continuation import (
    DEADLINE, cohort_accounting, fast_accounting, fast_snapshot, frozen_tail_launches,
)
from bus_h2o.route_a.fixed_table import FixedFloorTable, causal_60_active
from bus_h2o.route_a.fleet_blocks import CausalResourceMask, fleet_metrics
from bus_h2o.route_a.shocks import SHOCK_TYPES, SPEED_DURATION, SPEED_ONSETS, speed_factor
from sim_core.bus import BusState
from sim_core.station import Station
from sim_core.timetable import Timetable

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
OUTPUT = ROOT / 'diagnostics' / 'changsha_control_screen_report'
BASELINE_SHA256 = {
    's_star_v2.json': '5d4f0de669bc0145db2339bc1fe5f2050e37421d8eb724111f0e1720d25e4426',
    'F_closed_v2.json': '845615522f59231668636fba949a94feab8f90875fb3cba58237f66c7c7fa415',
    'P_s_v2.json': '4ac259a635382504c403ead6ef4888780f0b0ef03557b6595cd5c4115a04d212',
}
DEMANDS = (0.75, 1., 1.25)
SHOCKS = SHOCK_TYPES[:4]
TRAIN = tuple(range(9801, 9807))
PANELS = dict(A=(9921, 9922, 9923), B=(9931, 9932, 9933))
PROBES = tuple(range(9851, 9863))
DESIGN = tuple((TRAIN[i % 6], d, h) for i, (d, h) in enumerate(product(DEMANDS, SHOCKS)))
A0, A1, A2 = 'A0_zero', 'A1_h_H', 'A2_causal_h_H_60'
F, P = 'F_closed', 'P_s'
EMPTY = FixedFloorTable({})
BASE = pc.redesign_timetable()


def write(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')


def plans():
    groups = {line: int(median(pc._gaps([t for t, _ in trips])) > 480)
              for line, trips in pc._published().items()}
    pairs = [(i, i) for i in pc.OFFSETS] + [(150, 0), (0, 150), (300, 150), (150, 300)]
    return {str(pair): taper(pc.redesign_timetable(line_offsets={l: pair[g] for l, g in groups.items()}))
            for pair in pairs}


def taper(plan):
    """Keep the last core slot compatible with the original common tail."""
    rows = list(plan.rows)
    adjusted = {}
    for i, (l, bus, t, f, b) in enumerate(rows):
        if i + 1 < len(rows) and rows[i+1][0] == l:
            continue
        boundary = tails()[l][0]
        launch = min(boundary - 120, max(boundary - 1800, t))
        if launch != t:
            gap = launch - rows[i-1][2]
            assert 120 <= gap <= 1800
            rows[i-1] = (*rows[i-1][:4], gap)
            rows[i] = (l, bus, launch, gap, b)
            adjusted[bus] = launch
    return pc.PublishedTimetable(tuple(rows), json.dumps(dict(plan.provenance, taper=adjusted)))


def overlays(plan, vote):
    result = {'zero': EMPTY, 'vote': vote}
    for profile in pc.PROFILES:
        counts, cells = Counter(), {}
        for line, _, t, _, _ in plan.rows:
            if 3600 <= t < 18000:
                for j, hold in enumerate(profile):
                    cells[line, counts[line], j] = hold
            counts[line] += 1
        result[str(profile)] = FixedFloorTable(cells)
    return result


@lru_cache(None)
def tails():
    slots = defaultdict(list)
    for trip, launch in frozen_tail_launches().items():
        slots[trip.rsplit('_', 1)[0]].append(launch)
    return dict(slots)


def _reset_stations(stations):
    return [Station(*args) for args in stations]


def _trips(times):
    return [Timetable(t, i, 1) for i, t in enumerate(times)]


class ScreenEnv(AllLinesSimEnv):
    """Run stock v2 buses with a scheduler omitting unused RL outputs."""

    def reset_day(self, cell, plan, cap, continued, observe, *, scenario=None):
        seed, scale, shock = cell
        self.demand_scale = scale
        self._observation_speed_seed = seed
        self._journey_episode_index = self._observation_speed_episode_index = -1
        self.resource_mask = CausalResourceMask(cap)
        self.episode_seconds = 28800 if continued else 24000
        self.passenger_arrival_end_seconds = 25200 if continued else 18000
        self.continuation, self.shock_type, self.demand_seed = continued, shock, seed
        # The base class caches a continuation tape across resets of ONE day.
        # This worker can switch days, demand, shocks and even service horizons.
        self._scenario_journeys = None
        self.background_seed = seed + 100000
        if scenario is not None:
            self.demand_seed, core = scenario
            self.background_seed = self.demand_seed + 100000
            self._scenario_journeys = self._prepare_journeys(core)
        self.tail_trip_ids = frozenset(frozen_tail_launches() if continued else ())
        self.expected_trip_ids = frozenset(plan.launches) | self.tail_trip_ids
        self.prior = load_prior(continuation=continued)
        launches = defaultdict(list)
        for lid, _, t, _, _ in plan.rows:
            launches[lid].append(t)
        for lid, line in self.line_map.items():
            line.shock_type, line.arrival_rate_prior = shock, self.prior
            line.demand_scale = scale
            line.max_time = self.episode_seconds
            line.passenger_arrival_end_time = self.passenger_arrival_end_seconds
            times = launches[lid]
            if continued:
                if tails()[lid][0] - times[-1] < 120:
                    raise ValueError('redesign violates the common tail gap')
                times.extend(tails()[lid])
            line.effective_trip_num = line.max_agent_num = len(times)
            # Reset the mutable service objects without reloading pandas OD tables.
            specs = [(s.station_type, s.station_id, s.station_name, s.direction, s.od)
                     for s in line.stations]
            line.set_stations = partial(_reset_stations, specs)
            line.set_routes = partial(list, line.routes)
            line.set_timetables = partial(_trips, times)
        self.sensors = None
        self.observe_positions = observe
        self.reset()
        if self.current_observation_speed_profile['demand_scale'] != 1.:
            raise RuntimeError('v2 observations require nominal speeds')
        self.state = {}
        self.clock = 0
        if observe:
            from .features import Sensors
            self.sensors = Sensors(self)
        self.launches = defaultdict(list)
        for line in self.line_map.values():
            for trip in line.timetables:
                self.launches[int(trip.launch_time)].append(line)
        self.moving = {}
        self.stopped = {}
        self.arrivals = defaultdict(list)


    @staticmethod
    def _motion(bus, now):
        """Use _advance_on_route arithmetic. Leave arrival to Bus.drive."""
        rem = max(int(round(bus._keyed_runtime_seconds(bus.current_route))), 1)
        bus._calibrated_travel_steps_remaining = rem
        pos, dist, left = bus.absolute_distance, bus.last_station_dis, bus.next_station_dis
        ema, path = bus._segment_effective_speed, []
        shock, lid, sid = bus.shock_type, bus.line_id_str, bus.last_station.physical_stop_id
        onset = SPEED_ONSETS.get(shock)
        # Route motion starts on the next tick and includes the nominal arrival tick.
        drop = onset is not None and now + 1 < onset + SPEED_DURATION and now + rem >= onset
        while rem > 1 or drop:
            work = min(rem, speed_factor(shock, lid, sid, now + len(path) + 1)) if drop else 1
            if rem - work < 1e-9:
                break
            speed = left / rem * work
            pos += speed
            dist += speed
            left = max(0., left - speed)
            rem -= work
            ema = .9 * ema + .1 * speed
            path.append((pos, dist, left, speed, rem, ema))
        return path

    @staticmethod
    def _publish(bus, motion, tick):
        start, path = motion
        if tick > start:
            (bus.absolute_distance, bus.last_station_dis, bus.next_station_dis,
             bus.current_speed, bus._calibrated_travel_steps_remaining,
             bus._segment_effective_speed) = path[tick - start - 1]

    def advance(self, commands):
        """Advance to the next post-service event with one-tick FIFO priority."""
        lines = self.line_map
        for key, hold in commands.items():
            bus = self.stopped[key]
            trip = f'{key[0]}_{bus.trip_id+1}'
            commands[key] = self.resource_mask.project(
                trip, hold, base(bus), now=self.clock, duty_start=self.departed_trip_times[trip])
        pending = []
        while self.clock < self.episode_seconds:
            now = self.clock
            self.clock += 1
            self._inject_due_journeys(now)
            for k, bus in self.arrivals.pop(now, ()):
                self._publish(bus, self.moving.pop(bus), now - 1)
                self.stopped[k] = bus
            order = list(self.stopped)
            for line in self.launches.get(now, ()):
                order.append((line.line_id, -1))
            waiting = []
            exits = False
            for key in sorted(order):
                lid, i = key
                line = lines[lid]
                if i == -1:
                    trip = line.timetables[line.next_launch]
                    line.current_time = now
                    line.launch_bus(trip)
                    trip.launched = True
                    bus = line.bus_all[-1]
                    line.next_launch += 1
                    line.active_buses.append(bus)
                    self.stopped[lid, bus.bus_id] = bus
                    self.departed_trip_times[f'{lid}_{bus.trip_id+1}'] = now
                    continue
                bus = self.stopped[key]
                bus.drive(now, commands.get(key), line.bus_all, False)
                if line.completed_passengers:
                    exits = True
                if not bus.on_route:
                    self.completed_trip_times[f'{lid}_{bus.trip_id+1}'] = now + 1
                    line.active_buses.remove(bus)
                    del self.stopped[key]
                elif bus.decision_pending:
                    pending.append((key, bus))
                elif bus.state is BusState.TRAVEL:
                    del self.stopped[key]
                    path = self._motion(bus, now)
                    self.arrivals[now + len(path) + 1].append((key, bus))
                    self.moving[bus] = (now, path)
                elif bus.state is BusState.HOLDING and bus._initial_eligible_waiters:
                    waiting.append((key, bus))
            for key, bus in waiting:
                bus._finish_mandatory_service(now + 1)
                if bus.decision_pending:
                    pending.append((key, bus))
            if exits:
                self._consume_completed_passengers()
            if self.clock == DEADLINE:
                # Capture at this exact tick, even when no decision is due.
                self.close_ledgers()
                self.deadline_snapshot = fast_snapshot(self)
            commands = {}
            if pending:
                if self.observe_positions and (not self.continuation or now < 18000):
                    for bus, motion in self.moving.items():
                        self._publish(bus, motion, now)
                else:
                    # h_H reads only the own-line follower's current position.
                    for (lid, i), _ in pending:
                        launched = lines[lid].bus_all
                        if i+1 < len(launched) and launched[i+1] in self.moving:
                            self._publish(launched[i+1], self.moving[launched[i+1]], now)
                self.state = {}
                for key, bus in sorted(pending):
                    line = lines[key[0]]
                    bus.decision_pending = False
                    bus._update_headways_at_station(now + 1, line.bus_all, bus.last_station, now + 1)
                    bus.state = BusState.WAITING_ACTION
                    if bus.forward_bus_present or bus.backward_bus_present:
                        self.state[key] = bus
                pending.clear()
                if self.state:
                    for line in lines.values():
                        line.current_time = now + 1
                    break
        self.done = self.clock >= self.episode_seconds

    def close_ledgers(self):
        """Integrate person time from tick-stamped legs with right censoring."""
        for line in self.line_map.values():
            line.current_time = self.clock
            line.last_episode_passengers = tuple(p for s in line.stations for p in s.total_passenger)
            ledger = line.passenger_time_ledger
            ledger.reset(self.clock,
                         waiting_passengers=sum(len(s.waiting_passengers) - s.additional_references
                                                for s in line.stations),
                         in_vehicle_passengers=sum(len(b.passengers) for b in line.active_buses))
            for p in line.last_episode_passengers:
                board = self.clock if p.boarding_time is None else p.boarding_time
                end = self.clock if p.arrive_time is None else p.arrive_time
                ledger.accrued_wait_seconds += board - math.ceil(p.appear_time - 1e-9)
                ledger.accrued_in_vehicle_seconds += end - board
        self.passenger_time_snapshot = aggregate_passenger_time_snapshots(
            line.passenger_time_ledger.snapshot() for line in self.line_map.values())
        self.last_episode_journey_summary = self._journey_summary()


def base(bus):
    return compute_uncompressed_h_H(
        bus.forward_headway, bus.target_forward_headway, bus.forward_bus_present,
        bus.backward_headway, bus.target_backward_headway, bus.backward_bus_present)


@lru_cache(None)
def engine():
    path = pc._calibration_path()
    with redirect_stdout(io.StringIO()):
        return ScreenEnv(str(path), observation_schema='v7', observation_speed_seed=9801,
                         route_a_service_v2=True, continuation=True,
                         network_xml=str(path.parent / 'network_data/a_sorted_busline_edge.xml'))


def start(cell, plan=BASE, cap=None, continued=True, observe=False, *, scenario=None):
    env = engine()
    if not gc.isenabled():
        gc.collect()
    random.seed(cell[0])
    np.random.seed(cell[0])
    env.reset_day(cell, plan, cap, continued, observe, scenario=scenario)
    return env


def score(env, fleet=True):
    env.close_ledgers()
    if env.continuation:
        report = fast_accounting(env)
    else:
        departures = {r['journey_id']: r['source_departure_time']
                      for r in env._pending_initial_journeys}
        report = cohort_accounting(departures, env.deadline_snapshot, env.deadline_snapshot)
    core = report['core']
    if env._generated_journey_ids != env._departed_journey_ids:
        raise RuntimeError('incomplete cohort')
    result = dict(Y=core['Y'], interior=report['entry_bands']['3600-10800']['Y'],
                  background=report['background']['Y'], R24=100*core['R_phys_24000'],
                  Rfinal=100*core['R_phys_final'], N=core['N'], W=core['W'], V=core['V'],
                  unfinished=core['N'] - core['completed_count'])
    starts, ends = env.departed_trip_times, env.completed_trip_times
    if starts.keys() != env.expected_trip_ids:
        raise RuntimeError('unlaunched scheduled trip')
    result['censored_trips'] = len(starts) - len(ends)
    result['hours'] = sum(ends.get(k, env.clock) - t for k, t in starts.items()) / 3600
    if fleet and env.continuation:
        result['K'] = report['fleet_blocks']['min_fleet_lower_bound']
    elif fleet:
        # A censored trip cannot have an outgoing edge before the end of service.
        metrics = fleet_metrics((k, k.split('_')[0], t, ends.get(k, env.clock)) for k, t in starts.items())
        result['K'] = metrics['min_fleet_lower_bound']
    return result


def remaining_hold(mask, trip):
    """Preview the integer trip account without debiting the actuator."""
    if mask.max_trip_hold_s is None:
        return 60
    return max(0, min(60, math.floor(mask.max_trip_hold_s - mask.spent[trip])))


def planned(env, arm, table, votes=None, *, cap_inside_opt=False):
    actions = {}
    for key, bus in env.state.items():
        b = base(bus)
        visit = key[0], int(bus.trip_id), int(bus.last_station.station_id)
        limit = remaining_hold(env.resource_mask, f'{key[0]}_{bus.trip_id+1}') if cap_inside_opt else 60
        if env.continuation and env.clock >= 18000:
            hold = b
        elif arm == A0:
            hold = 0
        elif arm == A2:
            rate = env._eligible_arrival_rate(env.line_map[key[0]], bus.last_station, env.clock)
            active = causal_60_active(env.clock, bus.forward_bus_present, bus.backward_bus_present,
                                      rate, len(bus.passengers), bus.capacity)
            if active and votes is not None and limit == 60:
                votes.add(visit)
            hold = 60 if active else b
        else:
            hold = max(b, table.get(visit, 0))
        actions[key] = min(hold, limit) if cap_inside_opt else hold
    return actions


def fit_budget(cap_inside_opt, max_trip_hold_s):
    if not cap_inside_opt:
        return None
    if not math.isfinite(max_trip_hold_s) or max_trip_hold_s < 0:
        raise ValueError("finite nonnegative trip budget required for capped fitting")
    return float(max_trip_hold_s)


def audit_budget(env, row):
    mask = env.resource_mask
    peak = max(mask.spent.values(), default=0)
    if mask.projection_count or peak > mask.max_trip_hold_s:
        raise RuntimeError('infeasible proposal in capped optimization')
    row.update(max_spent=peak, projections=mask.projection_count)


def baseline_job(job, *, cap_inside_opt=False, max_trip_hold_s=180.0):
    cell, plan, arm, table = job
    env = start(cell, plan, fit_budget(cap_inside_opt, max_trip_hold_s))
    votes = set()
    while not env.done:
        env.advance(planned(env, arm, table, votes, cap_inside_opt=cap_inside_opt))
    row = score(env, False)
    if cap_inside_opt:
        audit_budget(env, row)
    return row, sorted(votes)


def guarded(rows, refs):
    return all(mean(r[k] - ref[k] for r, ref in zip(rows, refs)) <= 5
               for k in ('interior', 'background'))


def summarize(rows):
    return {k: mean(r[k] for r in rows) for k in ('Y', 'interior', 'background', 'R24', 'hours')}


def select(candidates, refs):
    scores = {k: dict(**summarize(v), eligible=guarded(v, refs), by_cell=[r['Y'] for r in v])
              for k, v in candidates.items()}
    for key, rows in candidates.items():
        if 'max_spent' in rows[0]:
            scores[key].update(max_spent=max(r['max_spent'] for r in rows),
                               projections=sum(r['projections'] for r in rows))
    return min((k for k in scores if scores[k]['eligible']), key=lambda k: scores[k]['Y']), scores


def fit_directory(cap_inside_opt, max_trip_hold_s):
    cap = fit_budget(cap_inside_opt, max_trip_hold_s)
    if cap is None:
        return ART
    return ROOT.parent / 'phase3_changsha_bridge' / 'artifacts' / f'cap{int(cap) if cap.is_integer() else repr(cap)}'


def timetable(pool, *, cap_inside_opt=False, max_trip_hold_s=180.0):
    directory = fit_directory(cap_inside_opt, max_trip_hold_s)
    directory.mkdir(parents=True, exist_ok=True)
    run = partial(baseline_job, cap_inside_opt=cap_inside_opt, max_trip_hold_s=max_trip_hold_s)
    candidates = plans()
    jobs = [(cell, plan, A1, EMPTY) for cell in DESIGN for plan in candidates.values()]
    results = list(pool.map(run, jobs))
    costs = {k: [r[0] for r in results[i::len(candidates)]] for i, k in enumerate(candidates)}
    name, scores = select(costs, costs['(0, 0)'])
    print('Timetable', name, scores[name], flush=True)
    write(directory / 's_star_v2.json', dict(selected=name, scores=scores, design=DESIGN,
          timetable_sha256=candidates[name].sha256, provenance=candidates[name].provenance,
          prior=load_prior(continuation=True).sha256, tail=tails()))
    return candidates[name]


def selected_plan(directory=ART):
    data = json.loads((directory / 's_star_v2.json').read_text())
    plan = plans()[data['selected']]
    assert plan.sha256 == data['timetable_sha256']
    return plan


def pack(table):
    return dict(table._payload(), payload_sha256=table.sha256)


def unpack(payload):
    table = FixedFloorTable({tuple(r[:3]): r[3] for r in payload['rows']}, payload['provenance'])
    if table.sha256 != payload['payload_sha256']:
        raise ValueError('changed table')
    return table


def feasible_floors(cells, budget, support=None):
    """Select full feasible cells by support then stop order within each trip."""
    if budget is None:
        return cells
    counts = support or Counter()
    used, chosen = Counter(), {}
    for key in sorted(cells, key=lambda k: (-counts[k], k)):
        ticks = math.ceil(cells[key])
        if used[key[:2]] + ticks <= budget:
            chosen[key] = cells[key]
            used[key[:2]] += ticks
    return chosen


def freeze(pool, *, cap_inside_opt=False, max_trip_hold_s=180.0):
    directory = fit_directory(cap_inside_opt, max_trip_hold_s)
    cap = fit_budget(cap_inside_opt, max_trip_hold_s)
    run = partial(baseline_job, cap_inside_opt=cap_inside_opt, max_trip_hold_s=max_trip_hold_s)
    plans_by_name = dict(s_0=BASE, s_star=selected_plan(directory))
    common = dict(training_seeds=TRAIN, route_a_service_v2=True, continuation=True,
                  common_tail=tails(), intervention_end=18000, prior=load_prior(continuation=True).sha256,
                  calibration_sha256={file: sha256((pc._calibration_path() / file).read_bytes()).hexdigest()
                                      for file in ('simulator_journeys_v1.json',
                                                   'observation_speed_profiles_v7_v1.npz',
                                                   'segment_runtime_calibration_v7_v4.json')})
    if cap_inside_opt:
        common.update(cap_inside_opt=True, max_trip_hold_s=cap,
                      voting_rule='full feasible activations, highest support then earliest stop')
    path = directory / 's_star_v2.json'
    write(path, dict(json.loads(path.read_text()), **{'contract': common}))
    votes, fixed, options = {}, {}, {}
    runs = pool.map(run, [((s, 1., 'none'), plan, A2, EMPTY)
                                   for plan in plans_by_name.values() for s in TRAIN])
    for name, plan in plans_by_name.items():
        blocks = [next(runs) for s in TRAIN]
        counts = Counter(tuple(k) for _, active in blocks for k in active)
        cells = {k: 60 for k, n in counts.items() if n * 2 >= len(TRAIN)}
        table = FixedFloorTable(feasible_floors(cells, cap, counts), dict(
            common, timetable_sha256=plan.sha256, method='A2_causal_h_H_60_closed_loop',
            design='nominal, no shock, one vote per key per day, absent counts zero, ties qualify',
            votes=[[*k, n] for k, n in sorted(counts.items())], training_runs=[
                dict(metrics=r, activations=len(v), sha256=_digest(v)) for r, v in blocks]))
        votes[name] = pack(table)
        options[name] = overlays(plan, table)
        print(name, 'voting cells', len(table), flush=True)
        if cap_inside_opt:
            for key, candidate in options[name].items():
                if key not in ('zero', 'vote'):
                    options[name][key] = FixedFloorTable(feasible_floors(candidate, cap))
    write(directory / 'F_closed_v2.json', votes)
    jobs = [(cell, plan, P, table) for name, plan in plans_by_name.items()
            for cell in DESIGN for table in options[name].values()]
    results = iter(pool.map(run, jobs))
    for name, plan in plans_by_name.items():
        scores = defaultdict(list)
        for _ in DESIGN:
            for k in options[name]:
                scores[k].append(next(results)[0])
        best, audit = select(scores, scores['zero'])
        print(name, 'overlay', best, audit[best], flush=True)
        fixed[name] = pack(FixedFloorTable(options[name][best], dict(
            common, design=DESIGN, scores=audit, selected=best, method='low_dim_overlay',
            timetable_sha256=plan.sha256, vote_sha256=options[name]['vote'].sha256)))
    write(directory / 'P_s_v2.json', fixed)


def setup():
    engine()
    gc.collect()
    gc.freeze()
    gc.disable()



def frozen(directory=ART):
    p = json.loads((directory / 'P_s_v2.json').read_text())
    f = json.loads((directory / 'F_closed_v2.json').read_text())
    result = {}
    for name, plan in [('s_0', BASE), ('s_star', selected_plan(directory))]:
        result[name] = (plan, unpack(f[name]), unpack(p[name]))
        for table in result[name][1:]:
            if table.provenance['timetable_sha256'] != plan.sha256:
                raise ValueError('floor belongs to a different plan')
    return result


def information(pool, cap=None):
    from .voi_probe import analyze, probe_job
    cells = [(s, d, h) for s, (_, d, h) in zip(PROBES, DESIGN)]
    for group in PANELS.values():
        cells.extend(zip(group, DEMANDS, SHOCKS[1:]))
    jobs = [(cell, plan, table, cap) for plan, _, table in frozen().values() for cell in cells]
    rows = [[], []]
    for i, batch in enumerate(pool.map(probe_job, jobs)):
        rows[i // len(cells)].extend(batch)
        print('Probe', i+1, '/', len(jobs), flush=True)
    return {k: dict(analysis=analyze(r[:60], r[60:]), branches=r)
            for k, r in zip(('s_0', 's_star'), rows)}



# A common fit under the competitive timetable, transported unchanged to s_0.
FIT = tuple(zip(TRAIN, (.75, .75, 1., 1., 1.25, 1.25),
                ('none', 'pulse_early', 'pulse_late', 'speed_drop_primary', 'none', 'speed_drop_primary')))
AUDIT = ((1800, 8), (900, 16), (1800, 16))


def actor_job(job, *, cap_inside_opt=False):
    from .rolling_mpc import RollingMPC
    from .linear_rule import Linear
    from .features import X

    cell, plan, table, cap, continued, kind, config, collect = job
    t0 = perf_counter()
    linear = kind in ('linear', 'placebo', 'matched')
    base_arm = kind in (A0, A1, A2, P, F)
    if linear:
        rule = Linear(config[0], tuple(config[1]))
        live = any(rule.coeff[2:])
        if kind in ('placebo', 'matched'):
            donor = DONORS[plan.sha256, cell[0]]
            unmatched = donor.unmatched
    elif not base_arm:
        mpc = RollingMPC(**config)
    env = start(cell, plan, cap, continued, not base_arm)
    sensed = env.sensors
    if linear and not any(rule.coeff[3:]):
        env.observe_positions = False
    audit = {}
    increments = seconds = 0
    while not env.done:
        if base_arm or (continued and env.clock >= 18000):
            actions = planned(env, kind if base_arm else A1, table, cap_inside_opt=cap_inside_opt)
        else:
            actions = {}
            for key, bus in env.state.items():
                visit = key[0], bus.trip_id, bus.last_station.station_id
                z = sensed.from_headway(env, *visit, env.clock, base(bus), table.get(visit, 0))
                if linear:
                    x = (sensed.live(env, key, z) if any(rule.coeff[3:]) else
                         X(1 - len(bus.passengers)/bus.capacity if live else 0., 0., 0.))
                    if kind == 'placebo':
                        x = donor.shuffle(z, x)
                    actions[key] = rule.act(z, x)
                    if kind == 'matched' and rule.act(z, donor.shuffle(z, x)) != actions[key]:
                        raise RuntimeError('placebo diverged under zero innovation coefficients')
                else:
                    if z.remaining < 1 or mpc.handover(z):
                        actions[key] = mpc.act(z, None)
                        continue
                    corridor = sensed.corridor(env if mpc.live else None, key, z, live=mpc.live)
                    actions[key] = mpc.act(z, corridor)
                    if collect and config.get('horizon', 900) == 900 and config.get('beam', 8) == 8:
                        stratum = ('early' if z.stop < 2 else 'shock_window' if 6300 <= z.now < 9300
                                   else 'shared' if sensed.alternatives[z.line, z.stop] else 'middle')
                        if z.now >= 3600 and stratum not in audit:
                            audit[stratum] = [actions[key]] + [
                                RollingMPC(mpc.live, h, b, mpc.price, reserve=mpc.reserve,
                                           reserve_s=mpc.reserve_s).solve(z, corridor).actions[0]
                                for h, b in AUDIT]
        env.advance(actions)
    row = score(env, collect)
    if cap_inside_opt:
        audit_budget(env, row)
        row['fallbacks'] = 0 if base_arm or linear else mpc.fallbacks
    if collect:
        for item in env.resource_mask.log:
            extra = math.ceil(item['projected_hold']) - math.ceil(item['feasible_baseline'])
            increments += int(extra > 0)
            seconds += extra
        row.update(increments=increments, extra_seconds=seconds,
                   max_spent=max(env.resource_mask.spent.values()), runtime=perf_counter()-t0)
        if kind in ('placebo', 'matched'):
            row['unmatched'] = donor.unmatched - unmatched
        if not base_arm and not linear:
            row.update(audit=audit, latency=mpc.stats(),
                       latency_us=np.rint(np.asarray(mpc.latencies)*1000).astype(np.int32))
    return row


def train_linear(pool):
    from .linear_rule import Linear, search
    plan, _, table = frozen()['s_star']
    cache = {}

    def evaluate(proposals):
        new = list(dict.fromkeys(rule for rule in proposals.values() if rule not in cache))
        jobs = [(cell, plan, table, None, True, 'linear', (rule.anchor, rule.coeff), False)
                for rule in new for cell in FIT]
        runs = iter(pool.map(actor_job, jobs))
        for rule in new:
            cache[rule] = [next(runs) for _ in FIT]
        print('Linear candidates', len(cache), flush=True)
        return {k: cache[rule] for k, rule in proposals.items()}

    refs = evaluate({P: Linear()})[P]
    models = search(evaluate, refs)
    result = dict(design=FIT, plan=plan.sha256, linear={})
    for (anchor, live), (rule, trace) in models.items():
        name = ('L_lin' if live else 'L0_lin') + ('_b' if anchor == 'b' else '')
        result['linear'][name] = dict(anchor=rule.anchor, coeff=rule.coeff, trace=trace)
        print(name, rule, flush=True)
    return result


# Wall-clock preemption on a shared host must not choose a different action
# in an offline refit. Keep the historical 100 ms limit in the default path.
REFIT_TIMEOUT_MS = 60000.
MPC_GRID = (*product((0., 5., 15.), (2, 4, 6), (0,)),
            *product((0.,), (8, 10, 12), (0,)), *product((0.,), (0,), (3600, 5400, 7200)))


def train_mpc(pool, configs=MPC_GRID, *, cap_inside_opt=False, max_trip_hold_s=180.0):
    """Select on six training days only, with the same grid and masks per twin."""
    directory = fit_directory(cap_inside_opt, max_trip_hold_s)
    plan, _, table = frozen(directory)['s_star']
    twins = ('L0_MPC', 'L_MPC')
    configs = tuple(configs)
    budgets = (max_trip_hold_s,) if cap_inside_opt else (None, 180)
    cases = list(product(budgets, FIT))
    run = partial(actor_job, cap_inside_opt=cap_inside_opt)
    controls = list(pool.map(run, [
        (cell, plan, table, cap, True, P, None, False) for cap, cell in cases]))
    result = dict(prices={}, reserves={}, reserves_s={}, mpc_search={})
    for arm in twins:
        scores = []
        jobs = []
        for price, reserve, reserve_s in configs:
            config = dict(live=arm == 'L_MPC', price=price, reserve=reserve, reserve_s=reserve_s)
            if cap_inside_opt:
                config['timeout_ms'] = REFIT_TIMEOUT_MS
            jobs.extend((cell, plan, table, cap, True, 'mpc', config, False) for cap, cell in cases)
        results = iter(pool.map(run, jobs))
        for price, reserve, reserve_s in configs:
            rows = [next(results) for _ in cases]
            guard = []
            for cap, demand in product(budgets, DEMANDS):
                ids = [i for i, (c, cell) in enumerate(cases) if cap == c and cell[1] == demand]
                delta = {k: mean(rows[i][k] - controls[i][k] for i in ids)
                         for k in ('Y', 'interior', 'background', 'R24', 'Rfinal')}
                guard.append(dict(cap=cap, demand=demand, **delta))
            excess = max([0.] + [g[k] - 5 for g in guard for k in ('background', 'interior')])
            scores.append(dict(price=price, reserve=reserve, reserve_s=reserve_s, excess=excess,
                               guard=guard, **summarize(rows)))
            if cap_inside_opt:
                scores[-1].update(max_spent=max(r['max_spent'] for r in rows),
                                  projections=sum(r['projections'] for r in rows),
                                  fallbacks=sum(r['fallbacks'] for r in rows))
                if scores[-1]['fallbacks']:
                    raise RuntimeError('MPC fallback in offline capped fit')
            print('MPC train', arm, price, reserve, reserve_s, scores[-1]['Y'], excess, flush=True)
        selected = min(scores, key=lambda r: (r['excess'], r['Y']))
        result['prices'][arm] = selected['price']
        result['reserves'][arm] = selected['reserve']
        result['reserves_s'][arm] = selected['reserve_s']
        result['mpc_search'][arm] = scores
    return result


def train(pool):
    result = dict(train_linear(pool), **train_mpc(pool))
    path = ART / 'P_s_v2.json'
    write(path, dict(json.loads(path.read_text()), policies=result))
    return result


DONORS = {}


def make_donor(job):
    from .features import Placebo
    plan, table, seed = job
    env = start((seed, 1., 'none'), plan, observe=True)
    donor = Placebo()
    while env.clock < 18000:
        for key, bus in env.state.items():
            z = env.sensors.from_headway(env, *key, bus.last_station.station_id, env.clock, base(bus))
            donor.record(z, env.sensors.live(env, key, z))
        env.advance(planned(env, P, table))
    return donor


def donors(pool):
    jobs = [(plan, table, 9811+i) for plan, _, table in frozen().values() for i in range(6)]
    days = (*PANELS['A'], *PANELS['B'])
    for (plan, _, seed), donor in zip(jobs, pool.map(make_donor, jobs)):
        DONORS[plan.sha256, days[seed-9811]] = donor


def regimes():
    for continued, cap in product((True, False), (None, 180)):
        for name, (plan, vote, table) in frozen().items():
            for panel, seeds in PANELS.items():
                for cell in product(seeds, DEMANDS, SHOCKS if continued else ('none',)):
                    yield dict(plan=name, panel=panel, continued=continued, cap=cap,
                               seed=cell[0], demand=cell[1], shock=cell[2]), (cell, plan, vote, table)


def base_jobs():
    for meta, (cell, plan, vote, table) in regimes():
        for arm, overlay in [(A0, EMPTY), (A1, EMPTY), (A2, EMPTY), (P, table), (F, vote)]:
            if arm == F and vote.floors == table.floors:
                continue
            yield dict(meta, arm=arm), (cell, plan, overlay, meta['cap'], meta['continued'],
                                        arm, None, True)


def run_jobs(pools, jobs):
    """Independent day panels can run concurrently, each with ten workers."""
    runs = [(meta, pools[int(meta['panel'] == 'B') % len(pools)].submit(actor_job, job))
            for meta, job in jobs]
    for i, (meta, future) in enumerate(runs):
        if i % 50 == 0:
            print('Episode', i, '/', len(runs), flush=True)
        yield dict(meta, **future.result())


def fixed_evaluation(pools):
    identical = {k: v.floors == p.floors for k, (_, v, p) in frozen().items()}
    rows = []
    for row in run_jobs(pools, base_jobs()):
        rows.append(row)
        if row['arm'] == P and identical[row['plan']]:
            rows.append(dict(row, arm=F))
    return rows



def mpc_jobs(fitted):
    for meta, (cell, plan, _, table) in regimes():
        # Replay all 72 matched crossings per schedule, budget and twin.
        audit = meta['continued']
        for name, price in fitted['prices'].items():
            for h, b in ((900, 8), *(AUDIT if audit else ())):
                config = dict(live=name == 'L_MPC', price=price, horizon=h, beam=b,
                              reserve=fitted['reserves'][name], reserve_s=fitted['reserves_s'][name])
                yield dict(meta, arm=name, horizon=h, beam=b), (
                    cell, plan, table, meta['cap'], meta['continued'], 'mpc', config, True)


def collect_mpc(pools, fitted, jobs=None):
    rows, latencies = [], defaultdict(list)
    for r in run_jobs(pools, mpc_jobs(fitted) if jobs is None else jobs):
        key = (r['arm'], r['horizon'], r['beam'], r['cap'], r['continued'])
        us = r.pop('latency_us')
        latencies[key].append(us)
        rows.append(r)
    latency = []
    for (arm, h, b, cap, cont), chunks in latencies.items():
        values = np.concatenate(chunks)
        latency.append(dict(arm=arm, horizon=h, beam=b, cap=cap, continued=cont,
                            n=len(values), ms=(np.percentile(values, [50, 95, 99])/1000).tolist()))
    return dict(rows=rows, latency=latency)


def checkpoint(**kwargs):
    path = OUTPUT.with_suffix('.json')
    prior = json.loads(path.read_text()) if path.exists() else {}
    write(path, dict(prior, **kwargs))



def rules(fitted):
    from .linear_rule import Linear
    result = {arm: Linear(row['anchor'], tuple(row['coeff']))
              for arm, row in fitted['linear'].items()}
    for k in (1, 2, 3):
        result[f'x{k}_only'] = result['L_lin'].ablate(k)
    result['Placebo_lin'] = result['L_lin']
    return result


KEYS = ('plan', 'continued', 'cap', 'seed', 'demand', 'shock')


def cell_key(row):
    return tuple(row[k] for k in KEYS)


def linear_evaluation(pools, fitted, caps=(None, 180)):
    """Execute distinct action maps once per cell. Preserve all named contrasts."""
    aliases = {}
    policies = rules(fitted)
    unique = {}
    matched = not any(policies['L_lin'].coeff[3:])
    for arm, policy in policies.items():
        if arm == 'Placebo_lin':
            if matched and 'L_lin' not in aliases:
                aliases[arm] = 'L_lin'
            continue
        if not any(policy.coeff):
            aliases[arm] = P if policy.anchor == P else A1
        elif policy in unique:
            aliases[arm] = unique[policy]
        else:
            unique[policy] = arm

    def jobs():
        for meta, (cell, plan, _, table) in regimes():
            if meta['cap'] not in caps:
                continue
            for arm, rule in policies.items():
                if arm not in aliases:
                    kind = 'placebo' if arm == 'Placebo_lin' else 'linear'
                    if arm == 'L_lin' and 'Placebo_lin' in aliases:
                        kind = 'matched'
                    yield dict(meta, arm=arm), (
                        cell, plan, table, meta['cap'], meta['continued'], kind,
                        (rule.anchor, rule.coeff), True)

    return dict(rows=list(run_jobs(pools, jobs())), aliases=aliases)


def assemble(checkpoint):
    """Verify every named crossing and restore algebraically identical arms."""
    raw = checkpoint['fixed'] + checkpoint['linear']['rows']
    index = defaultdict(dict)
    controls = {}
    for row in raw + checkpoint['mpc']['rows']:
        key = cell_key(row)
        if row.get('horizon', 900) != 900 or row.get('beam', 8) != 8:
            continue
        if row['arm'] in index[key]:
            raise ValueError('duplicate cell')
        if row['cap'] and row['max_spent'] > row['cap']:
            raise ValueError('trip budget exceeded')
        index[key][row['arm']] = row
        if row['arm'] == P:
            controls[key] = row
    assert len(index) == 360 and len(controls) == len(index)
    for key, cell in index.items():
        for alias, original in checkpoint['linear']['aliases'].items():
            cell[alias] = dict(cell[original], arm=alias)
        if len({r['N'] for r in cell.values()}) != 1 or set(cell) != set(ARMS):
            raise ValueError(f'unpaired evaluation {key}')
    return index


ARMS = (A0, A1, A2, F, P, 'L0_lin', 'L_lin', 'Placebo_lin', 'L0_MPC', 'L_MPC',
        'L0_lin_b', 'L_lin_b', 'x1_only', 'x2_only', 'x3_only')
METRICS = ('Y', 'W', 'V', 'interior', 'background', 'R24', 'Rfinal', 'hours', 'K',
           'unfinished', 'extra_seconds', 'increments')


def averages(rows):
    return {k: mean(r[k] for r in rows) if rows[0][k] is not None else None for k in METRICS}


def differences(row, ref):
    return {k: row[k]-ref[k] if row[k] is not None else None for k in METRICS}


def summary(index, selections):
    """Equal-weight day x demand x shock means over matched plans and arms."""
    tables, gains = {}, []
    for s in ('s_0', 's_star'):
        cases = [index[(s, *k)] for k in selections]
        table = {arm: averages([r[arm] for r in cases]) for arm in ARMS}
        tables[s] = table
        for arm, row in table.items():
            row['vs_P'] = differences(row, table[P])
        for family in ('lin', 'MPC', 'lin_b'):
            live, twin = table['L_'+family], table['L0_'+family]
            gains.append(dict(plan=s, family=family, G_overlay=table[A1]['Y']-table[P]['Y'],
                              G_live=twin['Y']-live['Y'], G_net=table[P]['Y']-live['Y'],
                              G_learn=None, live_vs_twin=differences(live, twin)))
    for gain in gains:
        gain['G_plan'] = tables['s_0'][A1]['Y'] - tables['s_star'][A1]['Y']
    return dict(n_pairs=len(selections), gains=gains, tables=tables)


def grouped(index):
    subsets = defaultdict(list)
    for s, *key in index:
        if s != 's_star':
            continue
        cont, cap, day, d, h = key
        label = ('continued' if cont else 'finite') + ('_180' if cap else '')
        panel = 'A' if day in PANELS['A'] else 'B'
        for suffix in ('', '_'+panel):
            subsets[label+suffix].append(key)
        if cont:
            for subgroup in (str(d), h, str(day)):
                subsets[label+'_'+subgroup].append(key)
    return {name: summary(index, cells) for name, cells in subsets.items()}


def latency_audit(mpc):
    result = []
    for timing in mpc['latency']:
        rows = [r for r in mpc['rows'] if all(r[k] == timing[k] for k in
                ('arm', 'cap', 'continued', 'horizon', 'beam'))]
        def weighted(k):
            return sum(r['latency'][k] * r['latency']['decisions'] for r in rows) / timing['n']
        handovers = sum(r['latency']['handovers'] for r in rows)
        result.append(dict(timing, episodes=len(rows), max_s=max(r['runtime'] for r in rows),
                           mean_s=mean(r['runtime'] for r in rows),
                           multi=weighted('multistage_fraction'), fallback=weighted('fallback_rate'),
                           handovers=handovers, handover_fraction=handovers / timing['n']))
    return result


def stability_audit(index, mpc):
    results = []
    for plan, cap in product(('s_0', 's_star'), (None, 180)):
        keys = [k for k in index if k[:3] == (plan, True, cap)]
        if len(keys) != 72:
            raise ValueError('incomplete continued base panel')
        expected = set(product(keys, ('L0_MPC', 'L_MPC')))
        for i, (h, b) in enumerate(AUDIT, 1):
            sample = [r for r in mpc['rows'] if r['plan'] == plan and r['horizon'] == h
                      and r['beam'] == b and r['cap'] == cap]
            if (len(sample) != len(expected) or {(cell_key(r), r['arm']) for r in sample} != expected
                    or any(r['N'] != index[cell_key(r)][P]['N'] or r['censored_trips']
                           or (cap and r['max_spent'] > cap) for r in sample)):
                raise ValueError('invalid or unpaired MPC replay')
            base = {arm: mean(index[k][arm]['Y'] for k in keys) for arm in ('L0_MPC', 'L_MPC', P)}
            doubled = {arm: mean(r['Y'] for r in sample if r['arm'] == arm)
                       for arm in ('L0_MPC', 'L_MPC')}
            doubled[P] = base[P]
            shift = {arm: doubled[arm] - base[arm] for arm in doubled if arm != P}
            changed = sorted(base, key=base.get) != sorted(doubled, key=doubled.get)
            cases = defaultdict(list)
            for k, cell in index.items():
                if k[0] == plan and k[1] and k[2] == cap:
                    for arm in ('L0_MPC', 'L_MPC'):
                        for band, decisions in cell[arm]['audit'].items():
                            cases[arm, band].append(int(decisions[i] != decisions[0]))
            disagreement = {f'{a}_{band}': dict(n=len(v), changed=sum(v)) for (a, band), v in cases.items()}
            results.append(dict(plan=plan, cap=cap, horizon=h, beam=b, n=len(keys), cost=base, doubled=doubled,
                                delta=shift, ranking_changed=changed, disagreement=disagreement,
                                stable=not changed and max(map(abs, shift.values())) <= 2))
    return results



def screen_gate(groups, voi, stability, cap=None):
    """Development point criteria. No inferential release or learned controller."""
    regime = 'continued' if cap is None else 'continued_180'
    passes = {}
    for plan in ('s_0', 's_star'):
        probes = voi[plan]['analysis']
        check = {kind: all(probes[kind]['external'][panel]['V_fitted'] > 0 for panel in PANELS)
                 for kind in ('single', 'joint')}
        stable = all(r['stable'] for r in stability if r['plan'] == plan and r['cap'] == cap)
        for family in ('lin', 'MPC'):
            arm, twin = 'L_'+family, 'L0_'+family
            overall = groups[regime]['tables'][plan]
            gain = next(g for g in groups[regime]['gains']
                        if g['family'] == family and g['plan'] == plan)
            guard = {}
            for ref in (P, twin):
                gaps = {}
                for demand in DEMANDS:
                    t = groups[f'{regime}_{demand}']['tables'][plan]
                    gaps[demand] = differences(t[arm], t[ref])
                harm = max(v[k] for v in gaps.values() for k in ('Y', 'interior', 'background'))
                loss = max(-v[k] for v in gaps.values() for k in ('R24', 'Rfinal'))
                guard[ref] = dict(per_demand=gaps, max_harm=harm, max_loss_pp=loss,
                                  passed=harm <= 5 and loss <= .1, strict_non_degradation=loss <= 0)
            control_gain = gain['G_net'] >= 10
            sensor_gain = gain['G_live'] >= 10
            info = any(check.values())
            eligible = (info and (control_gain or sensor_gain) and all(v['passed'] for v in guard.values())
                        and (stable or family == 'lin'))
            passes[plan+'_'+family] = dict(
                information=check, thresholds=dict(net=control_gain, live=sensor_gain),
                protected=guard, stable=stable if family == 'MPC' else None,
                full_clearance=overall[arm]['unfinished'] == 0, eligible=eligible)
    verdict = 'GO' if any(passes['s_star_'+f]['eligible'] for f in ('lin', 'MPC')) else 'NO-GO'
    return dict(verdict=verdict, criteria=passes)


def report(data):
    index = assemble(data)
    groups = grouped(index)
    stability = stability_audit(index, data['mpc'])
    latency = latency_audit(data['mpc'])
    from .voi_probe import analyze
    for experiment in (*data['voi'].values(), *data['voi_180'].values()):
        branches = experiment['branches']
        experiment['analysis'] = analyze(branches[:60], branches[60:])
    gate = screen_gate(groups, data['voi'], stability)
    capped_gate = screen_gate(groups, data['voi_180'], stability, 180)
    fitted = json.loads((ART / 'P_s_v2.json').read_text())['policies']
    # Retain the latency-constrained policy as evaluated. Quantify any
    # machine-dependent welfare change separately on the identical day.
    replays = []
    for row in data['mpc']['rows']:
        if not row['latency']['fallback_rate']:
            continue
        plan, _, table = frozen()[row['plan']]
        cell = (row['seed'], row['demand'], row['shock'])
        params = dict(price=fitted['prices'][row['arm']], live=row['arm'] == 'L_MPC',
                      reserve=fitted['reserves'][row['arm']], reserve_s=fitted['reserves_s'][row['arm']],
                      horizon=row['horizon'],
                      beam=row['beam'], timeout_ms=math.inf)
        replay = actor_job((cell, plan, table, row['cap'], row['continued'], 'mpc', params, True))
        replays.append(dict({k: row[k] for k in (*KEYS, 'arm', 'horizon', 'beam')},
                            with_timeout=row['Y'], unlimited=replay['Y'],
                            effect=differences(row, replay)))
    columns = ('N', *METRICS, 'censored_trips', 'max_spent', 'runtime')
    raw = [dict(zip(KEYS, k), panel=cell[P]['panel'],
                arms=[[cell[a][field] for field in columns] for a in ARMS])
           for k, cell in index.items()]
    output = dict(
        gate=gate, gate_180=capped_gate, design=dict(panels=PANELS, probe_days=PROBES, training=FIT,
                               seeds_independent='day, all sibling demands and shocks kept together',
                               demands=DEMANDS, shocks=SHOCKS, weights='equal cells, then equal days',
                               primary='continued, s_star, uncapped', route_a_service_v2=True,
                               clock='entries [0,18000) and [18000,25200), drain to 28800',
                               deadline='departed IDs at tick 24000, intersected with each cohort',
                               observation_speed_demand=1., tail_sha256=_digest(dict(frozen_tail_launches())),
                               continuation_control=A1, max_trip_hold_s=[None, 180],
                               boundary='no-shock finite operation through 24000',
                               score='2W+V per core entry through horizon, unresolved retained',
                               completion_unit='percent', delta_unit='percentage points',
                               welfare_unit='seconds per passenger', resource_unit='active bus-hours',
                               G_learn='Unavailable. No RL policy has been trained or evaluated.',
                               placebo_unmatched=sum(r.get('unmatched', 0) for r in data['linear']['rows']),
                               placebo_donors=list(range(9811, 9817)),
                               duplicate_linear=data['linear']['aliases']),
        baseline=dict(commit='bc1490c7', artifacts=BASELINE_SHA256),
        artifacts={path.name: sha256(path.read_bytes()).hexdigest()
                   for path in sorted(ART.glob('*_v2.json'))},
        voi=data['voi'], voi_180=data['voi_180'], groups=groups, stability=stability, latency=latency, timeout_replays=replays,
        trial_order=ARMS, trial_columns=columns, trials=raw,
        audit_trials=[{key: r[key] for key in (*KEYS, 'arm', 'horizon', 'beam', 'N',
                                                'Y', 'interior', 'background', 'R24', 'Rfinal',
                                                'K', 'hours', 'max_spent', 'censored_trips')}
                      for r in data['mpc']['rows'] if (r['horizon'], r['beam']) in AUDIT])
    md = markdown(output, fitted)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix('.md').write_text(md, encoding='utf-8')
    write(OUTPUT.with_suffix('.json'), output)
    for label, decision in [('continued', gate), ('continued_180', capped_gate)]:
        print(label, decision['verdict'], flush=True)
        for row in groups[label]['gains']:
            print({k: v for k, v in row.items() if k != 'live_vs_twin'})


def fmt(x):
    return '—' if x is None else f'{x:.6f}'


def md_table(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|'+'---|'*len(header),
            *['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows], '']


def cap_comparison(output):
    """Show why net gains can change sign under a common trip budget."""
    def paired(row, field, reference):
        j = output['trial_columns'].index(field)
        arms = output['trial_order']
        return row['arms'][arms.index('L_MPC')][j] - row['arms'][arms.index(reference)][j]

    results = []
    for demand in DEMANDS:
        cases = [r for r in output['trials'] if r['plan'] == 's_star' and r['continued']
                 and r['demand'] == demand and r['cap'] == 180]
        results.append([demand, fmt(-mean(paired(r, 'Y', 'L0_MPC') for r in cases)),
                        fmt(-mean(paired(r, 'Y', P) for r in cases)),
                        *[fmt(mean(paired(r, k, P) for r in cases))
                          for k in ('interior', 'background', 'R24', 'Rfinal', 'K', 'hours')]])
    return md_table(['Demand', 'G_live', 'G_net', 'ΔInterior', 'ΔBackground', 'ΔR24 pp',
                     'ΔRfinal pp', 'ΔK', 'Δhours'], results)


def markdown(output, fitted):
    groups = output['groups']
    gate = output['gate']
    schedule = json.loads((ART / 's_star_v2.json').read_text())
    frozen_plans = frozen()
    main = groups['continued']
    lookup = {r['family']: r for r in main['gains'] if r['plan'] == 's_star'}
    arm_costs = main['tables']['s_star']
    core = arm_costs[P]
    capped = groups['continued_180']['tables']['s_star']
    net = capped[P]['Y'] - capped['L_MPC']['Y']
    delta = capped['L_MPC']['vs_P']
    high = [groups[label + '_1.25']['tables']['s_star']['L_MPC']['vs_P']
            for label in ('continued', 'continued_180')]
    checks = output['stability']
    max_shift = max(abs(x) for r in checks for x in r['delta'].values())

    def gain_sentence(key, name):
        gain = lookup[key]
        def comparison(value):
            return f"{abs(value):.3f} s/pax " + ('less' if value >= 0 else 'more')
        return (f"{name} cost {comparison(gain['G_live'])} than its refitted twin "
                f"and {comparison(gain['G_net'])} than the plan.")

    text = [
        '# Changsha fast control opportunity screen', '',
        f"**Pilot 1C on s_star is {gate['verdict']} uncapped and "
        f"{output['gate_180']['verdict']} with the 180 s cap.** This is a fast-model development screen. "
        "Independent SUMO transfer and formal equivalence remain separate requirements.", '',
        f"Under s_star, the planned controller averaged {core['Y']:.3f} s/pax, "
        f"{core['hours']:.3f} active bus-hours and {core['Rfinal']:.3f}% core completion. "
        + gain_sentence('lin', 'The linear policy') + ' ' + gain_sentence('MPC', 'MPC')
        + ' '
        + ('At least one information probe passed both transfer panels.' if any(
            gate['criteria']['s_star_MPC']['information'].values()) else
           'Neither probe produced positive information value on both transfer panels.'), '',
        f"At 1.25× demand on s_star, live MPC changed background cost by "
        f"{high[0]['background']:+.3f} s/pax uncapped and {high[1]['background']:+.3f} capped "
        f"relative to the respective plans. Interior changes were {high[0]['interior']:+.3f} "
        f"and {high[1]['interior']:+.3f} s/pax. The capped net gain across all demands was "
        f"{net:+.3f} s/pax against a 10 s/pax development threshold.", '',
        f"Across both schedules and budgets, {sum(r['stable'] for r in checks)}/{len(checks)} "
        f"doubled-setting checks passed. The largest absolute change in mean cost was "
        f"{max_shift:.6f} s/pax. There were {sum(r['ranking_changed'] for r in checks)} "
        "reversals in the ordering of mean costs.", '',
        "Primary estimates weight the three demands, four shock conditions and six days equally. "
        "Panel A uses days 9921–9923 and B uses 9931–9933. Demand and shock variants on the "
        "same day are paired observations. The unit of replication is the day.", '',
        "Under continued operations all policies hand control to raw h_H at 18,000 s. "
        "The 389 core slots are followed by 144 common slots through 25,200 s and a drain to 28,800 s. "
        "Background entries bootstrap the last unshocked hour twice. The pulses stay inside the "
        "original [3600,10800) band. The finite comparison has no new service or demand after "
        "the core window and retains its own controller to 24,000 s.", '',
        "Y° is (2W + riding time) per core entry in seconds. Reported R values are physical completion "
        "percentages for those same entries. Incomplete journeys accrue costs through the accounting "
        "horizon. They remain in the denominator. The estimates are horizon-censored wherever R is below "
        "100%. No post-horizon rescue or residual penalty is assumed.", '',
        "The deadline uses the exact departed-ID intersection at tick 24,000 for each cohort. "
        "Speed profiles always use the nominal demand index. Each reset clears the previous "
        "passenger tape and rebuilds its seeded background. The shared tail comes from "
        "`frozen_tail_launches()`. The separate [block 9101 replay](changsha_b9101_fast_counterpart.json) "
        "uses the sentinel XML passenger tapes and the original timetable.", '',
        '## What changed with a 180-second trip budget', '',
        f"On s_star the cap changed planned cost by {capped[P]['Y'] - core['Y']:+.3f} s/pax "
        f"and live MPC cost by {capped['L_MPC']['Y'] - arm_costs['L_MPC']['Y']:+.3f} s/pax. "
        f"The capped MPC net gain was {net:+.3f} s/pax. Background cost changed by "
        f"{delta['background']:+.3f} s/pax against the capped plan. The cap changes the relative "
        "strength of the comparator. The information probes and doubled-setting stability tests "
        "cover both budgets. Below, gains favor MPC when positive. Deltas compare live "
        "MPC with the matching capped plan.", '']
    text += cap_comparison(output)
    text += ['## Paired gains in seconds per core passenger', '',
        "Positive gains favor the indicated change. Plan compares A1 on s_0 with A1 on s_star. "
        "Overlay compares A1 with P_s. Live compares the refitted twin with its live counterpart. "
        "Net compares P_s with the live policy. Learn would compare MPC with RL. It is unmeasured. "
        "lin_b changes the linear anchor to the feasible raw headway command.", '']
    names = ['continued', 'continued_A', 'continued_B', 'continued_180', 'continued_180_A', 'continued_180_B', 'continued_none',
             'finite', 'finite_180']
    text += md_table(['Regime', 'Plan', 'Family', 'G_plan', 'G_overlay', 'G_live', 'G_net', 'G_learn'],
                     [[n, row['plan'], row['family'], *[fmt(row[k]) for k in (
                         'G_plan', 'G_overlay', 'G_live', 'G_net', 'G_learn')]]
                      for n in names for row in groups[n]['gains']])
    text += ['## Value of observations', '',
             'The four whole-day folds on 9851–9862 each hold out one shock condition because '
             'the balanced design cycles through four conditions. The LOO sensitivity holds out '
             'just one day at a time. Each day has four equal-weight singles '
             'and one consecutive-stop pair. Prefixes are the first qualifying visits after seeded '
             'thresholds for early timing, the shock window, shared capacity and ordinary mid-route '
             'service. The joint probe precommits both releases or both 60 s commands, with raw b '
             'when distinct. A missing second trigger receives no substitute intervention. '
             'Restored no-op suffixes matched uninterrupted resource, trip and leg traces.', '',
             'V is the signed out-of-fold saving of the live ridge decision map over the restricted '
             'map, per intervention in s/pax. The clairvoyant ceiling uses realized fork outcomes '
             'and cannot be deployed. Transfer A and B apply both maps refit on all 12 probe blocks '
             'to three independent days each, pairing rising demands with early, late and speed shocks. '
             'These values cannot be multiplied by the number of decisions.', '']
    text += md_table(['Cap', 'Plan', 'Probe', 'N', 'V fitted', 'LOO', 'Clairvoyant ceiling', 'Transfer A', 'Transfer B'],
                     [[cap, plan, kind, r['n'], fmt(r['V_fitted']), fmt(r['leave_one_day_out']['V_fitted']),
                       fmt(r['clairvoyant_ceiling']),
                       *[fmt(r['external'][p]['V_fitted']) for p in PANELS]]
                      for cap, evidence in [('—', output['voi']), (180, output['voi_180'])]
                      for plan, entry in evidence.items() for kind in ('single', 'joint')
                      for r in [entry['analysis'][kind]]])
    text += ['## Guardrails', '',
             'The development gate requires a positive fitted transfer estimate in both panels for '
             'one probe type, pooled net or live gain of at least 10 s/pax, and at most 5 s/pax harm '
             'to core, interior and background per demand with at most 0.10 percentage points of '
             'completion loss at either deadline. Both plan and twin are checked. MPC must also pass '
             'the paired stability audit. A claim of 10 from sensing specifically requires G_live ≥ 10.', '']
    text += md_table(['Cap', 'Policy', 'Single positive twice', 'Joint positive twice', 'Net ≥10', 'Live ≥10',
                      'Guardrails', 'Strict completion', 'Stable', 'Clearance', 'Eligible'],
                     [[cap, policy, entry['information']['single'], entry['information']['joint'],
                       entry['thresholds']['net'], entry['thresholds']['live'],
                       all(g['passed'] for g in entry['protected'].values()),
                       all(g['strict_non_degradation'] for g in entry['protected'].values()),
                       entry['stable'] if entry['stable'] is not None else '—',
                       entry['full_clearance'], entry['eligible']]
                      for cap, decision in [('—', gate), (180, output['gate_180'])]
                      for policy, entry in decision['criteria'].items()])
    text += md_table(['Cap', 'Policy', 'Reference', 'Demand', 'ΔY°', 'ΔInterior', 'ΔBackground', 'ΔR24 pp',
                      'ΔRfinal pp', 'ΔK', 'Δhours'],
                     [[cap, policy, ref, d, *[fmt(row[k]) for k in
                        ('Y', 'interior', 'background', 'R24', 'Rfinal', 'K', 'hours')]]
                      for cap, decision in [('—', gate), (180, output['gate_180'])]
                      for policy, entry in decision['criteria'].items()
                      for ref, guard in entry['protected'].items() for d, row in guard['per_demand'].items()])

    text += ['### Absolute results by demand', '',
             'All three policies in a row group use the same plan, mask and 24 day–shock pairs. '
             'Interior entries fall in [3600,10800) and background entries in [18000,25200).', '']
    text += md_table(['Cap', 'Plan', 'Demand', 'Arm', 'Core Y°', 'Interior', 'Background',
                      'R24 %', 'Rfinal %', 'K min', 'Hours'],
                     [[cap, plan, d, arm, *[fmt(t[arm][k]) for k in
                        ('Y', 'interior', 'background', 'R24', 'Rfinal', 'K', 'hours')]]
                      for cap, group in [('—', 'continued'), (180, 'continued_180')]
                      for plan, d in product(('s_0', 's_star'), DEMANDS)
                      for t in [groups[f'{group}_{d}']['tables'][plan]]
                      for arm in (P, 'L0_MPC', 'L_MPC')])
    text += ['## Operating costs and service', '',
             'The interior and background columns show changes from P_s under the same plan and '
             'mask. Positive changes mean harm. W and V are unweighted seconds of waiting and riding. '
             'K is the mean daily minimum path cover with 300 s recovery and zero deadhead on the '
             'same line or opposite directions. This retrospective lower bound does not enforce a '
             'fixed fleet. Hours cover active trips only. Continued trials require every trip to '
             'retire. In finite service a trip still active at the horizon has no '
             'possible outgoing match and contributes hours to the horizon. The optional mask debits '
             'up to 180 discretionary seconds per trip including any common tail control.', '']
    for n in names:
        text += [f'### {n}', '']
        text += md_table(['Plan', 'Arm', 'Y°', 'W', 'V', 'ΔInterior', 'ΔBackground', 'R24 %',
                          'Rfinal %', 'Unfinished', 'K min', 'Hours'],
                         [[plan, arm, fmt(r['Y']), fmt(r['W']), fmt(r['V']),
                           fmt(r['vs_P']['interior']), fmt(r['vs_P']['background']),
                           *[fmt(r[k]) for k in ('R24', 'Rfinal', 'unfinished', 'K', 'hours')]]
                          for plan, table in groups[n]['tables'].items() for arm, r in table.items()])
    text += ['## MPC audit', '',
             'The fluid model propagates the subject, scheduled or observed neighbors and compatible '
             'services through up to three boarding stops. Eight common rate, travel and neighbor '
             'scenarios are averaged before pruning. Only the first command is executed. The terminal '
             'value follows the next service even beyond H, then prices residual queues using '
             'a half-headway allowance. H limits decision readiness. Previously an ETA cutoff and '
             'an H-dependent residual penalty repriced even unchanged service when H doubled.', '',
             'A local controller can shorten late trips and leave longer gaps at the change of '
             'controller. The downstream cost uses the curvature of two adjacent fluid waiting '
             'triangles around the feasible planned release. Its weight decays exponentially with '
             'remaining headways before a protected approach to handover. When the nominal route '
             'finish plus the train-selected reserve reaches 18,000 s, the controller follows '
             'the projected P_s command. This uses only the schedule, clock, mask and nominal rates. '
             'The reserve is disabled in finite service. H and beam do not change this boundary.', '',
             'The doubled settings replay all 72 continued cases per plan, budget and arm, '
             'including both panels and every demand and shock combination. '
             'A change above 2 s/pax for either twin or a rank reversal among P_s and both MPC arms '
             'fails the audit. The rank check compares means over all 72 paired cases. '
             'Decision disagreement samples up to four strata on original histories with active '
             'optimization. It excludes exhausted budgets and planned handovers.', '']
    text += md_table(['Cap', 'Plan', 'H', 'Beam', 'ΔL0', 'ΔL', 'Ranking changed', 'Changed commands', 'Stable'],
                     [[r['cap'] or '—', r['plan'], r['horizon'], r['beam'], fmt(r['delta']['L0_MPC']),
                       fmt(r['delta']['L_MPC']), r['ranking_changed'],
                       f"{sum(v['changed'] for v in r['disagreement'].values())}/"
                       f"{sum(v['n'] for v in r['disagreement'].values())}", r['stable']]
                      for r in output['stability']])
    text += ['Solver times exclude observation extraction, rounded to microseconds before pooling. '
             'A 100 ms timeout returns the projected plan. Multi-stage counts require at least two '
             'controllable stages reached under every forecast scenario. The handover share counts '
             'pre-18,000 decisions following P_s during the reserve window over all decisions '
             'including exhausted budgets. The 12-headway reserve can reach four hours on a '
             '1,200-second line. Such extensive use of the plan limits the scope of the stability '
             'result. Episode runtimes include '
             'reset, observation, score, and decision audits where applicable.', '']
    text += md_table(['Operations', 'Trip cap', 'Arm', 'H', 'Beam', 'Decisions', 'p50 ms', 'p95 ms',
                      'p99 ms', 'Multi-stage %', 'Handovers', 'Handover %', 'Fallback %', 'Mean s', 'Max s'],
                     [['Continued' if r['continued'] else 'Finite', r['cap'] or '—', r['arm'],
                       r['horizon'], r['beam'], r['n'], *[fmt(v) for v in r['ms']],
                       fmt(100*r['multi']), r['handovers'], fmt(100*r['handover_fraction']),
                       fmt(100*r['fallback']), fmt(r['mean_s']), fmt(r['max_s'])]
                      for r in output['latency']])
    if output['timeout_replays']:
        text += ['Episodes with a timeout were also replayed with unlimited solver time. '
                 'The primary results retain the observed fallback commands.', '']
        text += md_table(['Cap', 'Plan', 'Day', 'Demand', 'Shock', 'Arm', 'H', 'Beam', 'Observed Y', 'Unlimited Y'],
                         [[r['cap'] or '—'] + [r[k] for k in ('plan', 'seed', 'demand', 'shock', 'arm', 'horizon', 'beam')]
                          + [fmt(r['with_timeout']), fmt(r['unlimited'])] for r in output['timeout_replays']])
    text += ['## Training and reproducibility', '',
             'The Track 1 nominal-only fitter admits seeds 1201–1210. This screen uses its immutable '
             'PublishedTimetable and FixedFloorTable, its retiming and early-stop families and its '
             'majority convention with a separate balanced rollout selector. The frozen physical-stop '
             'prior is historical. All new fits use 9801–9806. A1 timetable and overlay searches each '
             'use 12 balanced stress cells with two cells per training day. The paired mean interior '
             'and background harm limit is 5 s/pax at each selection, relative to original A1 for '
             'retiming and same-plan A1 for the overlay.', '',
             f"The selected shifts in seconds are {schedule['selected']} for lines with original "
             "median gap ≤480 s and >480 s respectively. All uniform shifts and four group alternatives "
             "were tried. Only the last slot is tapered if needed to keep the first common tail gap "
             "in [120,1800]. The vote is fitted separately on six nominal unshocked A2 days per plan. "
             "A key needs at least three positive votes and a missing decision counts zero. "
             "A vote is an activation even when the raw anchor already equals 60.", '']
    text += md_table(['Plan', 'Voted cells', 'Overlay selected', 'Mean P overrides', 'Net extra seconds'],
                     [[s, len(v), p.provenance['selected'], fmt(main['tables'][s][P]['increments']),
                       fmt(main['tables'][s][P]['extra_seconds'])]
                      for s, (_, v, p) in frozen_plans.items()])
    text += ['Each controller uses one six-day training mix on s_star and the same frozen parameters '
             'on both schedules. The linear searches compare 25 candidates each with an L2 cost of '
             '0.002 per squared coefficient second and the paired 5 s/pax safeguards relative to P_s. '
             'Ablations remove the other two live coefficients. The placebo matches the same line, '
             'trip and stop on separate nominal days 9811–9816. It keeps the true load, headway '
             f"and mask. Across all trials, {output['design']['placebo_unmatched']:,} donor "
             'lookups lacked an exact visit. These used the nearest trip on the same line and stop '
             'or zero innovations when none existed. Identical maps share their evaluation.', '',
             'Both MPC twins use the same 15 candidates on six training days under both budgets. '
             'The initial price grid of 0, 5 and 15 passenger-hours per bus-hour crossed with '
             '2, 4 and 6 headways left large training harms. The extended grid adds 8, 10 and 12 '
             'headways and fixed reserves of 3600, 5400 and 7200 s at zero price. Each twin first '
             'minimizes the positive excess above 5 s/pax of the worst interior or background '
             'cost increase relative to P_s across demand and budget. Ties use mean core cost. '
             'The fit excludes all evaluation days. The excess remains visible even when every '
             'candidate misses the target.', '']
    text += md_table(['Twin', 'Candidates', 'Meet target', 'Price', 'Reserve in headways',
                      'Reserve in seconds', 'Excess s/pax', 'Training Y°'],
                     [[arm, len(rows), sum(r['excess'] == 0 for r in rows), best['price'],
                       best['reserve'], best['reserve_s'], fmt(best['excess']), fmt(best['Y'])]
                      for arm, rows in fitted['mpc_search'].items()
                      for best in [min(rows, key=lambda r: (r['excess'], r['Y']))]])
    text += md_table(['Linear policy', 'Anchor', 'Intercept', 'Floor', 'Seats', 'Arrivals', 'Next ETA'],
                     [[name, entry['anchor'], *entry['coeff']] for name, entry in fitted['linear'].items()])
    if not any(fitted['linear']['L_lin']['coeff'][3:]):
        text += ['Only the seat feature has a nonzero live coefficient. The placebo was verified '
                 'command by command on the same trajectories. Its equality to the fitted rule '
                 'follows from the two zero coefficients. The arrival-only and ETA-only ablations '
                 'reduce to the fitted intercept and floor terms. This comparison cannot establish '
                 'that arrivals or ETAs have no value for other controllers.', '']
    text += ['The eligible arrival counter observes every compatible shared FIFO insertion. '
             'The historical prior apportions flexible demand by frequency, so innovations at a '
             'shared stop can have a nonzero nominal mean. Observed queues and positions assume '
             'immediate access at the decision tick. The restricted twin receives timetable-imputed '
             'neighbors and nominal queues. Speed shocks enter through observed progress only.', '',
             '### Frozen artifacts', '',
             'Regeneration against bc1490c7 retained the timetable hash and both executable P_s '
             'floor tables. The timetable search scores and provenance changed, as did the overlay '
             'scores and fitted policies. F_closed remained byte-identical. Full SHA-256 values '
             'are recorded in the JSON.', '']
    text += md_table(['File', 'bc1490c7', 'Current', 'Identical'],
                     [[name, old[:16], output['artifacts'][name][:16], old == output['artifacts'][name]]
                      for name, old in output['baseline']['artifacts'].items()])
    text += ['The JSON contains every named trial in trial_order and trial_columns order, paired '
             'day, shock and demand summaries, probe branches, price and stability evidence, and '
             'artifact hashes. Use the pinned LSTM-RL Python environment from the worktree root.', '',
             '```sh', 'python -m bus_h2o.route_a_control_screen.run_changsha_screen', '```', '',
             'The optional fused transition used for the full stability sweep can be built outside '
             'the checkout with Cython and GCC. Disable floating-point contraction for parity '
             'with NumPy. Runtime measurements depend on worker contention.', '',
             '```sh', 'export CC=/usr/bin/gcc LDSHARED="/usr/bin/gcc -shared" CFLAGS="-O3 -ffp-contract=off"',
             'python -m bus_h2o.route_a_control_screen.run_changsha_screen --compile-dir "$(mktemp -d)"',
             '```', '']
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=4)
    parser.add_argument('--resume', action='store_true',
                        help='Continue a partial JSON checkpoint from this design and frozen fit.')
    parser.add_argument('--compile-dir', type=Path,
                        help='Use the optional fused Cython transition built outside the source tree.')
    parser.add_argument('--cap-inside-opt', action='store_true',
                        help='Run the isolated cap-aware timetable, floor and MPC fit only.')
    parser.add_argument('--max-trip-hold-s', type=float, default=180.0)
    args = parser.parse_args()
    if args.compile_dir:
        from .rolling_mpc import enable_compiled_stage
        enable_compiled_stage(args.compile_dir)
    if args.cap_inside_opt:
        from bus_h2o.phase3_changsha_bridge.changsha_cap180_refit import refit
        if args.resume:
            parser.error('the isolated cap fit always starts from the training design')
        refit(args.workers, args.max_trip_hold_s)
        return
    path = OUTPUT.with_suffix('.json')
    OUTPUT.parent.mkdir(exist_ok=True)
    setup()
    if args.resume:
        state = json.loads(path.read_text())
        if 'trials' in state:
            raise ValueError('screen already complete, omit --resume for a fresh run')
        frozen()
        fitted = json.loads((ART / 'P_s_v2.json').read_text())['policies']
    else:
        state = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            timetable(pool)
            freeze(pool)
            fitted = train(pool)
        write(path, state)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if 'voi' not in state:
            checkpoint(voi=information(pool))
        if 'voi_180' not in state:
            checkpoint(voi_180=information(pool, 180))
        if 'fixed' not in state:
            checkpoint(fixed=fixed_evaluation([pool]))
        if 'mpc' not in state:
            checkpoint(mpc=collect_mpc([pool], fitted))
        if 'linear' not in state:
            donors(pool)
    if 'linear' not in state:
        # Use a fresh Linux worker pool to inherit read-only donor histories.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            checkpoint(linear=linear_evaluation([pool], fitted))
    report(json.loads(path.read_text()))


if __name__ == '__main__':
    main()
