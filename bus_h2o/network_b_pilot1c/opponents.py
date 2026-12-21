"""Matched controllers, training-only penalty selection and a rival-day placebo."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from itertools import product
from statistics import mean
from time import perf_counter

import numpy as np

from bus_h2o.network_b.baselines import POLICIES
from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import ServiceTracker
from bus_h2o.route_a_control_screen.run_network_b_screen import corridor, sequence_costs

from .protocol import (
    CONTROL_STOPS, GRID, OFFLINE, PLACEBO_DONOR_SEEDS, make_tape, menu, own_skip6, project,
)

PRICES = (0.0, 0.25, 1.0, 4.0)
ARMS = ("zero", "own_line_h_H", "own_skip6", "corridor_merge_pacing",
        "analytic_optimal_hold", "L0_MPC_matched", "L_MPC_matched",
        "L0_MPC_tuned", "L_MPC_tuned", "one_move_MPC")


@lru_cache(maxsize=512)
def paths(actions, depth, one_move):
    """Common first command set. Only the one-move planner fixes the suffix."""
    suffix = (0,) if one_move else GRID
    sequences = np.asarray(list(product(actions, *([suffix] * (depth - 1)))), dtype=float)
    sequences.setflags(write=False)
    return sequences


def mpc_action(obs, stages, single_berth, price, one_move=False):
    """Exhaust up to four stages, minimizing the path mean over eight scenarios."""
    sequences = paths(menu(obs), len(stages), one_move)
    costs = sequence_costs(stages, sequences, obs["onboard"], obs["capacity"],
                           single_berth, price)
    return int(sequences[np.argmin(costs.mean(axis=1)), 0])


def make_policy(arm, tracker, penalties, donor=None):
    """Bind to an engine at reset, before the first published ETA changes."""
    if arm not in ARMS:
        raise ValueError(f"unknown Pilot 1C arm {arm}")
    # The original rule is a historical sensitivity with its stop-6 authority.
    if arm in ("zero", "own_line_h_H"):
        return POLICIES[arm]
    if arm == "own_skip6":
        return own_skip6
    if not arm.startswith("L0_") and not tracker.cross:
        raise ValueError("live controller requires cross-line observations")
    if arm in POLICIES:
        return lambda obs: project(obs, POLICIES[arm](obs)) if obs["stop_index"] in CONTROL_STOPS else 0
    live = not arm.startswith("L0_")
    one_move = arm == "one_move_MPC"
    price = penalties[arm.split("_")[0] if arm.endswith("_tuned") else "matched"]
    published = {b: d.copy() for b, d in tracker.eta.items()}
    single = tracker.config.berth_capacity == 1
    counts = {line: [] for line in tracker.by_line}
    nominal = tracker.config.through_load

    def choose(obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        source = tracker
        if not live:
            obs = dict(obs, can_use_cross_line=False, competing_eta=None,
                       g_minus=None, g_plus=None)
        elif donor is not None:
            obs, source = donor(obs, tracker)
        # Match the original premerge demand estimator. The first service
        # starts with a partial queue, so one nominal load replaces it.
        line_counts = counts[obs["line"]]
        if obs["premerge"]:
            line_counts.append(obs["onboard"])
        scale = ((nominal + sum(line_counts[1:])) / (nominal * len(line_counts))
                 if line_counts and nominal else 1.0)
        stages = corridor(obs, source, published[obs["bus_id"]], scale)
        return mpc_action(obs, stages, single, price, one_move)

    return choose


def _training_day(job):
    tape = make_tape(*job)
    values = {}
    for sensor, price in product(("L0", "L"), PRICES):
        sim = FastSimulator(tape, forecast_mode="link_one")
        policy = make_policy(sensor + "_MPC_matched", sim.tracker, {"matched": price})
        values[sensor, price] = sim.run(policy)["Y_core"]
    return values


def tune_penalties(workers=1):
    """Fit one shared penalty and two companions using only the 48 training days."""
    started = perf_counter()
    if workers == 1:
        scores = list(map(_training_day, OFFLINE))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(_training_day, OFFLINE))
    costs = {s: [mean(row[s, p] for row in scores) for p in PRICES] for s in ("L0", "L")}
    costs["matched"] = [(x + y) / 2 for x, y in zip(costs["L0"], costs["L"])]
    selected = {s: PRICES[values.index(min(values))] for s, values in costs.items()}
    return dict(selected, grid=list(PRICES), costs=costs, days=len(scores),
                episodes=len(scores) * 2 * len(PRICES), wall_s=perf_counter() - started)


class _DonorTracker(ServiceTracker):
    """Archive rival forecasts at actual events, indexed by line, stop and trip cycle."""

    def __init__(self, tape, forecast_mode):
        super().__init__(tape, forecast_mode=forecast_mode)
        self.cycle = {b: k for buses in self.by_line.values() for k, b in enumerate(buses)}
        self.snapshots = defaultdict(list)
        self.timeline = defaultdict(list)
        self.departures = defaultdict(list)
        for trip in tape.trips:
            self._capture(trip, -1, float("-inf"))

    def _capture(self, trip, index, now):
        b = trip.bus_id
        key = trip.line, index, self.cycle[b]
        entries = self.snapshots[key]
        self.timeline[b].append((now, key, len(entries)))
        entries.append((self.eta[b].copy(), self.last_event_time.get(b),
                        self.last_stop_index.get(b), self.last_load.get(b)))

    def launch(self, trip, now):
        super().launch(trip, now)
        self._capture(trip, -1, now)

    def arrive(self, trip, index, now, onboard_count=0):
        super().arrive(trip, index, now, onboard_count)
        self._capture(trip, index, now)

    def depart(self, trip, index, now, onboard_count=0):
        super().depart(trip, index, now, onboard_count)
        self.departures[trip.line, index].append(now)
        self._capture(trip, index, now)

    def __call__(self, obs, tracker):
        """Read the donor as of the same timetable phase without mutating either day."""
        if (tracker.config.headway_s != self.config.headway_s or tracker.config.rho != self.config.rho
                or tracker.forecast_mode != self.forecast_mode or not tracker.cross
                or tracker.config.seed in PLACEBO_DONOR_SEEDS):
            raise ValueError("incompatible recipient for matched donor")
        line, i, now = obs["line"], obs["stop_index"], obs["time"]
        rival = ("B" if line[0] == "A" else "A") + line[1:]
        offset = tracker.origin - self.origin
        cutoff = now - offset
        view = copy(tracker)
        for name in ("eta", "last", "last_event_time", "last_stop_index", "last_load",
                     "depart0", "est_delay"):
            setattr(view, name, getattr(tracker, name).copy())
        for b in view.by_line[rival]:
            events = self.timeline[b]
            # A decision at t precedes all vehicle events stamped t.
            _, key, slot = events[bisect_left(events, (cutoff,)) - 1]
            eta, updated, stop, load = self.snapshots[key][slot]
            view.eta[b] = {j: t + offset for j, t in eta.items()}
            for field in (view.depart0, view.est_delay, view.last_event_time,
                          view.last_stop_index, view.last_load):
                field.pop(b, None)
            if updated is not None:
                view.last_event_time[b] = updated + offset
                view.last_stop_index[b] = stop
                view.last_load[b] = load
        for j in range(len(view.dwell)):
            times = self.departures[rival, j]
            n = bisect_left(times, cutoff)
            view.last.pop((rival, j), None)
            if n:
                view.last[rival, j] = times[n - 1] + offset
        previous = view.last.get((rival, i))
        front = None if previous is None else now - previous
        back = view._next(rival, i, now, obs["bus_id"])
        merged_front = min((t for t in (obs["forward_headway"], front) if t is not None), default=None)
        merged_back = min((t for t in (obs["backward_headway"], back) if t is not None), default=None)
        return dict(obs, competing_eta=back, g_minus=merged_front, g_plus=merged_back), view


def record_donor(seed, cell, forecast_mode="link_one"):
    """Replay one independent own_skip6 day for all three placebo recipients."""
    if seed not in PLACEBO_DONOR_SEEDS:
        raise ValueError("expected a dedicated placebo donor day")
    tape = make_tape(seed, cell)
    sim = FastSimulator(tape, forecast_mode=forecast_mode)
    sim.tracker = _DonorTracker(tape, forecast_mode)
    sim.run(own_skip6)
    return sim.tracker
