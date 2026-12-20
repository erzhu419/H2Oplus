"""Receding-horizon control on a local, capacity-limited fluid corridor.

The prediction is conditional on a *single* observation. The controller receives
no simulator, passenger manifest, hidden incident type, or random seed. For the
restricted twin the caller supplies the timetable-imputed corridor. Both twins
run the same optimization, with a separately train-selected resource price.

At each stop, compare two queue trajectories under identical fluid arrivals.
In the reference trajectory, only the preceding, following and competing buses
serve the queue. They follow the observed or imputed ETA with no extra hold.
Inserting the subject at d with B boardings reduces queue size by B until the
next service. At another capacity-constrained service the reduction becomes
min(previous reduction, queue just after that service in the reference world).
Integrating that difference gives the change in 2W exactly for this surrogate.
The reference trajectory is independent of all subject commands. Negative
objectives are therefore normal. Absolute costs come from the full simulator.

The local route has up to three consecutive decision stops. Neighbor ETAs in
the observation already propagate their trips to those stops. Travel shocks
are correlated along each trajectory. We approximate dwell and passenger
exchange with fractional flows, 1/8 of the load alighting at each new stop,
and a single departure batch. Onboard through riders incur dwell and all
holds. Unchanged line-haul ride times cancel. The time horizon limits
discretionary decisions. It never
censors a known follower. The queue integral continues through the forecast
follower and prices residual demand at another half scheduled headway.

The boundary controller inherits the trip budget, queues and headways. For
constant-rate downstream demand lambda, moving a departure a seconds from
balanced gaps increases 2W by 2*lambda*a^2. Use this curvature around the
planned feasible release, with propagation decaying by one e-fold per headway.
Reserve the final approach to the published controller change for the planned
policy so that its budget and spacing commitments survive the handover.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil, exp, floor, isfinite
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np

from .features import ABSENT


class Plan(NamedTuple):
    actions: tuple
    cost: float
    stages: int


# Eight equally weighted, antithetic combinations. The same forecast tapes are
# used for every branch, including during the horizon and beam audit.
_RATE = np.array([.70, .70, .70, .70, 1.30, 1.30, 1.30, 1.30])
_TRAVEL = np.array([.85, .85, 1.15, 1.15] * 2)
_NEIGHBOR = np.array([.90, 1.10] * 4)


@lru_cache(maxsize=4096)
def _grid(b, p, budget):
    # Stable tie-breaking first at the feasible planned action, then at b.
    return tuple(dict.fromkeys(min(budget, a) for a in (p, b, 0, 15, 30, 45, 60)))


@lru_cache(maxsize=4096)
def _expand(b, p, limits):
    """Reuse branching structure when a trip cap leaves the same local menu."""
    parents, actions, choices = [], [], []
    for i, limit in enumerate(limits):
        options = _grid(b, p, limit)
        parents.extend([i] * len(options))
        actions.extend(options)
        choices.extend([len(options) > 1] * len(options))
    return parents, actions, choices, np.asarray(parents), np.asarray(actions, dtype=float)[:, None]


def _forecast(stop, capacity):
    """Compute the no-subject queue after each exogenous service event."""
    rate = stop.rate * _RATE
    # Own-line neighboring buses have one half-capacity of forecast seats.
    # Competitor seats come from the same information set as its ETA.
    events = []
    discharged = 0.
    for eta, seats in sorted(((stop.leader, .5 * capacity),
                              (stop.follower, .5 * capacity),
                              (stop.competitor, stop.seats))):
        if seats <= 0 or eta < 0 or eta >= ABSENT:
            continue
        time = eta * _NEIGHBOR
        before = stop.queue + rate * time - discharged
        boarded = np.minimum(seats, before)
        discharged = discharged + boarded
        events.append((time, boarded, before - boarded))
    return rate, events


def _queue(stop, time, rate, events):
    queue = stop.queue + rate * time
    for eta, boarded, _ in events:
        queue = queue - (eta <= time) * boarded
    return np.maximum(queue, 0.)


def _stage(stop, capacity, horizon, terminal, price, elapsed, load, command, first, last):
    """One vectorized transition. Rows are open-loop branches, columns are tapes."""
    rate, events = _forecast(stop, capacity)
    if first:
        # Observation is already after mandatory exchange.
        ready = dwell = 0.
        through = load
    else:
        arrival = elapsed + stop.travel * _TRAVEL
        through = .875 * load
        boarding = np.minimum(capacity - through, _queue(stop, arrival, rate, events))
        dwell = 4. + 2.5 * (boarding + .125 * load)
        ready = arrival + dwell
    leave = ready + command
    # Treat an exchange started before H as binding through its release time.
    # A command triggered after H is not executed.
    served_at = leave
    board = np.minimum(capacity - through, _queue(stop, served_at, rate, events))
    if not first:
        board *= ready < horizon
    reduction = board
    saved = board * np.maximum(0., terminal - served_at)
    for eta, _, residual in events:
        after = np.where((eta > served_at) & (eta < terminal),
                         np.minimum(reduction, residual), reduction)
        saved -= (reduction - after) * (terminal - eta)
        reduction = after

    # Prices are in passenger-hours per bus-hour, hence p_B * added seconds.
    # Carried load pays all committed onboard time, even the part past H.
    occupied = (through + price) * (dwell + command)
    if not first:
        occupied *= ready < horizon
    cost = occupied - 2. * saved
    if last:
        cost += 2.5 * (through + board)
    return leave, through + board, cost, ready


def enable_compiled_stage(build_dir):
    """Compile once before forking workers. The default needs only NumPy."""
    import pyximport
    pyximport.install(build_dir=str(build_dir), language_level=3)
    from ._fluid import stage

    global _transition
    def _transition(*args):
        return stage(*args, _RATE, _TRAVEL, _NEIGHBOR, ABSENT)


_transition = _stage


class RollingMPC:
    """Optimize a common action sequence and return only its first command."""

    def __init__(self, live=True, horizon=900, beam=8, price=0., timeout_ms=100.,
                 reserve=2., reserve_s=0.):
        if horizon <= 0 or beam < 1 or price < 0 or timeout_ms < 0 or min(reserve, reserve_s) < 0:
            raise ValueError("invalid MPC configuration")
        self.live = bool(live)
        self.horizon = float(horizon)
        self.beam = int(beam)
        self.price = float(price)
        self.timeout_ms = float(timeout_ms)
        self.reserve = reserve
        self.reserve_s = reserve_s
        self.latencies = []
        self.handovers = 0
        self.multistage = self.fallbacks = 0

    @staticmethod
    def menu(z, spent=0):
        """Freeze both causal anchors for future triggers and debit the trip cap."""
        limit = max(0, floor(min(60, z.remaining - spent)))
        return _grid(ceil(z.b), ceil(z.p), limit)

    def handover(self, z):
        return z.handover_slack <= self.reserve * z.headway + self.reserve_s

    def _search(self, z, corridor, fixed=None):
        stops = corridor.stops
        if not stops or (fixed is not None and len(fixed) != len(stops)):
            raise ValueError("expected one action per local decision stop")
        headway = max(1., z.headway)
        offset = 0.
        elapsed, load, value = 0., corridor.load, 0.
        sequences, spent, counts = [()], [0], [0]
        for j, stop in enumerate(stops):
            first, last = j == 0, j == len(stops) - 1
            if fixed is None:
                if z.remaining >= 60 * (j + 1):
                    limits = (60,) * len(spent)
                else:
                    limits = tuple(min(60, floor(z.remaining - s)) for s in spent)
                parents, actions, choices, index, command = _expand(ceil(z.b), ceil(z.p), limits)
            else:
                if fixed[j] not in self.menu(z, spent[0]):
                    raise ValueError("infeasible MPC test sequence")
                parents, actions, choices = [0], [fixed[j]], [False]
                index, command = np.array([0]), np.array([[float(fixed[j])]])
            if not first:
                elapsed, load, value = elapsed[index], load[index], value[index]
            offset += stop.travel
            # Keep even a late follower. If there is no following slot, use
            # the published spacing for a residual-service approximation.
            follower = stop.follower if 0 < stop.follower < ABSENT else offset + headway
            terminal = max(offset + headway, 1.10 * follower) + .5 * headway
            elapsed, load, increment, ready = _transition(
                stop, corridor.capacity, self.horizon, terminal, self.price,
                elapsed, load, command, first, last)
            if first and z.downstream_rate:
                slack = max(0., (z.handover_slack - self.reserve_s) / headway - self.reserve)
                increment += 2 * z.downstream_rate * exp(-slack) * (command - z.p_tick)**2
            value = value + increment
            # All minimizations and pruning use the mean across scenarios.
            # Per-scenario actions would implicitly observe the innovation.
            if last and fixed is not None:
                return value[0]
            if last:
                selected = [int(value.sum(axis=1).argmin())]
            elif len(actions) > self.beam:
                selected = np.argsort(value.sum(axis=1), kind="stable")[:self.beam]
                elapsed, load, value = elapsed[selected], load[selected], value[selected]
            else:
                selected = range(len(actions))
            sequences = [sequences[parents[k]] + (actions[k],) for k in selected]
            spent = [spent[parents[k]] + actions[k] for k in selected]
            # Count a stage only if controllable and reached on all eight tapes.
            reachable = None if first else ready.max(axis=1) < self.horizon
            counts = [counts[parents[k]] + int(choices[k] and (first or reachable[k]))
                      for k in selected]
        return Plan(sequences[0], float(value[selected[0]].mean()), counts[0])

    def scenario_costs(self, z, corridor, actions):
        """Score a fixed feasible open-loop sequence on all eight forecast tapes."""
        return self._search(z, corridor, tuple(actions))

    def solve(self, z, corridor):
        return self._search(z, corridor)

    def act(self, z, corridor):
        start = perf_counter_ns()
        if z.remaining < 1:
            # No discretionary tick left, including at any later trigger.
            self.latencies.append((perf_counter_ns() - start) / 1e6)
            return 0
        if self.handover(z):
            self.handovers += 1
            self.latencies.append((perf_counter_ns() - start) / 1e6)
            return z.p_tick
        plan = self.solve(z, corridor)
        ms = (perf_counter_ns() - start) / 1e6
        self.latencies.append(ms)
        if not isfinite(plan.cost) or ms >= self.timeout_ms:
            self.fallbacks += 1
            return self.menu(z)[0]
        self.multistage += int(plan.stages >= 2)
        return plan.actions[0]

    def stats(self):
        n = len(self.latencies)
        p50, p95, p99 = np.percentile(self.latencies or [0.], (50, 95, 99))
        return dict(decisions=n, handovers=self.handovers, p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
                    multistage_fraction=self.multistage / max(n, 1),
                    fallback_rate=self.fallbacks / max(n, 1))
