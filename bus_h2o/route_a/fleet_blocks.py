"""Retrospective trip chaining and a separate, causal discretionary hold mask."""

from __future__ import annotations

import math
from collections import Counter


def _seconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("expected finite nonnegative seconds")
    return value


def _matching(n, links):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if not links:
        return 0
    rows, cols = zip(*links)
    graph = csr_matrix(([1] * len(links), (rows, cols)), shape=(n, n))
    matches = maximum_bipartite_matching(graph, perm_type="column")
    return int((matches >= 0).sum())


def fleet_metrics(trips, *, recovery_s=300.0, deadhead_s=0.0,
                  same_line_deadhead_s=0.0, opposite_pairs=None):
    """Minimum path cover of completed (trip ID, line, departure, end) intervals.

    Times are actuals in seconds. By default opposite directions share a
    corridor number and carry S/X suffixes. Explicit pairs override that rule.
    Active hours and peak concurrency use [start, end), excluding recovery.
    """
    recovery = _seconds(recovery_s)
    same_layover = recovery + _seconds(same_line_deadhead_s)
    turn_layover = recovery + _seconds(deadhead_s)
    if opposite_pairs is not None:
        opposite_pairs = {frozenset((a, b)) for a, b in opposite_pairs}
    ordered = []
    seen = set()
    for bus_id, line, start, end in trips:
        start, end = _seconds(start), _seconds(end)
        if bus_id in seen or end <= start or not line:
            raise ValueError(f"duplicate or invalid trip {bus_id}")
        ordered.append((start, end, line))
        seen.add(bus_id)
    ordered.sort()
    same, turn, changes = [], [], []
    for i, (start, end, line) in enumerate(ordered):
        changes.extend(((start, 1), (end, -1)))
        for j in range(i + 1, len(ordered)):
            launch, _, next_line = ordered[j]
            if line == next_line:
                if end + same_layover <= launch:
                    same.append((i, j))
            elif end + turn_layover <= launch:
                opposite = (frozenset((line, next_line)) in opposite_pairs
                            if opposite_pairs is not None else
                            line[:-1] == next_line[:-1] and {line[-1], next_line[-1]} == {"S", "X"})
                if opposite:
                    turn.append((i, j))
    active = peak = 0
    for _, delta in sorted(changes):  # Process end events first at a tie.
        active += delta
        peak = max(peak, active)
    n = len(ordered)
    matching_size = _matching(n, same + turn)
    return dict(n_trips=n, matching_size=matching_size,
                min_fleet_lower_bound=n - matching_size,
                same_line_min_fleet=n - _matching(n, same),
                active_bus_hours=math.fsum(end - start for start, end, _ in ordered) / 3600,
                peak_active_vehicles=peak)


def fleet_metrics_from_snapshot(snapshot, line_by_id, **kwargs):
    """Fail closed on censored trips, whose future ends are still unknown."""
    starts, ends = snapshot["departed_trip_times"], snapshot["completed_trip_times"]
    if starts.keys() != ends.keys() or starts.keys() != line_by_id.keys():
        raise ValueError("fleet matching requires complete times for every scheduled trip")
    return fleet_metrics(((key, line_by_id[key], start, ends[key])
                          for key, start in starts.items()), **kwargs)


class CausalResourceMask:
    """Per-episode projection on a one-second discretionary holding clock.

    The caller supplies the published successor and causal forecasts, never
    realized trip ends. If even a zero hold misses a bound, record the violation
    and release after mandatory service. Exchange overruns are not discretionary.
    """

    def __init__(self, max_trip_hold_s=None, max_duty_s=None):
        self.max_trip_hold_s = None if max_trip_hold_s is None else _seconds(max_trip_hold_s)
        self.max_duty_s = None if max_duty_s is None else _seconds(max_duty_s)
        self.reset()

    def reset(self):
        self.spent = Counter()
        self.log = []
        self.projection_count = 0

    @property
    def projection_rate(self):
        return self.projection_count / len(self.log) if self.log else 0.0

    def project(self, bus_id, requested_hold, baseline_hold, *, now=0.0, remaining_trip_s=0.0,
                successor_start=None, deadhead_s=0.0, recovery_s=300.0,
                duty_start=None, remaining_duty_s=None):
        """Project both holds at the same state and debit only the executed one.

        remaining_duty_s, when supplied, includes all paid work from now through
        duty completion excluding the proposal. Otherwise count the remainder
        of this trip plus the connection to its successor, if any.
        """
        now = _seconds(now)
        requested = _seconds(requested_hold)
        baseline = _seconds(baseline_hold)
        remaining = _seconds(remaining_trip_s)
        bounds = {"action": 60.0}
        if self.max_trip_hold_s is not None:
            bounds["trip"] = self.max_trip_hold_s - self.spent[bus_id]
        if successor_start is not None:
            remaining += _seconds(deadhead_s) + _seconds(recovery_s)
            bounds["successor"] = _seconds(successor_start) - now - remaining
        if self.max_duty_s is not None:
            if duty_start is None or _seconds(duty_start) > now:
                raise ValueError("duty limit requires the actual duty start by decision time")
            paid = remaining if remaining_duty_s is None else _seconds(remaining_duty_s)
            if paid < remaining:
                raise ValueError("remaining duty omits required trip or connection time")
            bounds["duty"] = self.max_duty_s - (now - float(duty_start)) - paid
        limit = max(0, math.floor(min(bounds.values())))
        executed = min(requested, float(limit))
        # Preserve subsecond actions when feasible, but charge the full tick.
        self.spent[bus_id] += math.ceil(executed)
        self.projection_count += int(executed != requested)
        self.log.append(dict(
            bus_id=bus_id, decision_time=now, requested_hold=requested,
            baseline_hold=baseline, feasible_baseline=min(baseline, float(limit)),
            max_feasible_hold=limit, projected_hold=executed, projected=executed != requested,
            cumulative_trip_hold=self.spent[bus_id], bounds=bounds,
            exogenous_infeasibility=min(bounds.values()) < 0,
        ))
        return executed
