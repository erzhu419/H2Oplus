"""Retrospective interval labels for direction-specific decision trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bus_h2o.network_b.fast_sim import FastSimulator, _FINISH

from .protocol import CONTROL_STOPS, validate_seed


HEADS = ("Y", "bg", "u", "B")
DIRECTIONS = ("EB", "WB")


@dataclass
class DirectionCosts:
    """Row zero is the initial interval. The final row extends to the horizon."""

    boundaries: np.ndarray
    increments: np.ndarray
    n_core: int
    n_bg: int

    @property
    def total(self):
        return self.increments.sum(axis=0)


def _prefix(events, boundaries):
    """Count prior events and integrate their unit steps up to each boundary."""
    sorted_events = np.sort(events)
    count = np.searchsorted(sorted_events, boundaries, side="left")
    area = boundaries * count - np.r_[0.0, sorted_events.cumsum()][count]
    return count, area


def direction_costs(manifest, direction, decisions, boarded, alighted, retired_at):
    """Integrate [t, t') on the SUMO clock, keeping simultaneous decisions.

    A passenger's wait starts at the manifest entry tick, even though SUMO
    first allows boarding one second later. At time t the decision clock sees
    completed physical events strictly before t. Unserved passengers stay in
    their last state until the horizon, which is also the completion deadline.
    """
    horizon = manifest.config.horizon_s
    boundaries = np.array([0, *decisions, horizon], dtype=np.float64)
    if direction not in DIRECTIONS or np.any(np.diff(boundaries) < 0):
        raise ValueError("Invalid direction or decision order")
    increments = np.zeros((len(boundaries) - 1, len(HEADS)), dtype=np.float64)
    groups = ([], [])
    for person in manifest.passengers:
        if person.eligible_lines[0].endswith(direction):
            groups[person.cohort_tag != "core"].append(
                (person.depart_time, boarded.get(person.pid, horizon), alighted.get(person.pid, horizon))
            )
    for j, group in enumerate(groups):
        n = len(group)
        if not n:
            continue
        entry, board, exit_time = np.asarray(group, dtype=np.float64).T
        entered, entry_area = _prefix(entry, boundaries)
        _, board_area = _prefix(board, boundaries)
        completed, exit_area = _prefix(exit_time, boundaries)
        # Two waiting units become one riding unit upon boarding and
        # disappear upon alighting. Future vehicle states never enter labels.
        increments[:, j] = np.diff(2 * entry_area - board_area - exit_area) / n
        if j == 0:
            increments[:, 2] = np.diff(entered - completed) / n
        # Independent passenger-wise totals catch dropped initial or tail time.
        y = (2 * (board - entry) + (exit_time - board)).sum() / n
        if not abs(sum(increments[:, j]) - y) < 1e-9:
            raise AssertionError(f"{direction} passenger costs do not telescope for head {HEADS[j]}")

    trips = [trip for trip in manifest.trips if trip.line.endswith(direction)]
    _, launches = _prefix([trip.depart_time for trip in trips], boundaries)
    _, retirements = _prefix([retired_at[trip.bus_id] for trip in trips], boundaries)
    increments[:, 3] = np.diff(launches - retirements) / 3600
    return DirectionCosts(boundaries, increments, len(groups[0]), len(groups[1]))


class AccountingSimulator(FastSimulator):
    """Reuse the event-step simulator and account only after physical drain."""

    def __init__(self, manifest):
        validate_seed(manifest.config.seed)
        self.retired_at = {}
        super().__init__(manifest, forecast_mode="link_one")

    def _schedule(self, when, event, key):
        # FINISH includes the terminal clearance ticks and any blocking.
        if event == _FINISH:
            self.retired_at[key] = when
        super()._schedule(when, event, key)

    def intervals(self):
        if self.now != self.manifest.config.horizon_s or self.retired != self.trips.keys():
            raise RuntimeError("Only complete episodes have retrospective labels")
        self._reconcile()
        clocks = {d: [] for d in DIRECTIONS}
        for visit in self.log:
            if visit["stop_index"] in CONTROL_STOPS:
                clocks[visit["line"][-2:]].append(visit["decision_time"])
        totals = {
            d: direction_costs(self.manifest, d, times, self.boarded, self.alighted, self.retired_at)
            for d, times in clocks.items()
        }
        if abs(sum(row.total[3] for row in totals.values()) - self.bus_seconds / 3600) >= 1e-9:
            raise AssertionError("Directional bus-hours do not match active fleet time")
        return totals
