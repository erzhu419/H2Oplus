"""Exogenous demand and running-time interventions, outside policy inputs."""

from __future__ import annotations

PULSE_SHIFTS = {"pulse_early": -600, "pulse_late": 600}
SPEED_ONSETS = {"speed_drop_primary": 8400, "speed_drop_val": 10800}
SPEED_ONSETS["speed_drop_validation"] = SPEED_ONSETS["speed_drop_val"]
SHOCK_TYPES = ("none", *PULSE_SHIFTS, *SPEED_ONSETS)
PULSE = (6900, 7500)
SPEED_FACTOR = 0.70
SPEED_DURATION = 900

# Consecutive physical stops and their inbound edges in save_obj_line.add.xml.
# All three lines follow the same path and no other bus line uses these edges.
TRUNK_LINES = ("7S", "102S", "705S")
TRUNK_STOPS = (
    "7S12_102S12_705S19", "7S13_102S13_705S20", "7S14_102S14_705S21",
    "7S15_102S15_705S22", "7S16_102S16_705S23",
)
TRUNK_EDGES = (
    "E_J354_J328.580", "E_J354_J328.580.250", "E_J328_J313", "E_J328_J313.150",
    "E_J328_J313.210", "E_J313_J282", "E_J313_J282.200",
    "E_J313_J282.260", "E_J313_J282.900",
    "E_J313_J282.930", "E_J282_J279", "E_J279_J285", "E_J279_J285.450",
)


def shock_metadata(shock_type: str) -> dict:
    if shock_type not in SHOCK_TYPES:
        raise ValueError(f"unknown Route A shock {shock_type!r}")
    details = {"shock_type": shock_type}
    if shock_type in PULSE_SHIFTS:
        details.update(source_window=list(PULSE), shift_seconds=PULSE_SHIFTS[shock_type],
                       clipped_count=0)
    if shock_type in SPEED_ONSETS:
        start = SPEED_ONSETS[shock_type]
        details.update(onset=start, end=start + SPEED_DURATION, speed_factor=SPEED_FACTOR,
                       lines=list(TRUNK_LINES), edges=list(TRUNK_EDGES),
                       segments=[list(pair) for pair in zip(TRUNK_STOPS, TRUNK_STOPS[1:])])
    return details


def pulse_departure(departure: float, shock_type: str) -> float:
    """Translate the entire half-open source interval with no sampling or clipping."""
    if shock_type not in SHOCK_TYPES:
        raise ValueError(f"unknown Route A shock {shock_type!r}")
    if PULSE[0] <= departure < PULSE[1]:
        return departure + PULSE_SHIFTS.get(shock_type, 0)
    return departure


def pulse_journeys(rows: list[dict], shock_type: str) -> list[dict]:
    """Apply to the unperturbed fast-simulator input once, before any injection."""
    shock_metadata(shock_type)
    shifted = []
    for row in rows:
        old = row["source_departure_time"]
        new = pulse_departure(old, shock_type)
        shifted.append(dict(row, source_departure_time=new,
                            appearance_time=row["appearance_time"] + (new - old)))
    return sorted(shifted, key=lambda row: (row["appearance_time"], row["journey_id"]))


def speed_factor(shock_type: str, line_id: str, physical_origin_stop_id: str, now: float) -> float:
    """Per-tick progress factor, including journeys already on the trunk at onset."""
    if shock_type not in SHOCK_TYPES:
        raise ValueError(f"unknown Route A shock {shock_type!r}")
    start = SPEED_ONSETS.get(shock_type)
    if (start is not None and start <= now < start + SPEED_DURATION
            and line_id in TRUNK_LINES and physical_origin_stop_id in TRUNK_STOPS[:-1]):
        return SPEED_FACTOR
    return 1.0


class SumoSpeedDrop:
    """One episode. Call update before advancing each [now, now+1) SUMO tick."""

    def __init__(self, shock_type: str):
        self.metadata = shock_metadata(shock_type)
        self.start = SPEED_ONSETS.get(shock_type)
        self.original = {}

    def update(self, traci, now: float) -> None:
        if self.start is None:
            return
        if not self.start <= now < self.start + SPEED_DURATION:
            self.restore(traci)
        elif not self.original:
            # SUMO 1.25 exposes the original maximum via lane, not edge.
            # setMaxSpeed on an edge is exact only for homogeneous lane caps.
            for edge in TRUNK_EDGES:
                caps = {traci.lane.getMaxSpeed(f"{edge}_{i}")
                        for i in range(traci.edge.getLaneNumber(edge))}
                if len(caps) != 1:
                    raise RuntimeError(f"expected a common speed limit on {edge}")
                self.original[edge] = caps.pop()
            for edge, cap in self.original.items():
                traci.edge.setMaxSpeed(edge, cap * SPEED_FACTOR)

    def restore(self, traci) -> None:
        for edge, cap in self.original.items():
            traci.edge.setMaxSpeed(edge, cap)
        self.original.clear()
