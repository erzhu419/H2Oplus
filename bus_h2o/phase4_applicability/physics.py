"""Phase 4 physical tapes, common post-horizon recovery and mechanism accounting."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
import math
import random

from bus_h2o.network_b.manifest import LINES, Trip, build_manifest
from bus_h2o.network_b_pilot1c.protocol import _PilotConfig
from .protocol_p4 import DONOR_P4, FRESH_DEV_P4, NOISE, authorize


@dataclass(frozen=True)
class SplitTrip(Trip):
    """Only separate-clock tapes serialize the two additional residuals."""

    delay_link1_s: float = 0.
    delay_link2_s: float = 0.

    def __post_init__(self):
        if self.delay_s or any(not -45 <= x <= 125 or x != round(x)
                               for x in (self.delay_link1_s, self.delay_link2_s)):
            raise ValueError("invalid separate link clocks")


def with_clocks(trip, delay_link1_s=None, delay_link2_s=None):
    if delay_link1_s is None and delay_link2_s is None:
        return trip
    if delay_link1_s is None or delay_link2_s is None:
        raise ValueError("both clock residuals are required")
    return SplitTrip(trip.bus_id, trip.line, trip.depart_time, trip.stops,
                     delay_link1_s=delay_link1_s, delay_link2_s=delay_link2_s)


def link_delay(trip, index):
    if index not in (1, 2):
        return 0.
    return getattr(trip, f"delay_link{index}_s", trip.delay_s / 2)


@dataclass(frozen=True)
class Phase4Config(_PilotConfig):
    """B counts spaces. Parking and separation are independent interventions."""

    parking: bool = False
    independent_lanes: bool = False
    asynchronous: bool = False
    feeder_jitter_s: int = 0
    nested: bool = False

    def __post_init__(self):
        capacity = self.berth_capacity
        if type(capacity) is not int or capacity not in (1, 2, 4):
            raise ValueError("invalid berth capacity")
        # Validate the inherited continuous parameters with the legacy inline
        # default. Its generous flag is deliberately absent from P4 geometry.
        object.__setattr__(self, "berth_capacity", 1)
        super().__post_init__()
        object.__setattr__(self, "berth_capacity", capacity)
        if self.generous_berth or self.independent_lanes and (
                self.flexible_share or self.berth_capacity != 4 or self.parking):
            raise ValueError("use explicit B and captive inline split lanes")
        if type(self.feeder_jitter_s) is not int or not 0 <= self.feeder_jitter_s < self.headway_s / 2:
            raise ValueError("invalid feeder jitter")

    def signal_offset(self, index):
        return (17 * (index - 3)) % self.signal_cycle_s if self.asynchronous else 0


def rider_rank(day, pid):
    return random.Random(f"p4-rank-{day}-{pid}").random()


def _passengers(tape, cfg):
    jitter = random.Random(f"p4-feeder-{cfg.seed}")
    offsets = {}
    for p in tape.passengers:
        if p.kind == "through":
            yield p
            continue
        if cfg.nested and rider_rank(cfg.seed, p.pid) < cfg.flexible_share:
            p = replace(p, eligible_lines=tuple(l for l in LINES if l.endswith(p.origin_stop[:2])))
        if cfg.feeder_jitter_s and p.kind == "transfer":
            key = p.origin_stop, p.depart_time
            if key not in offsets:
                offsets[key] = jitter.randint(-cfg.feeder_jitter_s, cfg.feeder_jitter_s)
            p = replace(p, depart_time=p.depart_time + offsets[key])
        yield p


def _clocks(tape, sigma, kappa):
    """Preserve branch-v1 draws on core launches only, including round-to-even."""
    cfg = tape.config
    rng = random.Random(f"branch-v1-{cfg.seed}")
    innovation = random.Random(f"p4-innovation-{cfg.seed}")
    upper = 125 if cfg.headway_s == 600 else 75

    def residual(z):
        return float(max(-45, min(upper, round(sigma * z / 2))))

    for trip in tape.trips:
        if not cfg.warmup_seconds <= trip.depart_time < cfg.warmup_seconds + cfg.core_window_seconds:
            yield trip
            continue
        z1 = rng.gauss(0, 1)
        x1 = residual(z1)
        if kappa == 1:
            yield replace(trip, delay_s=2 * x1)
        else:
            z2 = kappa * z1 + math.sqrt(1 - kappa ** 2) * innovation.gauss(0, 1)
            yield with_clocks(trip, x1, residual(z2))


def generate(day, cell, *, layout="coupled", berth_capacity=1, flexible_share=.7,
             parking=None, kappa=1., signals=False, feeder_jitter_s=0,
             fixed_hourly_demand=None):
    authorize(day, cell)
    h, regime, rho, pressure = cell
    sigma = float(str(regime).split("_")[-1])
    if (h not in NOISE or sigma not in NOISE[h] or kappa not in (0, .5, 1)
            or rho not in (.5, 2, 5) or pressure not in (.6, .85, 1., 1.15, 1.4)
            or flexible_share not in (0, .35, .7) or fixed_hourly_demand not in (None, 480.)
            or type(berth_capacity) is not int or berth_capacity not in (1, 2, 4)):
        raise ValueError("unregistered Phase 4 cell")
    if layout not in ("coupled", "panel4b", "bridge", "split_lanes", "captive_four"):
        raise ValueError("unknown layout")
    split = layout == "split_lanes"
    if split or layout == "captive_four":
        berth_capacity, flexible_share = 4, 0.
    if parking is None:
        parking = layout == "panel4b" or (berth_capacity > 1 and not split)
    if (layout == "panel4b" and not parking) or (layout == "bridge" and (parking or berth_capacity != 1)):
        raise ValueError("Panel 4B uses parking throughout. Its inline bridge requires B=1")
    nested = layout in ("panel4b", "bridge")
    args = dict(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure,
                berth_capacity=berth_capacity, flexible_share=flexible_share,
                signals=signals, fixed_hourly_demand=fixed_hourly_demand)
    if not (nested or parking or signals or feeder_jitter_s or split or berth_capacity > 1):
        cfg = _PilotConfig(**args)
    else:
        cfg = Phase4Config(**args, parking=parking, independent_lanes=split, nested=nested,
                           asynchronous=signals, feeder_jitter_s=feeder_jitter_s)
    tape = build_manifest(replace(cfg, flexible_share=0.) if nested else cfg)
    if nested or feeder_jitter_s:
        people = sorted(_passengers(tape, cfg), key=lambda p: (p.depart_time, p.pid))
        tape = replace(tape, config=cfg, passengers=tuple(people))
    if day in DONOR_P4:
        # Align dispatch phase before applying the core-window innovation mask.
        recipient = FRESH_DEV_P4[DONOR_P4.index(day)]
        delta = random.Random(recipient).randrange(h // 2) - random.Random(day).randrange(h // 2)
        tape = replace(tape, trips=tuple(replace(t, depart_time=t.depart_time + delta)
                                         for t in tape.trips))
    return replace(tape, trips=tuple(_clocks(tape, sigma, kappa)))


def with_recovery(tape):
    """Twenty extra trips per line at H180, starting after the original drain."""
    c = tape.config
    if c.seed not in FRESH_DEV_P4 or c.pressure_multiplier != 1.4 or c.fixed_hourly_demand is not None:
        raise ValueError("recovery requires an original overload dev tape")
    if any(t.depart_time >= c.service_end_s for t in tape.trips):
        raise ValueError("duplicate recovery")
    extra = tuple(Trip(f"recovery_{line}_{k:02d}", line,
                       c.horizon_s + 180 * k + 90 * (line[0] == "B"), c.route(line))
                  for k in range(20) for line in LINES)
    return replace(tape, config=replace(c, drain_seconds=c.drain_seconds + 5400),
                   trips=tape.trips + tuple(sorted(extra, key=lambda t: t.depart_time)))


def recovery_metrics(original, extended, horizon):
    """Compare complete audits. No post-horizon events may alter a primary record."""
    before, after = original["passenger_ledger"], extended["passenger_ledger"]
    for old, new in zip(before[:2], after[:2]):
        if old != {p: t for p, t in new.items() if t < horizon}:
            raise RuntimeError("recovery changed the original passenger prefix")
    def prefix(result):
        return [row for row in result["log"] if row["decision_time"] < horizon]
    if prefix(original) != prefix(extended):
        raise RuntimeError("recovery changed the original decisions")
    remaining = extended["waiting_combined"]
    return dict(extra_bus_hours=extended["bus_hours"] - original["bus_hours"],
                clearance_s=None if remaining else max(0., max(after[0].values()) - horizon),
                completion_s=None if remaining else max(0., max(after[1].values()) - horizon),
                final_completion=extended["R_combined"], residual_queue=remaining,
                residual_bounds=[0, remaining], additional_denials=sum(after[2].values()) - sum(before[2].values()))


def mechanisms(tape, result):
    """Measure order inversions, capacity queues, and the exact queue integral."""
    cfg = tape.config
    boarded, alighted, _ = result["passenger_ledger"]
    carrier = result["passenger_carrier"]
    trips = {t.bus_id: t for t in tape.trips}
    nominal = {p.pid: p.eligible_lines[0] for p in build_manifest(
        replace(cfg, flexible_share=0.)).passengers if p.kind != "through"}
    counts = Counter()
    flexible = {}
    queue_area = 0.
    for p in tape.passengers:
        queue_area += boarded.get(p.pid, cfg.horizon_s) - p.depart_time
        if len(p.eligible_lines) > 1:
            actual = trips[carrier[p.pid]].line[0] if p.pid in carrier else None
            flexible[p.pid] = actual
            if actual:
                counts[actual] += 1
                counts["reassigned"] += actual != nominal[p.pid][0]

    stops = defaultdict(list)
    history = {}
    for row in result["log"] + list(result["terminal_log"].values()):
        t = trips[row["bus_id"]]
        i = row["stop_index"]
        depart = history.get(t.bus_id, t.depart_time)
        projected = depart + cfg.travel_s(i, 2 * link_delay(t, i))
        if cfg.signals and 3 < i <= 6:
            phase = (depart - cfg.signal_offset(i)) % cfg.signal_cycle_s
            if phase >= 35:
                projected += cfg.signal_cycle_s - phase - int(phase >= 57)
        history[t.bus_id] = row["departure_time"]
        stops[cfg.platform_id(t.line, row["stop_id"])].append(
            (row["arrival_time"], row["departure_time"], t.depart_time, projected))
    for rows in stops.values():
        rows.sort()
        for (a, d, launch, _), (b, e, other, _) in combinations(rows, 2):
            if a < b:
                counts["launch"] += launch > other
                counts["departure"] += d > e
        # Integrate the intersection of each approach delay with periods
        # of full occupancy, excluding clearance gaps between successive buses.
        changes = Counter()
        for a, d, _, _ in rows:
            changes[a] += 1
            changes[d] -= 1
        occupancy = 0
        full = []
        for tick in sorted(changes):
            if occupancy == cfg.berths_per_lane:
                full.append((previous, tick))
            occupancy += changes[tick]
            if occupancy > cfg.berths_per_lane:
                raise RuntimeError("observed platform capacity exceeded")
            previous = tick
        for a, _, _, free in rows:
            wait = sum(max(0, min(end, a) - max(start, free)) for start, end in full)
            counts["wait"] += wait
            counts["blocked"] += wait > 0
    return dict(berth_wait_bus_s=counts["wait"], berth_blocked_arrivals=counts["blocked"],
                schedule_arrival_inversions=counts["launch"], arrival_departure_inversions=counts["departure"],
                flexible_A=counts["A"], flexible_B=counts["B"], flexible_reassigned=counts["reassigned"],
                flexible_carriers=flexible, queue_area_pax_s=queue_area,
                active_bus_hours=result["bus_hours"], denials_core=result["denials_core"],
                denials_bg=result["denials_background"], unserved_core=result["N_core"] - result["completed_core"],
                unserved_bg=result["N_background"] - result["completed_background"],
                R_core=result["R_core"], R_bg=result["R_background"],
                accrued_Y_core=result["Y_core"], accrued_Y_all=result["Y_combined"])


def changed_carriers(reference, live):
    a, b = reference["flexible_carriers"], live["flexible_carriers"]
    if a.keys() != b.keys():
        raise ValueError("incompatible paired riders")
    return {f"{x}_to_{y}": sum(a[p] == x and b[p] == y for p in a)
            for x, y in (("A", "B"), ("B", "A"), (None, "A"), (None, "B"), ("A", None), ("B", None))}
