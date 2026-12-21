"""Immutable exogenous inputs and shared causal observations for Network B."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import random
from typing import ClassVar, Optional, Tuple


LINES = ("A_EB", "B_EB", "A_WB", "B_WB")


class Provenance:
    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False, separators=(",", ":"))

    @property
    def sha256(self):
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NetworkBConfig(Provenance):
    # Legacy fast scenarios use insertion order for tied berth arrivals.
    native_merge_priority: ClassVar[bool] = False
    seed: int = 42
    n_approach_stops: int = 3
    n_trunk_stops: int = 4
    n_exit_stops: int = 3
    stop_spacing_m: float = 500.0
    bus_capacity: int = 50
    berth_capacity: int = 1
    generous_berth: bool = False
    signals: bool = False
    signal_cycle_s: int = 60
    headway_s: float = 360.0
    approach_time_s: float = 115.0
    warmup_seconds: int = 1800
    core_window_seconds: int = 7200
    tail_seconds: int = 3600
    drain_seconds: int = 1800
    pressure_multiplier: float = 1.0
    rho: float = 2.0
    flexible_share: float = 0.7
    transfer_share: float = 0.1
    fixed_hourly_demand: Optional[float] = None  # Riders per direction, both lines together.
    branch_delay_shock: float = 0.0
    shock_line: str = "B_EB"
    trunk_pulse_shock: int = 0  # Additional local riders in one half-headway.

    def __post_init__(self):
        # Integer spellings of continuous parameters must have the same provenance.
        for name in ("stop_spacing_m", "headway_s", "approach_time_s", "pressure_multiplier",
                     "rho", "flexible_share", "transfer_share", "fixed_hourly_demand",
                     "branch_delay_shock"):
            value = getattr(self, name)
            if value is not None:
                if not math.isfinite(value):
                    raise ValueError(f"non-finite {name}")
                object.__setattr__(self, name, float(value))
        if self.generous_berth:
            object.__setattr__(self, "berth_capacity", 4)
        if (self.n_approach_stops, self.n_exit_stops) != (3, 3) or not 4 <= self.n_trunk_stops <= 6:
            raise ValueError("expected three stops per branch and four to six shared stops")
        if self.headway_s not in (180, 360, 600) or self.stop_spacing_m not in (300, 500, 800):
            raise ValueError("unsupported headway or stop spacing")
        if self.bus_capacity not in (30, 50, 80) or self.berth_capacity != (4 if self.generous_berth else 1):
            raise ValueError("invalid vehicle or berth capacity")
        if not (0 <= self.flexible_share <= 1 and 0 <= self.transfer_share <= 1):
            raise ValueError("shares must be in [0, 1]")
        if self.rho < 0 or self.pressure_multiplier < 0 or (
            self.fixed_hourly_demand is not None and self.fixed_hourly_demand < 0
        ):
            raise ValueError("negative demand")
        if self.shock_line not in LINES or self.branch_delay_shock not in (-90, 0, 90, 150):
            raise ValueError("invalid branch shock")
        if (not isinstance(self.trunk_pulse_shock, int) or self.trunk_pulse_shock < 0
                or self.approach_time_s <= 45 or self.signal_cycle_s < 2):
            raise ValueError("invalid pulse or travel time")
        if min(self.warmup_seconds, self.tail_seconds, self.drain_seconds) < 0 or self.core_window_seconds <= 0:
            raise ValueError("invalid episode windows")

    @property
    def service_end_s(self):
        return self.warmup_seconds + self.core_window_seconds + self.tail_seconds

    @property
    def horizon_s(self):
        return self.service_end_s + self.drain_seconds

    @property
    def independent_lanes(self):
        """The captive four-berth control splits the trunk by carrier."""
        return self.generous_berth and self.flexible_share == 0

    @property
    def berths_per_lane(self):
        return self.berth_capacity // 2 if self.independent_lanes else self.berth_capacity

    def platform_id(self, line, stop):
        """Resolve shared logical stop names to the physical boarding platform."""
        if self.independent_lanes and stop.startswith(("EB_trunk", "WB_trunk")):
            return f"{line[0]}_{stop}"
        return stop

    @property
    def nominal_load(self):
        if self.fixed_hourly_demand is not None:
            return self.fixed_hourly_demand * self.headway_s / 7200
        return 0.8 * self.bus_capacity * self.pressure_multiplier

    @property
    def local_load(self):
        return self.nominal_load / (1 + self.rho)

    @property
    def through_load(self):
        return self.local_load * self.rho

    def travel_s(self, index, delay_s=0.0):
        """Free travel from the preceding stop, with two speed-limited approach links."""
        if index == 0:
            return 6.0
        if index < self.n_approach_stops:
            return self.approach_time_s + delay_s / 2
        if index == self.n_approach_stops:
            return self.stop_spacing_m / 10 + (6 if self.stop_spacing_m == 300 else 4)
        return self.stop_spacing_m / 10 + 3

    def route(self, line):
        direction = line.split("_")[1]
        return tuple([f"{line}_in{i}" for i in range(self.n_approach_stops)]
                     + [f"{direction}_trunk{i}" for i in range(self.n_trunk_stops)]
                     + [f"{line}_out{i}" for i in range(self.n_exit_stops)])


@dataclass(frozen=True)
class Trip:
    bus_id: str
    line: str
    depart_time: float
    stops: Tuple[str, ...]
    delay_s: float = 0.0


@dataclass(frozen=True)
class Passenger:
    pid: str
    depart_time: float
    origin_stop: str
    dest_stop: str
    eligible_lines: Tuple[str, ...]
    cohort_tag: str
    kind: str  # through, local, transfer (timed feeder arrivals), or pulse


@dataclass(frozen=True)
class NetworkBManifest(Provenance):
    config: NetworkBConfig
    trips: Tuple[Trip, ...]
    passengers: Tuple[Passenger, ...]


def _split(total, groups):
    """Balanced integer allocation with at most one rider of rounding error."""
    return [total // groups + int(i < total % groups) for i in range(groups)]


def build_manifest(config=NetworkBConfig()):
    """Generate both tapes once. Shocks never resample ordinary arrivals or launches."""
    c = config
    h = c.headway_s
    origin = random.Random(c.seed).randrange(int(h / 2))
    midpoint = c.warmup_seconds + c.core_window_seconds / 2
    trips = []
    for line in LINES:
        start = origin + (line.startswith("B") * h / 2)
        route = c.route(line)
        for k in range(math.ceil((c.service_end_s - start) / h)):
            depart = start + k * h
            shock = line == c.shock_line and midpoint <= depart < midpoint + h
            trips.append(Trip(f"{line}_{k:03d}", line, depart, route, c.branch_delay_shock if shock else 0.0))
    trips.sort(key=lambda t: (t.depart_time, t.bus_id))

    riders = []

    def add(when, start, end, lines, cohort, kind):
        riders.append(Passenger(f"p{len(riders):07d}", int(when), start, end, lines, cohort, kind))

    # Allocate counts over the entire cohort before rounding to individual services.
    # Separate random streams keep eligibility changes independent of physical ODs.
    windows = (("warmup", 0, c.warmup_seconds),
               ("core", c.warmup_seconds, c.warmup_seconds + c.core_window_seconds),
               ("tail", c.warmup_seconds + c.core_window_seconds, c.service_end_s))
    for tag, begin, end in windows:
        length = end - begin
        runs = 4 * length / h
        through = round(c.through_load * runs)
        local = round(c.nominal_load * runs) - through
        transfers = round(local * c.transfer_share)
        for i, count in enumerate(_split(through, 4)):
            line = LINES[i]
            stops = c.route(line)
            for j in range(count):
                when = begin + (j + 0.5) * length / count
                add(when, stops[j % 2], stops[-3 + j % 3], (line,), tag, "through")

        for d, direction in enumerate(("EB", "WB")):
            lines = LINES[2*d:2*d+2]
            n = _split(local, 2)[d]
            n_transfer = _split(transfers, 2)[d]
            eligible = set(random.Random(f"{c.seed}-{tag}-{d}").sample(range(n), round(c.flexible_share * n)))
            # Feeder deliveries are exogenous batches at the second trunk platform.
            # Their clock starts at interchange entry, with no simulated feeder leg.
            batches = max(1, round(length / h))
            for j in range(n):
                if j < n_transfer:
                    slot = j % batches
                    when = begin + (slot + 0.5) * length / batches
                    index, kind = 1, "transfer"
                else:
                    k = j - n_transfer
                    when = begin + (k + 0.5) * length / (n - n_transfer)
                    index, kind = k % (c.n_trunk_stops - 1), "local"
                line = lines[(j // (c.n_trunk_stops - 1) + index) % 2]
                add(when, f"{direction}_trunk{index}", f"{direction}_trunk{c.n_trunk_stops-1}",
                    lines if j in eligible else (line,), tag, kind)

    for j in range(c.trunk_pulse_shock):
        direction = c.shock_line[2:]
        lines = tuple(line for line in LINES if line.endswith(direction))
        when = midpoint + j * min(h / 2, c.core_window_seconds / 2) / c.trunk_pulse_shock
        eligible = lines if j < round(c.flexible_share * c.trunk_pulse_shock) else (lines[j % 2],)
        add(when, f"{direction}_trunk0", f"{direction}_trunk{c.n_trunk_stops-1}", eligible, "core", "pulse")

    return NetworkBManifest(c, tuple(trips), tuple(sorted(riders, key=lambda p: (p.depart_time, p.pid))))


def require_clean_service(missed, teleports):
    if missed or teleports:
        raise RuntimeError(f"inadmissible service: missed_alightings={missed}, teleports={teleports}")


def summarize(manifest, boarded, alighted, denials, peak, bus_seconds, missed, teleports):
    """Integrate platform and in-vehicle time by immutable entry cohort, in seconds."""
    require_clean_service(missed, teleports)
    ids = {p.pid for p in manifest.passengers}
    if (len(ids) != len(manifest.passengers) or not alighted.keys() <= boarded.keys() <= ids
            or not denials.keys() <= ids):
        raise ValueError("passenger ID mismatch")
    end = manifest.config.horizon_s
    results = dict(missed_alightings=missed, teleports=teleports,
                   peak_active_vehicles=peak, bus_hours=bus_seconds / 3600,
                   manifest_sha256=manifest.sha256)
    for name in ("core", "background", "combined"):
        n = wait = ride = denied = completed = waiting = 0
        for p in manifest.passengers:
            if name != "combined" and (p.cohort_tag == "core") != (name == "core"):
                continue
            b, a = boarded.get(p.pid, end), alighted.get(p.pid, end)
            if not p.depart_time <= b <= a <= end:
                raise ValueError(f"invalid passenger clock for {p.pid}")
            wait += b - p.depart_time
            ride += a - b
            denied += denials.get(p.pid, 0)
            completed += p.pid in alighted
            waiting += p.pid not in boarded
            n += 1
        for key, value in dict(N=n, W=wait / n if n else None, V=ride / n if n else None,
                               Y=(2 * wait + ride) / n if n else None, R=completed / n if n else None,
                               completed=completed, waiting=waiting, onboard=n-waiting-completed,
                               denials=denied).items():
            results[f"{key}_{name}"] = value
    return results


class ServiceTracker:
    """Predict departures from scheduled launches and observed progress only.

    Launch mode observes each speed cap at launch. Link-one mode estimates
    its effect after the first measured traversal. Event-only mode never
    extrapolates a running-time deviation. Unlaunched trips use neutral speeds.
    """

    def __init__(self, manifest, can_use_cross_line=True, *, forecast_mode: str = "launch",
                 oracle_rate: bool = False):
        if forecast_mode not in ("launch", "link_one", "event_only"):
            raise ValueError(f"unknown forecast_mode {forecast_mode!r}")
        self.forecast_mode = forecast_mode
        self.origin = min((trip.depart_time for trip in manifest.trips), default=0.0)
        self.depart0 = {}
        self.est_delay = {}
        self.last_event_time = {}
        self.last_stop_index = {}
        self.last_load = {}
        # Retain the published service and composition. Neither engine passes
        # oracle_rate, which is solely for the isolated analytic calculus test.
        self.config = c = replace(manifest.config, pressure_multiplier=1.0,
                                  fixed_hourly_demand=None, trunk_pulse_shock=0,
                                  branch_delay_shock=0)
        self.cross = can_use_cross_line
        self.by_line = {line: [] for line in LINES}
        self.eta = {}
        self.last = {}
        stops = c.n_trunk_stops - 1
        locals_per_stop = [c.local_load * (1 - c.transfer_share) / stops] * stops
        locals_per_stop[1] += c.local_load * c.transfer_share
        scale = manifest.config.local_load / c.local_load if oracle_rate else 1.0
        self.local_rates = tuple(n * 2 * scale / c.headway_s for n in locals_per_stop) + (0.0,)
        counts = ([c.through_load / 2] * 2 + [0] + locals_per_stop + [c.local_load]
                  + [c.through_load / 3] * 3)
        # Exchange ticks have offsets 0, 2, 4, 7, ... on SUMO's serial
        # clock. Forecast three ticks of service after the final exchange.
        self.dwell = tuple(max(4, math.ceil(2.5 * (n - 1) - 1) + 3) for n in counts)
        for t in manifest.trips:
            self.by_line[t.line].append(t.bus_id)
            self._predict(t, -1, t.depart_time, 0)

    def _predict(self, trip, index, when, delay):
        prediction = self.eta.setdefault(trip.bus_id, {})
        for i in range(index + 1, len(trip.stops)):
            when += self.config.travel_s(i, delay) + self.dwell[i]
            prediction[i] = when

    def _delay(self, trip, index):
        if self.forecast_mode == "launch":
            return trip.delay_s
        if self.forecast_mode == "link_one" and index == 1:
            return self.est_delay.get(trip.bus_id, 0.0)
        return 0.0

    def _record_stop(self, bus, index, now, onboard_count):
        self.last_event_time[bus] = now
        self.last_stop_index[bus] = index
        self.last_load[bus] = onboard_count

    def launch(self, trip, now):
        self._predict(trip, -1, now, self._delay(trip, -1))

    def arrive(self, trip, index, now, onboard_count=0):
        bus = trip.bus_id
        self._record_stop(bus, index, now, onboard_count)
        if self.forecast_mode == "link_one" and index == 1 and bus in self.depart0:
            observed = now - self.depart0[bus]
            estimate = 2.0 * (observed - self.config.travel_s(1, 0.0))
            self.est_delay[bus] = max(-90.0, min(250.0, estimate))
        expected = now + self.dwell[index]
        self.eta[bus][index] = expected
        self._predict(trip, index, expected, self._delay(trip, index))

    def depart(self, trip, index, now, onboard_count=0):
        self._record_stop(trip.bus_id, index, now, onboard_count)
        if self.forecast_mode == "link_one" and index == 0:
            self.depart0[trip.bus_id] = now
        self.last[trip.line, index] = now
        self.eta[trip.bus_id].pop(index)
        self._predict(trip, index, now, self._delay(trip, index))

    def _next(self, line, index, now, exclude):
        predictions = (self.eta[b][index] for b in self.by_line[line]
                       if b != exclude and index in self.eta[b])
        earliest = min(predictions, default=None)
        return None if earliest is None else max(0.0, earliest - now)

    def observe(self, trip, index, now, onboard_count, eligible_count):
        c = self.config
        line = trip.line
        premerge = c.n_approach_stops - 1
        trunk = premerge < index <= premerge + c.n_trunk_stops
        control = index == premerge or trunk
        first = max(0, index - premerge)
        rate = sum(self.local_rates[first:]) if control else 0.0
        last = self.last.get((line, index))
        previous = now - last if last is not None else None
        following = self._next(line, index, now, trip.bus_id)
        g_minus = g_plus = competing_eta = None
        if self.cross and control:
            other = ("B" if line[0] == "A" else "A") + line[1:]
            competing_eta = self._next(other, index, now, trip.bus_id)
            other_last = self.last.get((other, index))
            other_gap = now - other_last if other_last is not None else None
            g_minus = min((v for v in (previous, other_gap) if v is not None), default=None)
            g_plus = min((v for v in (following, competing_eta) if v is not None), default=None)

        return dict(bus_id=trip.bus_id, line=line, stop_id=trip.stops[index], stop_index=index,
                    time=now, premerge=index == premerge, trunk=trunk, control=control,
                    headway_s=c.headway_s, forward_headway=previous, backward_headway=following,
                    can_use_cross_line=self.cross, g_minus=g_minus, g_plus=g_plus,
                    competing_eta=competing_eta, onboard=onboard_count, capacity=c.bus_capacity,
                    eligible_queue=eligible_count, arrival_rate=rate * c.flexible_share,
                    captive_rate=rate * (1 - c.flexible_share) / 2,
                    downstream_stops=max(0, len(self.local_rates) - first - 1) if control else 0)
