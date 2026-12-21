"""Causal link calibration, rival telemetry, and fixed-lead forecast scoring."""

from collections import deque
from dataclasses import dataclass, replace
from functools import partial
import math
import random

import numpy as np

from bus_h2o.network_b.manifest import ServiceTracker, Trip
from .physics import SplitTrip, link_delay
from bus_h2o.network_b_pilot1c.protocol import OFFLINE
from .protocol_p4 import VAL_ALLOCATION, VAL_SHA256, make_tape_p4


def calibrate(kappa):
    """OLS on realized, rounded core residual pairs, with no dev-day inputs."""
    samples = []
    for day, cell in OFFLINE + VAL_ALLOCATION:
        m = make_tape_p4(day, cell, kappa=kappa)
        start = m.config.warmup_seconds
        samples.extend((link_delay(t, 1), link_delay(t, 2)) for t in m.trips
                       if start <= t.depart_time < start + m.config.core_window_seconds)
    x, y = np.asarray(samples).T
    beta, alpha = np.linalg.lstsq(np.stack((x, np.ones_like(x)), axis=1), y, rcond=None)[0]
    return dict(kappa=kappa, n=len(x), validation_sha256=VAL_SHA256, mean=x.mean(), sd=x.std(),
                alpha=alpha, beta=beta, corr=np.corrcoef(x, y)[0, 1], var_sum=(x+y).var(),
                var_difference=(y-x).var(), rmse_frozen=np.sqrt(np.mean((x-y)**2)),
                rmse_fit=np.sqrt(np.mean((beta*x+alpha-y)**2)))


@dataclass(frozen=True)
class Sensor:
    q: float = 1.
    event_only: bool = False
    delay_s: int = 0
    drop: float = 0.
    calibrated: bool = False

    def __post_init__(self):
        if (self.q not in (0, .5, 1) or self.delay_s not in (0, 30, 60)
                or self.drop not in (0., .25, .5)
                or sum((self.q != 1, self.event_only, bool(self.delay_s), bool(self.drop), self.calibrated)) > 1):
            raise ValueError("unregistered or confounded telemetry arm")

    def factory(self, fit=None):
        if self.q != 1 or self.calibrated:
            if not fit or fit["validation_sha256"] != VAL_SHA256 or fit["sd"] <= 0:
                raise ValueError("missing training calibration")
        return partial(Telemetry, sensor=self, fit=fit)


ARMS = dict(q1=Sensor(), q05=Sensor(q=.5), q0=Sensor(q=0), event=Sensor(event_only=True),
            delay30=Sensor(delay_s=30), delay60=Sensor(delay_s=60),
            drop25=Sensor(drop=.25), drop50=Sensor(drop=.5))


class _Receiver(ServiceTracker):
    """Only sanitized events enter a receiver. No latent trip fields are retained."""

    def update(self, event, sensor, fit):
        kind, trip, i, now, load = event
        bus = trip.bus_id
        if kind == "launch":
            if bus not in self.eta:
                self.by_line[trip.line].append(bus)
            self.launch(trip, now)
            return
        if kind == "arrive" and i == 1 and bus in self.depart0 and not sensor.event_only:
            origin = self.depart0.pop(bus)
            x = now - origin - self.config.travel_s(1)
            if sensor.q != 1:
                eta = random.Random(f"p4-reading-{self.config.seed}-{bus}").gauss(0, 1)
                w = sensor.q * (x-fit["mean"]) / fit["sd"] + math.sqrt(1-sensor.q**2)*eta
                x = fit["mean"] + w*fit["sd"]
                # Do not re-anchor a degraded forecast on the real event time.
                now = origin + self.config.travel_s(1) + x
            if sensor.calibrated:
                x = fit["alpha"] + fit["beta"] * x
            self.est_delay[bus] = 2 * x
        if kind == "depart" and i == 1 and sensor.q != 1:
            # Keep the synthetic service clock until link two has been observed.
            self.eta[bus].pop(1, None)
            return
        if kind == "arrive":
            self.arrive(trip, i, now, load)
        else:
            self.depart(trip, i, now, load)
        # Discard stale predictions when intermediate messages have been lost.
        for j in range(i):
            self.eta[bus].pop(j, None)


class Telemetry:
    """Engine-side event router. Bind the controller only to policy_view."""

    def __init__(self, tape, cross, *, sensor=Sensor(), fit=None):
        if sensor != Sensor() and not sensor.calibrated and any(isinstance(t, SplitTrip) for t in tape.trips):
            raise ValueError("forecast-only experiments require common kappa=1 physics")
        self.sensor, self.fit = sensor, fit
        trips = tuple(Trip(t.bus_id, t.line, t.depart_time, t.stops) for t in tape.trips
                      if not t.bus_id.startswith("recovery_"))
        cfg = tape.config
        if len(trips) != len(tape.trips):
            cfg = replace(cfg, drain_seconds=cfg.drain_seconds-5400)
        public = replace(tape, config=cfg, trips=trips, passengers=())
        self.own, self.rival, self.policy_view = [
            _Receiver(public, cross, forecast_mode="event_only" if sensor.event_only else "link_one")
            for _ in range(3)]
        self.pending = deque()
        self.predictions = []
        self.arrivals = {}
        self.delivered = self.dropped = 0

    def _flush(self, now):
        while self.pending and self.pending[0][3] <= now - self.sensor.delay_s:
            self.rival.update(self.pending.popleft(), self.sensor, self.fit)
            self.delivered += 1

    def _event(self, kind, trip, i, now, load):
        safe = Trip(trip.bus_id, trip.line, trip.depart_time, trip.stops)
        event = kind, safe, i, now, load
        self.own.update(event, self.sensor, self.fit)
        if self.sensor.drop and random.Random(
                f"p4-drop-{self.own.config.seed}-{trip.bus_id}-{i}-{kind}").random() < self.sensor.drop:
            self.dropped += 1
        else:
            self.pending.append(event)
        self._flush(now)

    def launch(self, trip, now):
        self._event("launch", trip, -1, now, 0)

    def arrive(self, trip, index, now, onboard_count=0):
        self.arrivals[trip.bus_id, index] = now
        self._event("arrive", trip, index, now, onboard_count)

    def depart(self, trip, index, now, onboard_count=0):
        self._event("depart", trip, index, now, onboard_count)
        # Sample the other carrier's receiver at actual departure, even if
        # that message was lost. Score arrivals, removing predicted dwell.
        r, line = self.rival, trip.line
        other = ("B" if line[0] == "A" else "A") + line[1:]
        for lead in (1, 2):
            j = index + lead
            if not 2 <= j <= 6:
                continue
            eta = r.eta[trip.bus_id][j] - r.dwell[j]
            candidates = [(self.own.eta[b][j] - r.dwell[j], b) for b in self.own.by_line[other]
                          if j in self.own.eta[b] and (b, j) not in self.arrivals] if j >= 3 else []
            nearest = min(candidates, default=None, key=lambda pair: abs(pair[0]-eta))
            self.predictions.append((lead, j, trip.bus_id, eta, nearest))

    def observe(self, trip, index, now, onboard_count, eligible_count):
        self._flush(now)
        view = self.policy_view
        # Materialize a single line-relative snapshot for the existing encoder
        # and MPC. Internal raw events and both receiver objects stay private.
        view.last, view.last_event_time, view.last_stop_index, view.last_load = {}, {}, {}, {}
        for line in view.by_line:
            src = self.own if line == trip.line else self.rival
            view.by_line[line] = list(src.by_line[line])
            for b in view.by_line[line]:
                view.eta[b] = src.eta[b].copy()
                if b in src.last_event_time:
                    view.last_event_time[b] = src.last_event_time[b]
                    view.last_stop_index[b] = src.last_stop_index[b]
                    view.last_load[b] = src.last_load[b]
            view.last.update((key, value) for key, value in src.last.items() if key[0] == line)
        return view.observe(trip, index, now, onboard_count, eligible_count)

    def score(self):
        rows = {}
        for distance in (1, 2):
            errors, order = [], []
            for lead, i, bus, eta, rival in self.predictions:
                if lead != distance:
                    continue
                actual = self.arrivals[bus, i]
                errors.append(eta - actual)
                if rival:
                    other_eta, other = rival
                    order.append(np.sign(eta-other_eta) != np.sign(actual-self.arrivals[other, i]))
            rows[str(distance)] = dict(n=len(errors), mae=float(np.mean(np.abs(errors))),
                                       rmse=float(np.sqrt(np.mean(np.square(errors)))),
                                       order_pairs=len(order), order_errors=int(sum(order)),
                                       order_error=float(np.mean(order)) if order else None)
        return dict(lead=rows, delivered=self.delivered, dropped=self.dropped)
