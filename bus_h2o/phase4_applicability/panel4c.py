"""Link correlation and causal forecast perturbations on paired traffic days."""

from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

from . import panel4a as a, panel4b as b
from .forecasts import Sensor
from .physics import link_delay
from .protocol_p4 import ARTIFACTS, DIAGNOSTICS, VAL_SHA256, make_tape_p4

CACHE = ARTIFACTS / "panel4c"
KAPPAS = (1., .5, 0.)
H180 = tuple(a.Cell(180, 36, r, p) for r, p in product((.5, 2.), (.6, 1.)))
GROUPS = dict(Broad=a.BRIDGE, Stressed=a.STRESS, H180=H180)
MC, BC = a.M1 + "_cal", a.B1 + "_cal"
CAL = {MC: a.M1, BC: a.B1}
PHYSICAL = (a.M0, a.M1, MC, a.P8, a.LASK, a.B0, a.B1, BC, a.D1, a.A1)
SENSORS = dict(clean=Sensor(), q05=Sensor(q=.5), q00=Sensor(q=0), event_only=Sensor(event_only=True),
               delayed_30s=Sensor(delay_s=30), delayed_60s=Sensor(delay_s=60),
               missing_25pct=Sensor(drop=.25), missing_50pct=Sensor(drop=.5))
QUALITY = (a.M0, a.M1, a.B0, a.B1, a.P8, a.LASK)


class Design(NamedTuple):
    h: int
    sigma: int
    rho: float
    p: float
    kappa: float

    @property
    def origin(self):
        return a.Cell(*self[:4])


def keys(arm):
    base = CAL.get(arm, arm)
    return tuple(arm + k[len(base):] for k in a.keys(base))


def schedule(c):
    for arm in PHYSICAL:
        yield from keys(arm)
    if c.kappa == 1 and c.origin in a.BRIDGE:
        for regime in SENSORS:
            if regime != "clean":
                for arm in QUALITY:
                    yield from (regime + "/" + k for k in keys(arm))


PLAN = {c: tuple(schedule(c)) for c in (Design(*cell[:4], k)
        for cell, k in product(a.BRIDGE + H180, KAPPAS))}


def frozen_calibration():
    """Use only the archived Stage 4.1 OFFLINE + VAL_P4 fits."""
    evidence = json.loads((DIAGNOSTICS / "stage41_physics_native_report.json").read_bytes())["scientific_evidence"]
    audit = evidence["audit"]
    fits = {r["kappa"]: r for r in audit["fits"]}
    if tuple(fits) != KAPPAS or any(r["n"] != 5120 or r["validation_sha256"] != VAL_SHA256
                                    for r in fits.values()):
        raise ValueError("missing or incompatible Phase 4 calibration")
    return fits


def inputs(frozen):
    global _generation_a, _fits
    _generation_a = a.digest(frozen)
    _fits = frozen_calibration()
    return dict(b.inputs(frozen), panel4c_sha256=a.file_sha(Path(__file__)),
                forecasts_sha256=a.file_sha(Path(__file__).with_name("forecasts.py")),
                fits=list(_fits.values()))


def clocks(m):
    """Sufficient statistics of realized rounded, clipped core-launch residuals."""
    start = m.config.warmup_seconds
    xy = [(int(link_delay(t, 1)), int(link_delay(t, 2))) for t in m.trips
          if start <= t.depart_time < start + m.config.core_window_seconds]
    return [len(xy), sum(x for x, y in xy), sum(y for x, y in xy),
            sum(x*x for x, y in xy), sum(y*y for x, y in xy), sum(x*y for x, y in xy)]


def bridge_rows(day, c, m):
    """Bind prior outcomes to this exact tape and the verified deployment."""
    if c.kappa != 1:
        return {}
    path = a.CACHE / _generation_a / (m.sha256 + ".jsonl")
    if not path.exists():
        return {}
    with path.open() as f:
        info = json.loads(next(f))
    if (info["manifest_sha256"] != m.sha256 or info["generation"] != _generation_a
            or info["cell"] != list(c.origin) or info["day"] != day):
        raise ValueError("mismatched Stage 4.2 cache")
    return a.read_cache(path, info, a.PLAN[c.origin])


def header(day, c, generation):
    b.authorize(day, c, PLAN)
    tape = make_tape_p4(day, c[:4], kappa=c.kappa)
    m = a.Tape(tape.config, tape.trips, tape.passengers)
    cached = bridge_rows(day, c, m)
    matched = [k for k in PLAN[c] if k in cached]
    return (dict(day=day, cell=list(c), generation=generation, manifest_sha256=m.sha256,
                 clocks=clocks(m), reused=matched), m, (c, cached))


def deploy(models, arm, seed, tracker):
    # Only the sanitized snapshot may reach an encoder or planner.
    view = getattr(tracker, "policy_view", tracker)
    if view.forecast_mode not in ("event_only", "link_one") or not view.cross or view.config.nominal_load != 40:
        raise ValueError("unexpected information set")
    if arm == a.LASK:
        if view.forecast_mode == "event_only":
            # The frozen D2 factory accepts link_one only. Apply its unmodified
            # merge rule, clip and projection to the event-only public snapshot.
            d2 = a.d2_classical
            parameter = models[arm]["selected"][arm]

            def event_merge(obs):
                if obs["stop_index"] not in d2.CONTROL_STOPS:
                    return 0
                return d2.project(obs, min(60., max(0., d2._merge(obs, view, parameter))))
            return event_merge
        return a.d2_classical.make_policy(arm, view, models[arm])
    if arm in a.d1_mpc.ARMS:
        return a.d1_mpc.make_policy(arm, view)
    return a.Actor(view, models[arm, seed], arm.endswith("_L1"))


def error_totals(tracker):
    """Retain the raw counts and sums needed for pooled lead-specific scores."""
    totals = [[0, 0., 0., 0, 0] for _ in range(2)]

    def sign(x):
        return int(x > 0) - int(x < 0)

    for lead, j, bus, eta, rival in tracker.predictions:
        actual = tracker.arrivals[bus, j]
        error = eta - actual
        row = totals[lead-1]
        row[0] += 1
        row[1] += abs(error)
        row[2] += error**2
        if rival:
            other_eta, other = rival
            row[3] += 1
            row[4] += int(sign(eta-other_eta) != sign(actual-tracker.arrivals[other, j]))
    return dict(lead=totals, delivered=tracker.delivered, dropped=tracker.dropped)


@a.torch.inference_mode()
def episode(models, key, m, extra):
    c, cached = extra
    regime, _, policy = key.rpartition("/")
    name, _, number = policy.partition("@")
    seed = int(number) if number else None
    arm = CAL.get(name, name)
    scored = c.kappa == 1 and c.origin in a.BRIDGE and name in QUALITY
    if key in cached and not scored:
        return cached[key]
    if name in CAL:
        mode = Sensor(calibrated=True).factory(_fits[c.kappa])
    elif scored:
        mode = SENSORS[regime or "clean"].factory(_fits[1.])
    else:
        mode = "link_one"
    sim = a.FastSimulator(m, forecast_mode=mode)
    result = sim.run(deploy(models, arm, seed, sim.tracker), ledger=False)
    row = a.ledger(sim, result)
    if key in cached:
        # Prior files lack ETA observations. Recompute these online, requiring
        # exact equality of the full welfare ledger before reusing the row.
        if row != cached[key]:
            raise ValueError("clean telemetry failed Stage 4.2 reconciliation")
        row = cached[key].copy()
    if scored:
        row["errors"] = error_totals(sim.tracker)
    return row


if __name__ == "__main__":
    from . import panel4c
    b.main(panel4c)
