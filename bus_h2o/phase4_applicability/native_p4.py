"""Live, independently controlled SUMO and fast replays for the Stage 4.1 audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
import os
from tempfile import TemporaryDirectory

import torch

from bus_h2o.network_b.manifest import LINES, Trip
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.route_a_control_screen.network_b_live import _digest, _premature, _visits
from .controllers_p4 import FROZEN, bind, frozen_student
from .fast import FastSimulator
from .forecasts import Sensor
from .physics import changed_carriers, mechanisms, recovery_metrics, with_recovery
from .protocol_p4 import ARTIFACTS, FRESH_DEV_P4, make_tape_p4

ANCHOR = (360, 75, .5, 1.)
REGIMES = {
    "Historical inline B1": (ANCHOR, {}),
    "Nested inline B1": (ANCHOR, dict(layout="bridge")),
    **{f"Nested parking B{b}": (ANCHOR, dict(layout="panel4b", berth_capacity=b)) for b in (1, 2, 4)},
    "Nested f0.35 B2 p0.85": ((360, 75, .5, .85), dict(layout="panel4b", berth_capacity=2, flexible_share=.35)),
    "H180 sigma22.5": ((180, 22.5, .5, 1.), {}),
    "H180 sigma36": ((180, 36, .5, 1.), {}),
    "Async signals": (ANCHOR, dict(signals=True)),
    "Feeder jitter 30s": (ANCHOR, dict(feeder_jitter_s=30)),
    "Shoulder p1.15": ((360, 75, .5, 1.15), {}),
    "Overload p1.4": ((360, 75, .5, 1.4), {}),
    "split_lanes": (ANCHOR, dict(layout="split_lanes")),
    "captive_four": (ANCHOR, dict(layout="captive_four")),
    "H360 sigma72 rho5": ((360, 72, 5., 1.), {}),
    **{f"H{h} 480 per hour": ((h, 0., 2., 1.), dict(fixed_hourly_demand=480.))
       for h in (180, 360, 600)},
    **{f"H{h} kappa{k}": ((h, sigma, .5, 1.), dict(kappa=k))
       for h, sigma in ((180, 36), (360, 75), (600, 120)) for k in (.5, 0.)},
}
DAYS = FRESH_DEV_P4[:2]
JOBS = tuple(product(REGIMES, DAYS))
CHECKS = ("premature_departures", "missed_alightings", "teleports", "warnings")


def _initialize():
    global _student
    torch.set_num_threads(1)
    _student = frozen_student()


def _pair(tape, factory, recovery=False):
    mode = Sensor().factory() if recovery else "link_one"

    def choose(tracker):
        return factory(getattr(tracker, "policy_view", tracker))

    sim = FastSimulator(tape, forecast_mode=mode)
    fast = sim.run(choose(sim.tracker))
    with TemporaryDirectory(prefix="p4-sumo-") as directory:
        native = run_sumo_episode(tape, None, directory, policy_factory=choose,
                                  include_passenger_ledger=True, forecast_mode=mode)
    native["mechanisms"] = mechanisms(tape, native)
    return fast, native


def _compare(tape, fast, native):
    fv, nv = _visits(fast), _visits(native)
    if fv.keys() != nv.keys() or len(nv) != sum(len(t.stops) for t in tape.trips):
        raise RuntimeError("missing or duplicate visits")
    diffs = sorted((k for k in nv if nv[k] != fv[k]), key=lambda k: (nv[k]["arrival_time"], k))
    timing = ("arrival_time", "decision_time", "departure_time", "last_exchange")
    clocks = [k for k in diffs if any(fv[k][field] != nv[k][field] for field in timing)]
    def ledger(result):
        boards, exits, denials = result["passenger_ledger"]
        carriers = result["passenger_carrier"]
        return [(p.pid, float(boards.get(p.pid, -1)), float(exits.get(p.pid, -1)),
                 carriers.get(p.pid), denials[p.pid]) for p in tape.passengers]
    a, b = ledger(fast), ledger(native)
    safety = {k: native[k] for k in CHECKS[1:]}
    safety["premature_departures"] = _premature(fv) + _premature(nv)
    if any(safety.values()):
        raise RuntimeError(f"inadmissible episode {safety}")
    def summary(result):
        return {k: v for k, v in result["mechanisms"].items() if k != "flexible_carriers"}
    return dict(version=native["version"], safety=safety, manifest_sha256=tape.sha256,
                visits=len(nv), different_visits=len(diffs), different_clocks=len(clocks),
                different_actions=sum(fv[k]["hold"] != nv[k]["hold"] for k in diffs),
                first_clock_diff=([fv[clocks[0]], nv[clocks[0]]] if clocks else None),
                directions={d: sum(d in k[0] for k in nv) for d in ("EB", "WB")},
                passengers=len(b), different_passengers=sum(x != y for x, y in zip(a, b)),
                differences={name: sum(x[j] != y[j] for x, y in zip(a, b))
                             for j, name in enumerate(("boarding", "alighting", "carrier", "denial"), 1)},
                fast_digest=_digest(a), native_digest=_digest(b), peak=native["peak_berth_occupancy"],
                fast=summary(fast), native=summary(native),
                delta_Y_core=native["Y_core"]-fast["Y_core"] if b else None)


def _contrasts(results):
    contrasts = {}
    for arm in FROZEN[1:]:
        values = {}
        for engine in ("fast", "native"):
            ref, live = results[FROZEN[0]][engine], results[arm][engine]
            values[engine] = dict(gain_core=ref["accrued_Y_core"]-live["accrued_Y_core"],
                                  gain_all=ref["accrued_Y_all"]-live["accrued_Y_all"])
        for key in ("gain_core", "gain_all"):
            values["delta_"+key] = values["native"][key]-values["fast"][key]
        contrasts[arm] = values
    return contrasts


@torch.inference_mode()
def _day(job):
    if job not in JOBS:
        raise ValueError("unauthorized sentinel")
    name, day = job
    cell, kwargs = REGIMES[name]
    tape = make_tape_p4(day, cell, **kwargs)
    rows, extra = {}, {}
    recovery = with_recovery(tape) if cell[-1] == 1.4 else None
    for arm in FROZEN:
        def factory(tracker):
            return bind(arm, tracker, _student)
        fast, native = _pair(tape, factory)
        row = rows[arm] = _compare(tape, fast, native)
        if arm == FROZEN[0]:
            reference = (fast["mechanisms"], native["mechanisms"])
        else:
            row["carrier_changes"] = [changed_carriers(ref, r["mechanisms"])
                                      for ref, r in zip(reference, (fast, native))]
        if recovery:
            ef, en = _pair(recovery, factory, True)
            extra[arm] = _compare(recovery, ef, en)
            for key, base, extended in (("fast", fast, ef), ("native", native, en)):
                extra[arm][key]["recovery"] = recovery_metrics(base, extended, tape.config.horizon_s)
    record = dict(regime=name, day=day, cell=cell, settings=kwargs, arms=rows, contrasts=_contrasts(rows))
    if extra:
        record["recovery"] = extra
    print(name, day, [r["different_passengers"] for r in rows.values()], flush=True)
    return record


def fixture(b, parking, simultaneous=False):
    """Identical free arrivals in both directions. Major movements hold first."""
    m = make_tape_p4(DAYS[0], (360, 0., .5, 1.), berth_capacity=b, parking=parking)
    trips = tuple(Trip(line, line, 0, m.config.route(line)) for line in LINES)
    tape = replace(m, trips=trips, passengers=())
    def control(obs):
        if obs["line"] in ("B_EB", "A_WB") and obs["stop_index"] == 3:
            return 2 if simultaneous else 30
        return 0
    fast, native = _pair(tape, lambda _: control)
    result = _compare(tape, fast, native)
    result.update(B=b, parking=parking, simultaneous=simultaneous)
    for key, run in (("fast", fast), ("native", native)):
        visits = _visits(run)
        result[key]["merge"] = {line: [visits[line, 3][k] for k in ("arrival_time", "departure_time")]
                                 for line in LINES}
    return result


def run(workers=6, *, write=True):
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("invalid native worker count")
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize) as pool:
        records = list(pool.map(_day, JOBS))
    fixtures = [fixture(b, park, simultaneous) for b, park in product((1, 2, 4), (False, True))
                for simultaneous in ((False, True) if b > 1 else (False,))]
    result = dict(days=DAYS, workers=workers, frozen_seed=42, records=records, fixtures=fixtures)
    if write:
        ARTIFACTS.mkdir(exist_ok=True, parents=True)
        (ARTIFACTS / "native.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
