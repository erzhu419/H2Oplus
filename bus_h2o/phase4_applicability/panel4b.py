"""Stage 4.3 shared-parking experiment and bounded, resumable replay driver."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import gc
from itertools import product
import json
from pathlib import Path
from time import monotonic
from typing import NamedTuple

from . import panel4a as a
from .controllers_p4 import CAP, capacity_policy
from .protocol_p4 import ARTIFACTS, DONOR_P4, FRESH_DEV_P4, PANEL_4B, make_tape_p4

CACHE = ARTIFACTS / "panel4b"
C0, C1 = CAP
PAIRS = {a.M1: a.M0, C1: C0, a.B1: a.B0, a.D1: a.D0}
ARMS = (*a.CORE, *CAP)
PRESSURES = (.6, .85, 1., 1.15)
SHUFFLED = tuple(k + a.SHUFFLE for k in PAIRS)


class Design(NamedTuple):
    h: int
    sigma: int
    rho: float
    p: float
    f: float
    b: int
    layout: str = "panel4b"


def keys(arm):
    return tuple(arm + k[len(arm.split(a.SHUFFLE)[0]):] for k in a.keys(arm.split(a.SHUFFLE)[0]))


def schedule():
    for h, sigma in ((360, 75), (600, 120)):
        for f, b, p in PANEL_4B:
            yield Design(h, sigma, .5, p, f, b)
            if f in (0, .7) and p in (.6, 1.):
                yield Design(h, sigma, 2., p, f, b)
                if b == 1:
                    yield Design(h, sigma, .5, p, f, b, "bridge")
            if f == 0 and b == 4:
                yield Design(h, sigma, .5, p, f, b, "split_lanes")


def shuffle(c):
    return (c.layout == "panel4b" and c.p in (.6, 1., 1.15)
            and ((c.f in (0., .7) and c.b in (1, 4)) or (c.f, c.b) == (.35, 2)))


PLAN = {c: tuple(k for arm in ARMS + (SHUFFLED if shuffle(c) else ()) for k in keys(arm))
        for c in schedule()}


def authorize(day, c, plan):
    if type(day) is not int or day not in FRESH_DEV_P4 or c not in plan:
        raise ValueError("unregistered development day or design")


def manifest(day, c, donor=False):
    authorize(day, c, PLAN)
    if donor:
        if not shuffle(c):
            raise ValueError("unregistered donor design")
        day = DONOR_P4[FRESH_DEV_P4.index(day)]
    m = make_tape_p4(day, c[:4], layout=c.layout, flexible_share=c.f, berth_capacity=c.b)
    cfg = m.config
    if (cfg.parking, cfg.independent_lanes, cfg.berth_capacity, cfg.flexible_share) != (
            c.layout == "panel4b", c.layout == "split_lanes", c.b, c.f):
        raise ValueError("unmatched geometry")
    return a.Tape(cfg, m.trips, m.passengers)


def header(day, c, generation):
    m = manifest(day, c)
    donor = manifest(day, c, True) if shuffle(c) else None
    if donor and [(t.bus_id, t.depart_time) for t in donor.trips] != [
            (t.bus_id, t.depart_time) for t in m.trips]:
        raise ValueError("donor dispatch mismatch")
    return (dict(day=day, cell=list(c), generation=generation, manifest_sha256=m.sha256,
                 donor_day=donor.config.seed if donor else None, donor_sha256=donor.sha256 if donor else None),
            m, donor)


class GuardedSimulator(a.FastSimulator):
    """Record each new bus that actually queues at an already full platform."""

    def __init__(self, tape):
        super().__init__(tape)
        self.saturation = []

    def _approach(self, bus, since):
        super()._approach(bus, since)
        if self.manifest.config.berth_capacity == 2 and self.now == since:
            stop = self._platform(bus)
            if len(self.berths[stop]) >= 2 and self.blocked[stop] and self.blocked[stop][-1][0] == bus:
                self.saturation.append([stop, int(self.now), bus])


def guard(intervals, capacity):
    """Use half-open occupancy, departures before new admissions on every tie."""
    peak = 0
    for platform, times in intervals.items():
        active = 0
        for tick, change in sorted(times):
            active += change
            if not 0 <= active <= capacity:
                raise RuntimeError(f"invalid berth occupancy at {platform} at {tick}")
            peak = max(peak, active)
        if active:
            raise RuntimeError("undrained berth")
    return peak


def occupancy(sim, result):
    changes = defaultdict(list)
    cfg = sim.manifest.config
    for v in result["log"] + list(result["terminal_log"].values()):
        platform = cfg.platform_id(sim.trips[v["bus_id"]].line, v["stop_id"])
        changes[platform].extend(((v["arrival_time"], 1), (v["departure_time"], -1)))
    return dict(peak=guard(changes, cfg.berths_per_lane), saturation=sim.saturation)


def policy(models, arm, seed, tracker, donor=None):
    if arm not in CAP:
        return a.bind(models, arm, seed, tracker, donor)
    if donor is None:
        return capacity_policy(tracker, arm == C1)
    if arm != C1:
        raise ValueError("only a live policy can be shuffled")
    # Keep the reset timetable and estimator history. Replace only the rival
    # state at each decision, including the ETAs used by the occupancy term.
    view = copy(tracker)
    choose = capacity_policy(view, True)

    def choose_shuffled(obs):
        if not 2 <= obs["stop_index"] <= 5:
            return 0
        adjusted, source = donor(obs, tracker)
        vars(view).update(vars(source))
        return choose(adjusted)
    return choose_shuffled


@a.torch.inference_mode()
def episode(models, key, m, donor):
    name, _, n = key.partition("@")
    arm = name.split(a.SHUFFLE)[0]
    seed = int(n) if n else None
    rival = None
    if name != arm:
        other = GuardedSimulator(donor)
        rival = other.tracker = a._DonorTracker(donor, "link_one")
        result = other.run(policy(models, arm, seed, rival), ledger=False)
        a.ledger(other, result)
        donor_guard = occupancy(other, result)
        del other, result
    sim = GuardedSimulator(m)
    result = sim.run(policy(models, arm, seed, sim.tracker, rival))
    row = a.ledger(sim, result)
    row.update(occupancy(sim, result))
    if rival is not None:
        row["donor_guard"] = donor_guard
    x = result["mechanisms"]
    if x["queue_area_pax_s"] != row["W_core"] + row["W_bg"]:
        raise ValueError("queue integral mismatch")
    row.update(berth_wait_seconds=a.integer(x["berth_wait_bus_s"]),
               berth_blocked_count=x["berth_blocked_arrivals"],
               service_order_changes=x["arrival_departure_inversions"],
               schedule_inversions=x["schedule_arrival_inversions"],
               flexible_reassignments=x["flexible_reassigned"])
    return row


def inputs(frozen):
    return dict(panel4a=frozen, panel4b_sha256=a.file_sha(Path(__file__)))


def batch(job):
    day, c, generation = job
    info, m, extra = _module.header(day, c, generation)
    path = _module.CACHE / generation / (a.digest([day, c]) + ".jsonl")
    if not path.exists():
        with path.open("x") as f:
            print(json.dumps(info), file=f)
    allowed = _module.PLAN[c]
    done = a.read_cache(path, info, allowed, resume=True)
    with path.open("a") as f:
        for key in allowed:
            if key not in done:
                row = _module.episode(_models, key, m, extra)
                print(json.dumps([key, row, a.digest([info, key, row])], allow_nan=False),
                      file=f, flush=True)
    gc.collect()
    return len(allowed) - len(done)


def run(module, workers=8):
    """Fork after P2-3E-01, one writer per day and physical design."""
    global _models, _module
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 workers")
    a.worker_init()
    _module = module
    _models, frozen = a.frozen_inputs(load=True)
    bindings = module.inputs(frozen)
    generation = a.digest(bindings)
    folder = module.CACHE / generation
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(bindings, indent=2) + "\n")
    jobs = [(d, c, generation) for c, d in product(module.PLAN, FRESH_DEV_P4)]
    print(generation, len(jobs), "tapes", sum(map(len, module.PLAN.values())) * len(FRESH_DEV_P4),
          "scored episodes", flush=True)
    start = monotonic()
    count = 0
    gc.collect()
    with ProcessPoolExecutor(max_workers=workers, initializer=a.worker_init) as pool:
        tasks = [pool.submit(batch, j) for j in jobs]
        for i, task in enumerate(tasks, 1):
            try:
                count += task.result()
            except Exception:
                print("Failed", jobs[i-1], flush=True)
                for t in tasks:
                    t.cancel()
                raise
            if i % 16 == 0 or i == len(jobs):
                print(i, "/", len(jobs), "tapes,", count, "new episodes,",
                      round(monotonic()-start), "s", flush=True)
                gc.collect()
    gc.collect()


def main(module):
    parser = argparse.ArgumentParser(description=module.__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    run(module, **vars(parser.parse_args()))


if __name__ == "__main__":
    from . import panel4b
    main(panel4b)
