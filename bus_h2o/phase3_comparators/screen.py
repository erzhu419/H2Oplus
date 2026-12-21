"""Run frozen, paired Phase 3 screens and retain complete episode metrics."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest
from bus_h2o.network_b_pilot1c.protocol import menu
from bus_h2o.route_a_control_screen.network_b_live import _premature, _visits

from . import d0_static, d1_mpc, d2_classical
from .d5_diagnostics import (ABLATIONS, B1, FROZEN, M1, Portfolio, SEEDS, SHUFFLE, SUPPORT, TREES)
from .protocol_p3 import ARTIFACTS, CELLS, DONOR_P3, FRESH_DEV_P3, LAYOUTS, make_tape_p3

GROUPS = dict(d0=d0_static.ARMS, d1=(*d1_mpc.ARMS, M1 + SHUFFLE), d2=d2_classical.ARMS,
              trees=TREES, frozen=(*FROZEN, *ABLATIONS, B1 + SHUFFLE),
              support=(*SUPPORT, SUPPORT[1] + SHUFFLE, SUPPORT[3] + SHUFFLE))
METRICS = ("Y_core", "Y_background", "Y_all", "denials_core", "denials_background",
           "denials_all", "R_core", "R_background", "bus_hours")


class _SharedTape(NetworkBManifest):
    """The immutable manifest is shared by every policy running the same day-cell."""

    @cached_property
    def sha256(self):
        return super().sha256


def metrics(result, arm):
    if result["missed_alightings"] or result["teleports"] or _premature(_visits(result)):
        raise ValueError("incomplete mandatory service")
    if arm not in ("own_line_h_H", *d2_classical.CONTINUOUS):
        if any(v["hold"] not in menu(v) for v in result["log"]):
            raise ValueError("command outside common menu")
    fields = {k: result[k] for k in METRICS if k in result}
    # Service events are integer seconds. Recover the exact numerators before division.
    for group in ("core", "background"):
        n = result["N_" + group]
        fields["N_" + group] = n
        fields["seconds_" + group] = round(n * result["Y_" + group])
    total = fields["seconds_core"] + fields["seconds_background"]
    fields["Y_all"] = total / (fields["N_core"] + fields["N_background"])
    if fields["Y_all"] != result["Y_combined"]:
        raise ValueError("inconsistent total passenger cost")
    fields["denials_all"] = result["denials_combined"]
    return fields


def jobs(group):
    return product([group], FRESH_DEV_P3, CELLS, LAYOUTS if group == "support" else ["coupled"],
                   SEEDS if group == "frozen" else [None])


@torch.inference_mode()
def _trial(job):
    group, day, cell, layout, seed = job
    original = make_tape_p3(day, cell, layout=layout)
    tape = _SharedTape(original.config, original.trips, original.passengers)
    result = {}
    for arm in GROUPS[group]:
        policy_name = arm[:-len(SHUFFLE)] if arm.endswith(SHUFFLE) else arm
        donor = (_portfolio.placebo(policy_name, seed, tape, cell, layout)
                 if arm.endswith(SHUFFLE) else None)
        sim = FastSimulator(tape, forecast_mode="link_one")
        scores = sim.run(_portfolio.bind(policy_name, sim.tracker, seed, donor))
        result[arm] = metrics(scores, arm)
    return dict(day=day, cell=cell, seed=seed, layout=layout, manifest_sha256=tape.sha256,
                donor=DONOR_P3[FRESH_DEV_P3.index(day)] if any(a.endswith(SHUFFLE) for a in result)
                else None, arms=result)


def signature(group, portfolio):
    source = {"d0": "d0_static", "d1": "d1_mpc", "d2": "d2_classical"}.get(group, "fit_students")
    files = [Path(__file__).with_name(name + ".py")
             for name in ("protocol_p3", "screen", "d5_diagnostics", source)]
    return dict(contract_sha256=portfolio.contract,
                fit_sha256=sha256(json.dumps(portfolio.fit.get(group), sort_keys=True).encode()).hexdigest(),
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files})


def run(groups, workers):
    global _portfolio
    torch.set_num_threads(1)
    _portfolio = Portfolio(groups)
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for group in groups:
            path = ARTIFACTS / (group + ".jsonl")
            todo = list(jobs(group))
            header = signature(group, _portfolio)
            with path.open("w") as stream:
                print(json.dumps(header), file=stream, flush=True)
                tasks = [pool.submit(_trial, j) for j in todo]
                for i, future in enumerate(as_completed(tasks), 1):
                    print(json.dumps(future.result(), allow_nan=False), file=stream, flush=True)
                    if i % 32 == 0:
                        print(group, i, "/", len(tasks), round(perf_counter() - start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", choices=tuple(GROUPS), nargs="+")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    run(args.groups, args.workers)
