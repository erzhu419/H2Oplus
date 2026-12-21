"""Recompute decisions in SUMO and fast engines for the locked 32 sentinels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c.native import _ledger
from bus_h2o.route_a_control_screen.network_b_live import CHECKS, _digest, _premature, _visits

from .d5_diagnostics import B1, M1, Portfolio, TREES
from .protocol_p3 import ARTIFACTS, FRESH_DEV_BLOCK_1, STRESS, make_tape_p3
from .screen import metrics

ARMS = (M1, "L_MPC_s5fix", "one_move_MPC_p8", "Laskaris_2018_merge", B1, TREES[1],
        "ArchB_plain", "ArchB_drop_L1")
JOBS = tuple(product(FRESH_DEV_BLOCK_1[:2], STRESS, ARMS))


def _initialize(portfolio):
    global _portfolio
    torch.set_num_threads(1)
    _portfolio = portfolio


@torch.inference_mode()
def _episode(job):
    if job not in JOBS:
        raise ValueError("unknown native sentinel")
    day, cell, arm = job
    tape = make_tape_p3(day, cell)

    def bind(tracker):
        return _portfolio.bind(arm, tracker, seed=42)

    sim = FastSimulator(tape, forecast_mode="link_one")
    fast = sim.run(bind(sim.tracker))
    with TemporaryDirectory(prefix="phase3-native-") as directory:
        native = run_sumo_episode(tape, None, directory, forecast_mode="link_one",
                                  policy_factory=bind, include_passenger_ledger=True)
    fv, nv = _visits(fast), _visits(native)
    fp = _ledger(tape, (sim.boarded, sim.alighted, sim.denials), sim.carrier)
    np = _ledger(tape, native["passenger_ledger"], native["passenger_carrier"])
    visit_diffs = sorted(k for k in fv.keys() | nv.keys() if fv.get(k) != nv.get(k))
    pax_diffs = [(a, b) for a, b in zip(fp, np) if a != b]
    different = sorted(k for k in (fast.keys() & native.keys()) - {"log", "terminal_log"}
                       if fast[k] != native[k])
    return dict(day=day, cell=cell, arm=arm, forecast="link_one", manifest_sha256=tape.sha256,
                training_seed=42 if arm in (B1, "ArchB_plain", "ArchB_drop_L1") else None,
                version=native["version"], Y_core=native["Y_core"],
                delta_Y_core=native["Y_core"] - fast["Y_core"],
                fast=metrics(fast, arm), sumo=metrics(native, arm),
                stop_visits=len(nv), passenger_ids_reconciled=native["passenger_ids_reconciled"],
                premature_departures=_premature(nv), fast_premature_departures=_premature(fv),
                missed_alightings=native["missed_alightings"], teleports=native["teleports"],
                warnings=native["warnings"], different_metrics=different,
                different_visits=len(visit_diffs), different_passengers=len(pax_diffs),
                first_visit_diff=[fv.get(visit_diffs[0]), nv.get(visit_diffs[0])] if visit_diffs else None,
                first_passenger_diff=pax_diffs[0] if pax_diffs else None,
                fast_passenger_sha256=_digest(fp), sumo_passenger_sha256=_digest(np))


def _summary(rows):
    totals = {key: sum(row[key] for row in rows) for key in (
        *CHECKS, "fast_premature_departures", "different_visits", "different_passengers",
        "stop_visits", "passenger_ids_reconciled")}
    totals["passengers"] = totals.pop("passenger_ids_reconciled")
    actual = {(r["day"], tuple(r["cell"]), r["arm"]) for r in rows}
    exact = sum(r["version"] == "SUMO 1.25.0" and r["forecast"] == "link_one"
                and not (r["different_visits"] or r["different_passengers"] or r["different_metrics"])
                and r["fast_passenger_sha256"] == r["sumo_passenger_sha256"]
                and r["fast"] == r["sumo"] and r["delta_Y_core"] == 0
                for r in rows)
    passed = (actual == set(JOBS) and exact == len(rows) == len(JOBS)
              and not any(totals[key] for key in (*CHECKS, "fast_premature_departures")))
    return dict(totals, episodes=len(rows), exact_episodes=exact, passed=passed,
                different_metrics=sum(len(r["different_metrics"]) for r in rows),
                max_abs_delta_Y_core=max((abs(r["delta_Y_core"]) for r in rows), default=None))


def verify(workers=6):
    started = perf_counter()
    torch.set_num_threads(1)
    portfolio = Portfolio(("d1", "d2", "trees", "frozen"))
    with ProcessPoolExecutor(workers, initializer=_initialize, initargs=(portfolio,)) as pool:
        rows = list(pool.map(_episode, JOBS))
    return dict(trials=rows, summary=_summary(rows), contract_sha256=portfolio.contract,
                wall_s=perf_counter() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    result = verify(parser.parse_args().workers)
    (ARTIFACTS / "native.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"], flush=True)
    if not result["summary"]["passed"]:
        raise SystemExit("native sentinel mismatch")
