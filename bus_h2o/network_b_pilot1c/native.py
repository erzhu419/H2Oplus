"""Fresh transfer to SUMO 1.25.0 with independent decisions and full ledger checks."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.route_a_control_screen.network_b_live import (
    CHECKS, METRICS, _digest, _passengers, _premature, _visits,
)

from .model import Actor
from .opponents import make_policy
from .protocol import FRESH_PANEL_A, HIGHLIGHTS, make_tape


PLANNERS = ("L0_MPC_matched", "L_MPC_matched", "one_move_MPC")
LEARNED = ("BC_MPC_student", "RL0_hybrid", "RL1_hybrid")
ARMS = PLANNERS + LEARNED
L0_STUDENT = ("BC_MPC_student_L0",)


def _ledger(tape, clocks, carrier):
    # Distinguish passengers served by different vehicles even on tied clocks.
    return [row + (carrier.get(row[0]),) for row in _passengers(tape, *clocks)]


def _episode(job, policies, penalties):
    day, cell, arm = job
    tape = make_tape(day, cell)

    def bind(tracker):
        if arm in PLANNERS:
            return make_policy(arm, tracker, penalties)
        return Actor(tracker, *policies[arm])

    sim = FastSimulator(tape, forecast_mode="link_one")
    fast = sim.run(bind(sim.tracker))
    with TemporaryDirectory(prefix="pilot1c-native-") as directory:
        native = run_sumo_episode(tape, None, directory, forecast_mode="link_one",
                                  policy_factory=bind, include_passenger_ledger=True)

    fv, nv = _visits(fast), _visits(native)
    fp = _ledger(tape, (sim.boarded, sim.alighted, sim.denials), sim.carrier)
    np = _ledger(tape, native["passenger_ledger"], native["passenger_carrier"])
    different_metrics = sorted(k for k in (fast.keys() & native.keys()) - {"log", "terminal_log"}
                               if fast[k] != native[k])
    return dict(
        day=day, cell=cell, arm=arm, manifest_sha256=tape.sha256, version=native["version"],
        Y_core=native["Y_core"], delta_Y_core=native["Y_core"] - fast["Y_core"],
        fast={k: fast[k] for k in METRICS}, sumo={k: native[k] for k in METRICS},
        stop_visits=len(nv), passenger_ids_reconciled=native["passenger_ids_reconciled"],
        premature_departures=_premature(nv), fast_premature_departures=_premature(fv),
        missed_alightings=native["missed_alightings"], teleports=native["teleports"],
        warnings=native["warnings"], different_metrics=different_metrics,
        different_visits=sum(fv.get(k) != nv.get(k) for k in fv.keys() | nv.keys()),
        different_passengers=sum(a != b for a, b in zip(fp, np)),
        fast_passenger_sha256=_digest(fp), sumo_passenger_sha256=_digest(np),
    )


def _summary(rows, arms=ARMS):
    totals = {key: sum(r[key] for r in rows) for key in (
        *CHECKS, "fast_premature_departures", "different_visits", "different_passengers",
        "stop_visits", "passenger_ids_reconciled")}
    totals["passengers"] = totals.pop("passenger_ids_reconciled")
    exact = sum(not (r["different_visits"] or r["different_passengers"] or r["different_metrics"])
                and r["fast_passenger_sha256"] == r["sumo_passenger_sha256"]
                and r["fast"] == r["sumo"]
                for r in rows)
    expected = set(product(FRESH_PANEL_A, HIGHLIGHTS, arms))
    actual = {(r["day"], tuple(r["cell"]), r["arm"]) for r in rows}
    clean = all(r["version"] == "SUMO 1.25.0" and r["delta_Y_core"] == 0 for r in rows)
    passed = (actual == expected and exact == len(rows) == len(expected) and clean
              and not any(totals[key] for key in (*CHECKS, "fast_premature_departures")))
    return dict(totals, episodes=len(rows), exact_episodes=exact, passed=passed,
                different_metrics=sum(len(r["different_metrics"]) for r in rows),
                max_abs_delta_Y_core=max(abs(r["delta_Y_core"]) for r in rows))


def _initialize(policies, penalties):
    # One process per native runtime. Load frozen CPU weights once per worker.
    global _policies, _penalties
    torch.set_num_threads(1)
    _policies, _penalties = policies, penalties


def _worker(job):
    return _episode(job, _policies, _penalties)


def verify(policies, penalties, workers=8, *, restricted_student=False):
    """Reconcile the original 48 episodes or the eight additional L0 student episodes."""
    started = perf_counter()
    arms = L0_STUDENT if restricted_student else ARMS
    frozen = {a: (deepcopy(policies[a][0]).cpu().eval(), policies[a][1])
              for a in arms if a not in PLANNERS}
    jobs = list(product(FRESH_PANEL_A, HIGHLIGHTS, arms))
    if workers == 1:
        rows = [_episode(job, frozen, penalties) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_initialize,
                                 initargs=(frozen, penalties)) as pool:
            rows = list(pool.map(_worker, jobs))
    return dict(trials=rows, summary=_summary(rows, arms), wall_s=perf_counter() - started)
