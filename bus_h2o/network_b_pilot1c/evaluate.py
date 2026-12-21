"""Frozen fast panels, causal interventions, native transfer and CPU batch-one timing."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import ServiceTracker
from bus_h2o.route_a_control_screen.network_b_live import _premature, _visits
from . import diagnostics, native, opponents, protocol
from .accounting import AccountingSimulator
from .features import Encoder, K_OWN
from .model import Actor

DAYS = protocol.FRESH_PANEL_A + protocol.FRESH_PANEL_B
PLACEBO = ("RL1_hybrid", "BC_MPC_student", "ArchB_L1", "L_MPC_matched")
TIMED = ("L_MPC_matched", "one_move_MPC", "BC_MPC_student_L0", "BC_MPC_student",
         "RL1_hybrid", "ArchB_L1")
TWINS = (("RL0_hybrid", "RL1_hybrid"), ("BC_MPC_student_L0", "BC_MPC_student"),
         ("ArchB_L0", "ArchB_L1"), ("RL_drop_L0", "RL_drop_L1"),
         ("ArchB_drop_L0", "ArchB_drop_L1"))
METRICS = ("Y_core", "W_core", "V_core", "Y_background", "W_background", "V_background",
           "R_core", "R_background", "denials_core", "denials_background", "bus_hours",
           "peak_active_vehicles", "berth_wait_seconds", "missed_alightings", "teleports")


def bind(tracker, arm, policies, penalties, donor=None):
    if arm in policies:
        return Actor(tracker, *policies[arm], donor=donor)
    return opponents.make_policy(arm, tracker, penalties, donor=donor)


def _init(policies, penalties):
    global _models, _prices
    torch.set_num_threads(1)
    _models, _prices = policies, penalties


class _CheckedDonor:
    """Check all three views at each learned placebo decision without touching actor history."""

    def __init__(self, tracker, donor):
        self.encode = Encoder(tracker)
        self.donor = donor
        self.decisions = 0

    def __call__(self, obs, tracker):
        def own(row):
            local, vehicles, valid = row[:3]
            if vehicles[:K_OWN, 2].any() or not np.array_equal(vehicles[K_OWN:, 2], valid[K_OWN:]):
                raise AssertionError("Vehicle token in the wrong half of the observation")
            return local.tobytes(), vehicles[:K_OWN].tobytes(), valid[:K_OWN].tobytes()

        live = own(self.encode(obs, True))
        restricted = own(self.encode(obs, False))
        altered, view = self.donor(obs, tracker)
        placebo = own(self.encode(altered, True, tracker=view))
        if not live == restricted == placebo:
            raise AssertionError(f"Own observation changed at {obs['bus_id']} stop {obs['stop_index']}")
        self.decisions += 1
        return altered, view


def _trial(job):
    day, cell, condition, fixed = job
    mode = "launch" if condition == "launch" else "link_one"
    layout = condition if condition in ("fixed", "split") else "coupled"
    tape = protocol.make_tape(day, cell, layout=layout, signals=condition == "signals")
    if layout != "coupled":
        cfg = tape.config
        if (cfg.flexible_share != 0 or cfg.berth_capacity != 4
                or cfg.independent_lanes != (layout == "split")):
            raise ValueError("Incorrect uncoupled layout")
    arms = (*opponents.ARMS, *_models)
    donor = donor_day = None
    if condition == "shuffle":
        donor_day = protocol.PLACEBO_DONOR_SEEDS[DAYS.index(day)]
        donor = opponents.record_donor(donor_day, cell)
        arms = PLACEBO
    results, own_token_checks = {}, {}
    if fixed is not None:
        if (fixed["manifest_sha256"], fixed["forecast"], fixed["layout"], fixed["donor"]) != (
                tape.sha256, mode, layout, donor_day):
            raise ValueError("Fixed comparator inputs changed across training seeds")
        results.update({a: fixed["arms"][a] for a in arms if a in opponents.ARMS})
        arms = [a for a in arms if a in _models]
    for arm in arms:
        # An individually tuned arm with the shared price has exactly the
        # matched policy. Only reuse the same mask on this same trial.
        if arm.endswith("_MPC_tuned") and _prices[arm.split("_")[0]] == _prices["matched"]:
            results[arm] = results[arm.replace("_tuned", "_matched")].copy()
            continue
        sim = AccountingSimulator(tape)
        if mode != "link_one":
            sim.tracker = ServiceTracker(tape, forecast_mode=mode)
        if not sim.tracker.cross:
            raise ValueError("Live observations must remain available on all layouts")
        checked = _CheckedDonor(sim.tracker, donor) if donor is not None and arm in _models else None
        policy = bind(sim.tracker, arm, _models, _prices, checked or donor)
        result = sim.run(policy)
        labels = sim.intervals()
        if checked is not None:
            if checked.decisions != sum(len(t.increments) - 1 for t in labels.values()):
                raise AssertionError("Incomplete placebo observation audit")
            own_token_checks[arm] = checked.decisions
        for head, key, denominator in ((0, "Y_core", "n_core"), (1, "Y_background", "n_bg")):
            count = sum(getattr(t, denominator) for t in labels.values())
            cost = sum(t.total[head] * getattr(t, denominator) for t in labels.values()) / count
            if abs(cost - result[key]) >= 1e-9:
                raise AssertionError("Directional telescope differs from full passenger ledger")
        scores = {k: result[k] for k in METRICS}
        scores.update(equal_weight=result["W_core"] + result["V_core"],
                      premature=_premature(_visits(result)))
        results[arm] = scores
    trial = dict(day=day, cell=cell, condition=condition, forecast=mode, layout=layout,
                 donor=donor_day, manifest_sha256=tape.sha256, arms=results)
    if own_token_checks:
        trial["own_token_checks"] = own_token_checks
    return trial


def latency(policies, prices, requests=1000):
    """Use identical open-door states. Time physical reads through scalar selection."""
    torch.set_num_threads(1)
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 before starting the benchmark")
    samples = {arm: [] for arm in TIMED}
    for day, cell in product(protocol.FRESH_PANEL_A, protocol.HIGHLIGHTS):
        sim = FastSimulator(protocol.make_tape(day, cell), forecast_mode="link_one")
        controllers = {a: bind(sim.tracker, a, policies, prices) for a in TIMED}
        while len(samples[TIMED[0]]) <= requests:
            obs = sim.next_decision()
            if obs is None:
                break
            if obs["stop_index"] in protocol.CONTROL_STOPS:
                for arm, controller in controllers.items():
                    start = perf_counter_ns()
                    bus = sim.pending[0]
                    live = sim.tracker.observe(sim.trips[bus], sim.position[bus], sim.now,
                                               len(sim.riders[bus]), sum(1 for _ in sim._eligible(bus)))
                    hold = controller(live)
                    elapsed_ms = (perf_counter_ns()-start) / 1e6
                    if hold not in protocol.menu(obs):
                        raise AssertionError("infeasible timed action")
                    samples[arm].append(elapsed_ms)
            sim.apply_hold(protocol.own_skip6(obs))
        if len(samples[TIMED[0]]) > requests:
            break
    measured = {}
    for arm, times in samples.items():
        if len(times) != requests+1:
            raise ValueError("Insufficient decisions for benchmark")
        warm = times[1:]
        measured[arm] = dict(n=len(warm), cold=times[0], max=max(warm),
                             missed_one_second=sum(t > 1000 for t in warm),
                             **{f"p{p}": float(np.percentile(warm, p)) for p in (50, 95, 99)})
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(cpu=cpu, threads=torch.get_num_threads(), unit="ms", arms=measured)


def evaluate(policies, prices, training, workers, *, fixed_trials=()):
    start = perf_counter()
    for restricted, live in TWINS:
        if policies[restricted][1] or not policies[live][1]:
            raise ValueError(f"Expected restricted {restricted} and live {live} observation masks")
        if "_drop_" in restricted and policies[restricted][0] is not policies[live][0]:
            raise ValueError("Dropout twins must share the same frozen weights")
    norm_b, = [r["normalization"] for r in training["arch_b"] if r["arm"] == "ArchB_L1"]
    check = native.verify(policies, prices, workers=workers)
    print("Native ledger", check["summary"], flush=True)
    jobs = list(product(DAYS, protocol.CELLS, ["primary"]))
    jobs.extend(product(DAYS, protocol.HIGHLIGHTS, ["signals", "launch", "fixed", "split", "shuffle"]))
    # The prespecified baselines have no training-seed dependence. Share their
    # paired observations within this invocation after all policies are frozen.
    fixed = {(r["day"], tuple(r["cell"]), r["condition"]): r for r in fixed_trials}
    jobs = [(*job, fixed.get(job)) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(policies, prices)) as pool:
        trials = []
        for trial in pool.map(_trial, jobs):
            trials.append(trial)
            if len(trials) % 32 == 0:
                print(f"Completed {len(trials)} of {len(jobs)} paired cells", flush=True)
    primary = {(t["day"], t["cell"]): t for t in trials if t["condition"] == "primary"}
    for r in check["trials"]:
        fast = primary[r["day"], r["cell"]]
        if (r["manifest_sha256"] != fast["manifest_sha256"]
                or r["forecast"] != fast["forecast"]
                or any(fast["arms"][r["arm"]][k] != v for k, v in r["fast"].items())):
            raise AssertionError("Transfer fast run does not match frozen panel")
    print("Paired panels and controls complete", len(trials), flush=True)
    audit = diagnostics.audit(policies["RL1_hybrid"][0], training["normalization"], workers)
    audit_b = diagnostics.audit(policies["ArchB_L1"][0], norm_b, workers)
    timing = latency(policies, prices)
    return dict(seed=training["seed"], fast=trials, native=check,
                audit=audit, audit_b=audit_b, latency=timing, shared_comparators=bool(fixed),
                wall_s=perf_counter()-start)
