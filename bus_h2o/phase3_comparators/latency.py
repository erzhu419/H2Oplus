"""Pin one logical CPU and interleave policies at identical open-door states."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns, process_time_ns, sleep

import numpy as np

from .protocol_p3 import ARTIFACTS, CELLS, FRESH_DEV_P3, make_tape_p3

BASE = "L_MPC_p4"
METHODS = (BASE, "L_MPC_s5fix", "one_move_MPC_p8", "BC_MPC_student_L1",
           "GBDT_MPC_student_L1", "Laskaris_2018_merge")
STARTS, WARM = 30, 3000
IDLE_LIMITS = dict(other=.015, sibling=.01, target=.01)


def stats(values):
    return dict(n=len(values), max=float(np.max(values)), missed=int(np.sum(values > 1000)),
                **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)})


def _activity(core):
    """Count Linux activity off the pinned CPU, including a subtotal for its SMT siblings."""
    topology = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings")
    siblings = int(topology.read_text().replace(",", ""), 16)
    usage = dict(other_busy_ticks=0, other_total_ticks=0, sibling_busy_ticks=0, sibling_total_ticks=0,
                 target_busy_ticks=0, target_total_ticks=0)
    for line in Path("/proc/stat").read_text().splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            ticks = list(map(int, fields[:8]))  # Guest time is already included in user time.
            busy = sum(ticks) - ticks[3] - ticks[4]  # Exclude idle and iowait.
            if name == f"cpu{core}":
                usage["target_total_ticks"] = sum(ticks)
                usage["target_busy_ticks"] = busy
                continue
            usage["other_total_ticks"] += sum(ticks)
            usage["other_busy_ticks"] += busy
            if siblings & (1 << int(name[3:])):
                usage["sibling_total_ticks"] += sum(ticks)
                usage["sibling_busy_ticks"] += busy
    return usage


def quiet(ticks, *, before_start):
    """Gate on Linux activity only. The running benchmark owns the target CPU."""
    for group, limit in IDLE_LIMITS.items():
        if group == "target" and not before_start:
            continue
        if ticks[group + "_busy_ticks"] > limit * ticks[group + "_total_ticks"]:
            return False
    return True


def wait_until_quiet(core):
    while True:
        before = _activity(core)
        sleep(2)
        delta = {k: v - before[k] for k, v in _activity(core).items()}
        if quiet(delta, before_start=True):
            return delta


def child(index):
    allowed = os.sched_getaffinity(0)
    core = 0 if 0 in allowed else min(allowed)
    os.sched_setaffinity(0, {core})
    import torch
    from bus_h2o.network_b.fast_sim import FastSimulator
    from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, menu, own_skip6
    from .d5_diagnostics import Portfolio

    torch.set_num_threads(1)
    portfolio = Portfolio(("d1", "d2", "trees", "frozen"))
    rng = random.Random(42000 + index)
    cells = list(CELLS)
    rng.shuffle(cells)
    methods = list(METHODS)
    samples = {name: [] for name in METHODS}
    counts = {}
    day = FRESH_DEV_P3[index % len(FRESH_DEV_P3)]
    before = _activity(core)
    wall_start, cpu_start = perf_counter_ns(), process_time_ns()
    with torch.inference_mode():
        for i, cell in enumerate(cells):
            sim = FastSimulator(make_tape_p3(day, cell), forecast_mode="link_one")
            policies = {name: portfolio.bind(name, sim.tracker, 42) for name in METHODS}
            target = WARM // len(cells) + int(i < WARM % len(cells))
            counts[str(cell)] = target
            left = target + int(i == 0)
            while left:
                obs = sim.next_decision()
                if obs is None:
                    raise ValueError("incomplete cell quota")
                if obs["stop_index"] in CONTROL_STOPS:
                    rng.shuffle(methods)
                    for name in methods:
                        start = perf_counter_ns()
                        bus = sim.pending[0]
                        live = sim.tracker.observe(sim.trips[bus], sim.position[bus], sim.now,
                                                   len(sim.riders[bus]), sum(1 for _ in sim._eligible(bus)))
                        hold = policies[name](live)
                        elapsed = (perf_counter_ns() - start) / 1e6
                        if hold not in menu(obs):
                            raise ValueError("infeasible benchmark command")
                        samples[name].append(elapsed)
                    left -= 1
                sim.apply_hold(own_skip6(obs))
    cpu_ns = process_time_ns() - cpu_start
    wall_ns = perf_counter_ns() - wall_start
    ticks = {k: v - before[k] for k, v in _activity(core).items()}
    if os.sched_getaffinity(0) != {core} or torch.get_num_threads() != 1:
        raise RuntimeError("affinity or thread count changed")
    np.savez(ARTIFACTS / f"latency_{index}.npz", **samples)
    row = dict(start=index, day=day, cells=counts, cpu=core, threads=1,
               sampling=dict(cpu_ns=cpu_ns, wall_ns=wall_ns, **ticks),
               contract_sha256=portfolio.contract,
               methods={k: dict(stats(np.array(v[1:])), cold=v[0]) for k, v in samples.items()})
    (ARTIFACTS / f"latency_{index}.json").write_text(json.dumps(row) + "\n")


def summary(rows, warm):
    from scipy.stats import t
    if [r["start"] for r in rows] != list(range(STARTS)):
        raise ValueError("incomplete process panel")
    if len({r["cpu"] for r in rows}) != 1 or len({r["contract_sha256"] for r in rows}) != 1:
        raise ValueError("incompatible process starts")
    for r in rows:
        if (set(r["cells"]) != set(map(str, CELLS)) or sum(r["cells"].values()) != WARM or
                any(r["methods"][m]["n"] != WARM for m in METHODS) or r["threads"] != 1):
            raise ValueError("invalid process sample")
    aggregate = {}
    for m in METHODS:
        ratio = [r["methods"][m]["p99"] / r["methods"][BASE]["p99"] for r in rows]
        half = float(t.ppf(.975, STARTS - 1) * np.std(ratio, ddof=1) / np.sqrt(STARTS))
        point = float(np.mean(ratio))
        cold = [r["methods"][m]["cold"] for r in rows]
        if len(warm[m]) != WARM * STARTS:
            raise ValueError("missing requests")
        aggregate[m] = dict(stats(warm[m]), cold=float(np.median(cold)), cold_max=max(cold),
                            ratio=point, ci95=[point-half, point+half], faster=point+half < 1)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(unit="ms", starts=STARTS, warm_per_start=WARM, cpu=cpu,
                methods=aggregate, processes=rows)


def read_samples():
    """Reconcile every process percentile with the raw cold and warm observations."""
    rows, warm = [], {m: [] for m in METHODS}
    for i in range(STARTS):
        rows.append(json.loads((ARTIFACTS / f"latency_{i}.json").read_text()))
        with np.load(ARTIFACTS / f"latency_{i}.npz") as samples:
            if set(samples.files) != set(METHODS):
                raise ValueError(f"unexpected methods at start {i}")
            for m in METHODS:
                values = samples[m]
                if (values.shape != (WARM + 1,) or not np.isfinite(values).all()
                        or np.any(values <= 0)
                        or rows[-1]["methods"][m] != dict(stats(values[1:]), cold=values[0])):
                    raise ValueError(f"invalid latency samples at start {i} for {m}")
                warm[m].append(values[1:])
    return summary(rows, {k: np.concatenate(v) for k, v in warm.items()})


def benchmark(idle=False):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if idle and len(os.sched_getaffinity(0)) != 1:
        raise ValueError("use taskset to select a single CPU for --idle")
    core = min(os.sched_getaffinity(0))
    rejected, preflight = [], []
    for i in range(STARTS):
        while True:
            if idle:
                initial = wait_until_quiet(core)
            subprocess.run([sys.executable, "-m", __spec__.name, "--child", str(i)], check=True, env=env)
            usage = json.loads((ARTIFACTS / f"latency_{i}.json").read_text())["sampling"]
            if not idle:
                break
            if quiet(usage, before_start=False):
                preflight.append(initial)
                break
            rejected.append(dict(start=i, sampling=usage))
            print(f"External activity during start {i+1}, retrying the same allocation.", flush=True)
        share = usage["cpu_ns"] / usage["wall_ns"]
        busy = usage["other_busy_ticks"] / max(1, usage["other_total_ticks"])
        print(f"Completed pinned start {i+1}/{STARTS}, CPU/wall {share:.3%}, "
              f"other CPUs busy {busy:.3%}, sibling busy ticks {usage['sibling_busy_ticks']}", flush=True)
    report = read_samples()
    if idle:
        report["idle_check"] = dict(limits=IDLE_LIMITS, preflight=preflight, rejected=rejected)
        report["host_observation"] = (
            f"All 30 starts met the CPU activity limits. Each required two seconds with at most "
            f"{IDLE_LIMITS['target']:.0%} activity on the target CPU. Both before and during sampling, "
            f"its sibling had to stay at or below {IDLE_LIMITS['sibling']:.0%} and the other logical "
            f"CPUs at or below {IDLE_LIMITS['other']:.1%} on average. We repeated {len(rejected)} "
            "whole starts due to external activity, keeping the day and randomization fixed. "
            "No timing value entered that decision. No other Track 1 worker ran during this series.")
    (ARTIFACTS / "latency.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=int)
    parser.add_argument("--idle", action="store_true", help="Require quiet intervals on a CPU selected by taskset.")
    args = parser.parse_args()
    if args.child is None:
        benchmark(args.idle)
    else:
        child(args.child)
