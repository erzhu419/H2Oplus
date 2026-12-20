"""Run the Network B development screen with python -m bus_h2o.route_a_control_screen.run_network_b_screen."""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np

if not __package__:  # Support direct execution from the pinned repository.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bus_h2o.network_b.baselines import POLICIES, own_line_h_H
from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBConfig, NetworkBManifest, build_manifest


TRAIN = (9801, 9802)
DAYS = tuple(range(9941, 9947))
REGIMES = {"single_-90": (-90, 0), "single_+90": (90, 0), "single_+150": (150, 0),
           "sigma_45": (0, 45), "sigma_75": (0, 75)}
PRICES = (0.0, 3.0, 8.0)
SENSORS = ("L0_MPC", "L_MPC")
ARMS = (*POLICIES, *SENSORS)
OUTPUT = Path(__file__).with_name("diagnostics") / "network_b_control_screen_report"
# Orthogonal two-level quadrature for rate, link time and next-service ETA.
RATE, SPEED, ERROR = np.asarray(list(product((-1.0, 1.0), repeat=3))).T
RATE = 1.0 + 0.15 * RATE
SPEED = 0.045 * SPEED
ERROR = 12.0 * ERROR
GRID = (0, 15, 30, 45, 60)


def stochastic_manifest(config: NetworkBConfig, sigma: float) -> NetworkBManifest:
    """Replace just the core launches using paired Gaussian draws across noise scales."""
    if sigma not in (45, 75) or config.branch_delay_shock:
        raise ValueError("Choose a recurring scale of 45 or 75 without a single shock")
    tape = build_manifest(config)
    rng = random.Random(f"branch-v1-{config.seed}")
    start = config.warmup_seconds
    end = start + config.core_window_seconds
    trips = tuple(
        replace(t, delay_s=max(-90.0, min(150.0, sigma * rng.gauss(0, 1))))
        if start <= t.depart_time < end else t for t in tape.trips
    )
    return replace(tape, trips=trips)


@dataclass(frozen=True)
class Stop:
    """Nominal service gaps in seconds relative to the focal zero-command ETA."""

    own_front: float
    own_back: float
    merged_front: float
    merged_back: float
    captive: float
    flexible: float
    travel: float
    dwell: float
    queue: int


def _gaps(tracker, line, bus, index, now, reference, h):
    # ServiceTracker updates this map only at actual launch, arrival and departure.
    # Unlaunched trips have strictly nominal ETAs, including on disturbed days.
    times = [max(now, tracker.eta[b][index]) - reference for b in tracker.by_line[line]
             if b != bus and index in tracker.eta[b]]
    if (line, index) in tracker.last:
        times.append(tracker.last[line, index] - reference)
    return (min((-v for v in times if v < 0), default=h),
            min((v for v in times if v >= 0), default=h))


def corridor(obs, tracker, published):
    """Project both lines at downstream stops. L0 imputes the half-period stagger."""
    start, now, h = obs["stop_index"], obs["time"], obs["headway_s"]
    line, bus = obs["line"], obs["bus_id"]
    other = ("B" if line[0] == "A" else "A") + line[1:]
    total = obs["arrival_rate"] + 2 * obs["captive_rate"]
    flexible = obs["arrival_rate"] / total if total else 0
    stages = []
    # Indices 2 through 5 are the pre-merge point and three boarding platforms.
    # Everyone boarding on the trunk alights at index 6.
    for i in range(start, 6):
        reference = now + published[i] - published[start]
        front, back = _gaps(tracker, line, bus, i, now, reference, h)
        if obs["can_use_cross_line"] and i > 2:
            left, right = _gaps(tracker, other, bus, i, now, reference, h)
        else:
            right = (published[i] + h / 2 - reference) % h
            left = h - right
        rate = tracker.local_rates[i - 3] if i > 2 else 0.0
        travel = published[i] - published[i-1] - tracker.dwell[i] if i > start else 0.0
        stages.append(Stop(front, back, min(left, front), min(right, back),
                           rate * (1 - flexible) / 2, rate * flexible, travel,
                           tracker.dwell[i], obs["eligible_queue"] if i == start else 0))
    return stages


def sequence_costs(stages, sequences, load, capacity, single_berth, price):
    """Fluid 2W + V through queue clearance by the next service in each stream.

    The first two commands are common across all eight scenarios. Downstream
    demand, exchange durations, free seats and bunching depend on both commands.
    A constant through-ride time cancels between sequences. The terminal value
    charges displaced boardings through the following service and the extra
    service time to discharge additional local riders.
    """
    actions = np.asarray(sequences, dtype=float).T[:, :, None]
    cost = shift = 0.0
    initial = load
    for step, stop in enumerate(stages):
        hold = actions[step] if step < len(actions) else 0.0
        shift = shift + stop.travel * SPEED
        own_rate, shared_rate = stop.captive * RATE, stop.flexible * RATE
        # At the first decision every mandatory exchange has already completed.
        own_gap = np.maximum(0, stop.own_front + shift) if step else 0.0
        shared_gap = np.maximum(0, stop.merged_front + shift) if step else 0.0
        due = own_rate * own_gap + shared_rate * shared_gap + stop.queue
        served = np.minimum(capacity - load, due)
        if step:
            extra = np.maximum(4, 2.5 * (served - 1)) - stop.dwell
            shift = shift + extra
            cost = cost + (load + price) * extra
        load = load + served
        shift = shift + hold
        # Late arrivals board through open doors and ride during the residual hold.
        late = (own_rate + shared_rate) * hold
        captured = np.minimum(capacity - load, late)
        cost = cost + (load + price + captured / 2) * hold
        load = load + captured
        own_next = np.maximum(0, stop.own_back + ERROR - shift)
        shared_next = np.maximum(0, stop.merged_back + ERROR - shift)
        # Integral of 2q for fluid queues cleared at successive service epochs.
        cost = (cost + own_rate * (own_gap**2 + own_next**2)
                + shared_rate * (shared_gap**2 + shared_next**2))
        wait = (own_rate * own_next + shared_rate * shared_next) / np.maximum(
            1e-9, own_rate + shared_rate)
        cost = cost + 2 * ((due - served) * (wait + hold) + (late - captured) * (wait + hold/2))
        if single_berth and (stop.captive or stop.flexible):
            blocked = np.maximum(0, shift + 4 - stop.merged_back - ERROR)
            cost = cost + blocked * (initial + price)
    cost = cost + 2.5 * (load - initial) * (initial + price)
    return cost


def best_sequence(stages, obs, single_berth, price):
    """Beam width eight keeps all first actions. Exhaust the two-step tree."""
    grid = sorted({*GRID, math.ceil(own_line_h_H(obs))})
    sequences = []
    for first in grid:
        if len(stages) == 1:
            sequences.append((first,))
            continue
        gap = stages[1]
        b = math.ceil(max(0, min(60, (gap.own_back - gap.own_front) / 2 - first)))
        sequences.extend((first, a) for a in sorted({*GRID, b}))
    costs = sequence_costs(stages, sequences, obs["onboard"], obs["capacity"], single_berth, price)
    return sequences[int(np.argmin(costs.mean(axis=1)))]


def run_arm(tape, arm, price=0.0):
    """Only the neutral timetable and causal ServiceTracker events reach MPC."""
    cross = arm not in ("L0_MPC", "own_line_h_H", "zero")
    sim = FastSimulator(tape, can_use_cross_line=cross)
    tracker = sim.tracker
    published = {bus: dict(times) for bus, times in tracker.eta.items()}
    single = tape.config.berth_capacity == 1
    latency = []
    two_stage = 0

    def choose(obs):
        nonlocal two_stage
        if not obs["control"]:
            return 0
        start = perf_counter_ns()
        if arm in POLICIES:
            command = POLICIES[arm](obs)
        else:
            stages = corridor(obs, tracker, published[obs["bus_id"]])
            if not stages:
                return 0  # Discharge only. No later shared boarding is possible.
            command = best_sequence(stages, obs, single, price)[0]
            two_stage += int(len(stages) >= 2)
        latency.append(perf_counter_ns() - start)
        return command

    outcome = sim.run(choose)
    if outcome["missed_alightings"] or outcome["teleports"] or sim.launched:
        raise RuntimeError("Unresolved service or an undrained vehicle")
    result = {key: outcome[key] for key in (
        "Y_core", "W_core", "V_core", "R_core", "Y_background", "bus_hours",
        "denials_core", "berth_wait_seconds", "manifest_sha256")}
    result["two_stage"] = two_stage
    result["hold_s"] = sum(math.ceil(d["hold"]) for d in outcome["log"])
    return result, latency


def _cell(job):
    seed, rho, pressure, regime, coupled, candidates = job
    delay, sigma = REGIMES[regime]
    cfg = NetworkBConfig(seed=seed, rho=rho, pressure_multiplier=pressure,
                         flexible_share=0.7 if coupled else 0.0, generous_berth=not coupled,
                         branch_delay_shock=delay)
    tape = stochastic_manifest(cfg, sigma) if sigma else build_manifest(cfg)
    digest = tape.sha256
    results, latencies = {}, {}
    for name, arm, price in candidates:
        row, times = run_arm(tape, arm, price)
        if row.pop("manifest_sha256") != digest:
            raise RuntimeError("Arm evaluated on a different tape")
        results[name] = row
        latencies[name] = times
    topology = "coupled" if coupled else "uncoupled"
    return dict(seed=seed, rho=rho, pressure=pressure, regime=regime, topology=topology,
                manifest_sha256=digest, arms=results), latencies


def _cases(days):
    return product(days, (0.5, 2.0), (0.6, 1.0), REGIMES, (True, False))


def _fit(pool):
    candidates = [(f"{arm}_{p}", arm, p) for arm in SENSORS for p in PRICES]
    jobs = ((*case, candidates) for case in _cases(TRAIN))
    training = [r for r, _ in pool.map(_cell, jobs)]
    fits = {}
    for topology, arm in product(("uncoupled", "coupled"), SENSORS):
        values = {p: mean(r["arms"][f"{arm}_{p}"]["Y_core"] for r in training
                          if r["topology"] == topology) for p in PRICES}
        fits[topology, arm] = dict(price=min(values, key=values.get), train_Y=values)
    return fits


def _latency(ns):
    percentiles = np.percentile(ns, [50, 95, 99]) / 1e6
    return dict(n=len(ns), p50_ms=float(percentiles[0]), p95_ms=float(percentiles[1]),
                p99_ms=float(percentiles[2]))


def _comparison(rows):
    gains = {}
    for topology in ("coupled", "uncoupled"):
        cells = [r["arms"] for r in rows if r["topology"] == topology]
        scores = {a: mean(c[a]["Y_core"] for c in cells) for a in ARMS}
        gains[topology] = dict(Y=scores, G_live=mean(
            c["L0_MPC"]["Y_core"] - c["L_MPC"]["Y_core"] for c in cells),
            zero_minus_live=scores["zero"] - scores["L_MPC"])
    gains["double_difference"] = gains["coupled"]["G_live"] - gains["uncoupled"]["G_live"]
    return gains


def screen(workers=4):
    if set(TRAIN).intersection(DAYS):
        raise ValueError("Training and evaluation overlap")
    rows = []
    latencies = {a: [] for a in ARMS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fits = _fit(pool)
        print("Training price fits", fits, flush=True)
        jobs = []
        for case in _cases(DAYS):
            topology = "coupled" if case[-1] else "uncoupled"
            arms = [(a, a, fits[topology, a]["price"] if a in SENSORS else 0.0) for a in ARMS]
            jobs.append((*case, arms))
        for row, times in pool.map(_cell, jobs):
            rows.append(row)
            for arm in ARMS:
                latencies[arm].extend(times[arm])
            if len(rows) % 40 == 0:
                print(f"Evaluated {len(rows)}/{len(jobs)} paired manifests", flush=True)
    details = []
    for regime, rho, pressure in product(REGIMES, (0.5, 2.0), (0.6, 1.0)):
        sample = [r for r in rows if (r["regime"], r["rho"], r["pressure"]) == (regime, rho, pressure)]
        details.append(dict(regime=regime, rho=rho, pressure=pressure, **_comparison(sample)))
    summary = {}
    for family in ("single", "sigma_45", "sigma_75", "recurring"):
        sample = [r for r in rows if r["regime"].startswith("sigma" if family == "recurring" else family)]
        summary[family] = _comparison(sample)
        summary[family]["by_day"] = {
            seed: _comparison([r for r in sample if r["seed"] == seed])["double_difference"]
            for seed in DAYS}
    latency = {a: _latency(values) for a, values in latencies.items()}
    for a in SENSORS:
        latency[a]["two_stage_fraction"] = sum(r["arms"][a]["two_stage"] for r in rows) / latency[a]["n"]
    return dict(training_days=TRAIN, development_days=DAYS,
                price_fits={f"{t}_{a}": fit for (t, a), fit in fits.items()},
                summary=summary, latency=latency, details=details, trials=rows)


def markdown(report):
    rows = report["trials"]
    text = [
        "# Network B fast coordination screen", "",
        f"Each of {len(rows)} immutable manifests was run through all six arms. "
        f"The {len(DAYS)} held-out days {DAYS[0]}–{DAYS[-1]} are paired across regimes, "
        "demand cells, arms and topology. Each day has 20 core dispatch cycles on each "
        "of four line directions. The headway is 360 s with a 180 s stagger and a random "
        "origin. Capacity is 50, transfer share is 10% and signals are off.", "",
        "Core entries span [1800, 9000) s. Service continues to 12600 s, then drains to "
        "14400 s. Y is twice waiting plus riding in seconds per core passenger including "
        "unfinished journeys. All fast runs reconciled IDs, drained vehicles and passed "
        "mandatory service checks. Trial metrics and the common tape hashes are in JSON.", "",
        "Single shocks move one B eastbound approach by −90, +90 or +150 s. Recurring "
        "delays apply to all 80 core launches. The same independent standard Gaussian "
        "draws per day and trip are scaled by σ then clipped to [−90, 150] s. The "
        "underlying normal has mean zero. Asymmetric clipping introduces a small positive "
        "mean. Continuous branch seconds are retained. Speed becomes observable at launch. "
        "No controller receives the noise scale or a future delay.", "",
        "Coupled service offers 70% flexible local demand with one berth. Uncoupled "
        "service has only captive demand and four berths. Both share the same passenger "
        "entry times and physical ODs. Removing flexibility changes eligibility only. "
        "In the uncoupled surrogate the rival ETA loses its queue and berth cost terms. "
        "Agreement after separate calibration is a check on implementation and residual "
        "coupling.", "",
        "## Incremental information value", "",
        "Gain is the paired mean Y of L0_MPC minus L_MPC. The double difference subtracts "
        "the uncoupled gain from the coupled gain. Positive values favor cross-line "
        "information. Cells have equal weight within each row. Single and recurring rows "
        "average their three shock sizes and two noise scales respectively. Zero minus "
        "live compares the coupled arm with zero holding. It includes changes in control "
        "as well as information.", "",
        "| Regime | Coupled gain | Uncoupled gain | Double difference | Zero minus live |",
        "|---|---:|---:|---:|---:|",
    ]
    for regime, s in report["summary"].items():
        text.append(f"| {regime} | {s['coupled']['G_live']:+.6f} | "
                    f"{s['uncoupled']['G_live']:+.6f} | {s['double_difference']:+.6f} | "
                    f"{s['coupled']['zero_minus_live']:+.6f} |")
    daily = report["summary"]["recurring"]["by_day"].values()
    best = max(report["details"], key=lambda r: r["double_difference"])
    text += ["", f"The recurring double difference was positive on {sum(v > 0 for v in daily)} "
             f"of {len(daily)} days. The largest cell estimate was "
             f"{best['double_difference']:.6f} s/pax at {best['regime']}, ρ = {best['rho']} "
             f"and pressure = {best['pressure']}. The zero-hold comparison cannot establish "
             "a 10 s/pax advantage from live cross-line information.", "",
             "## Coupled trade-offs", "",
             "Changes below are live minus restricted, so positive cost changes indicate harm. "
             "Waiting and riding are in unweighted seconds per core passenger. Background Y "
             "covers warm-up and tail riders. Bus hours cover the entire simulated day.", "",
             "| Regime | Δ waiting | Δ riding | Δ core completion (pp) | Δ background Y | Δ bus hours |",
             "|---|---:|---:|---:|---:|---:|"]
    for family in report["summary"]:
        prefix = "sigma" if family == "recurring" else family
        sample = [r["arms"] for r in rows if r["topology"] == "coupled"
                  and r["regime"].startswith(prefix)]
        deltas = [mean(c["L_MPC"][key] - c["L0_MPC"][key] for c in sample)
                  for key in ("W_core", "V_core", "R_core", "Y_background", "bus_hours")]
        deltas[2] *= 100
        text.append(f"| {family} | " + " | ".join(f"{x:+.6f}" for x in deltas) + " |")
    text += ["", "## Cell estimates in seconds per passenger", "",
             "| Regime | ρ | Pressure | Coupled | Uncoupled | Double difference |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in report["details"]:
        text.append(f"| {r['regime']} | {r['rho']} | {r['pressure']} | "
                    f"{r['coupled']['G_live']:+.6f} | {r['uncoupled']['G_live']:+.6f} | "
                    f"{r['double_difference']:+.6f} |")
    text += ["", "## Core Y by arm", "",
             "| Regime | ρ | Pressure | Topology | " + " | ".join(ARMS) + " |",
             "|---|---:|---:|---|" + "---:|" * len(ARMS)]
    for r in report["details"]:
        for topology in ("coupled", "uncoupled"):
            values = " | ".join(f"{r[topology]['Y'][a]:.6f}" for a in ARMS)
            text.append(f"| {r['regime']} | {r['rho']} | {r['pressure']} | {topology} | {values} |")
    text += ["", "## Solver and calibration", "",
             "The twins use the same causal own-line gaps, focal load, local queue, "
             "published rates and capacity. L0 imputes the other line from its scheduled "
             "half-period stagger. L adds observed cross-line departures and the "
             "event-updated Track 2 ETAs. No future passenger events enter forecasts. "
             "Both optimize a common pair of commands over eight equiprobable scenarios "
             "with rate ±15%, travel duration ±4.5% and follower ETA ±12 s. "
             "Width eight retains all up to six first actions, so two-stage search is "
             "exhaustive. Each bus executes only the first command and replans.", "",
             "The surrogate propagates the bus to each remaining boarding platform, "
             "integrates fluid queues through following service and prices onboard "
             "delay, occupied berths and capacity displacement. It approximates transfer "
             "batches by rates and uses local service order. The final platform only "
             "discharges passengers. Its incremental service time enters the terminal value. "
             "The fast simulator scores the resulting policies using the full event tape.", "",
             f"Training days {TRAIN[0]}–{TRAIN[-1]} select a common bus-time price per twin "
             "and topology by minimum mean training Y over all 20 demand and shock cells. "
             "Each candidate prices an extra bus-second in passenger-seconds. The JSON "
             "retains every training score. Deployment uses the frozen prices below.", "",
             "| Twin | Price |", "|---|---:|"]
    for name, fit in report["price_fits"].items():
        text.append(f"| {name} | {fit['price']} |")
    text += ["", "Time covers policy evaluation at control points, including extraction "
             "of MPC forecasts. Baselines run at pre-merge and all trunk stops. MPC "
             "solves at pre-merge and each boarding stop. The final boarding stop has "
             "one useful command. There is no timeout cutoff or fallback. "
             "Times are host dependent.", "",
             "| Arm | Decisions | p50 ms | p95 ms | p99 ms | Two stages |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, timing in report["latency"].items():
        fraction = f"{timing['two_stage_fraction']:.1%}" if name in SENSORS else "—"
        text.append(f"| {name} | {timing['n']} | {timing['p50_ms']:.6f} | "
                    f"{timing['p95_ms']:.6f} | {timing['p99_ms']:.6f} | {fraction} |")
    text += ["", "These are synthetic fast-model development estimates. Independent "
             "day contrasts appear in JSON. They do not establish real-network transfer "
             "or qualify a learned policy.", ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = screen(args.workers)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))
                                           + "\n", encoding="utf-8")
    OUTPUT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
