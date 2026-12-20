"""Run the Network B development screen with python -m bus_h2o.route_a_control_screen.run_network_b_screen."""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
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
REGIMES = {360: {"single_-90": (-90, 0), "single_+90": (90, 0), "single_+150": (150, 0),
                 "sigma_45": (0, 45), "sigma_75": (0, 75)},
           600: {"sigma_75": (0, 75), "sigma_120": (0, 120)}}
PRICES = (0.25, 1.0, 4.0)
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
    """Use common Gaussian innovations and one-second steps on both approach links."""
    scales = REGIMES.get(config.headway_s, {}).values()
    if not sigma or (0, sigma) not in scales or config.branch_delay_shock:
        raise ValueError("Choose a recurring scale for this headway without a single shock")
    tape = build_manifest(config)
    rng = random.Random(f"branch-v1-{config.seed}")
    start = config.warmup_seconds
    end = start + config.core_window_seconds
    upper = 250 if config.headway_s == 600 else 150
    trips = tuple(
        replace(t, delay_s=float(max(-90, min(upper, 2 * round(sigma * rng.gauss(0, 1) / 2)))))
        if start <= t.depart_time < end else t for t in tape.trips
    )
    if min(config.travel_s(1, t.delay_s) for t in trips) <= 20:
        raise ValueError("Approach time must exceed 20 s after a shock")
    return replace(tape, trips=trips)


def make_tape(seed, rho, pressure, regime, coupled, headway_s):
    delay, sigma = REGIMES[headway_s][regime]
    cfg = NetworkBConfig(seed=seed, rho=rho, pressure_multiplier=pressure, headway_s=headway_s,
                         flexible_share=0.7 if coupled else 0.0, generous_berth=not coupled,
                         branch_delay_shock=delay)
    return stochastic_manifest(cfg, sigma) if sigma else build_manifest(cfg)


# A pooled nominal prior from the training interchange. The test checks the
# phase against historical transfer arrivals, without identifying future riders.
FEEDER_PHASE = 0.5


def training_feeder_phase():
    phases = set()
    for seed, h in product(TRAIN, REGIMES):
        tape = build_manifest(NetworkBConfig(seed=seed, headway_s=h))
        phases.update(p.depart_time % h / h for p in tape.passengers if p.kind == "transfer")
    phase, = phases
    return phase


@dataclass(frozen=True)
class Stop:
    """Service gaps and nominal boarding demand relative to a zero-command ETA."""

    own_front: float
    own_back: float
    merged_front: float
    merged_back: float
    captive: float
    flexible: float
    travel: float
    dwell: float
    queue: int
    batch: float
    phase: float
    headway: float


def _gaps(tracker, line, bus, index, now, reference, h):
    # The tracker changes only at an actual launch, arrival or departure.
    times = [max(now, tracker.eta[b][index]) - reference for b in tracker.by_line[line]
             if b != bus and index in tracker.eta[b]]
    if (line, index) in tracker.last:
        times.append(tracker.last[line, index] - reference)
    return (min((-v for v in times if v < 0), default=h),
            min((v for v in times if v >= 0), default=h))


def corridor(obs, tracker, published, scale=1.0):
    """Project both lines at downstream stops. L0 imputes the half-period stagger."""
    start, now, h = obs["stop_index"], obs["time"], obs["headway_s"]
    line, bus = obs["line"], obs["bus_id"]
    other = ("B" if line[0] == "A" else "A") + line[1:]
    total = obs["arrival_rate"] + 2 * obs["captive_rate"]
    flexible = obs["arrival_rate"] / total if total else 0
    stages = []
    # Through riders board before index 2. All local riders board at 3–5
    # and alight at 6. The excess nominal rate at 4 is a feeder batch.
    for i in range(start, 6):
        reference = now + published[i] - published[start]
        front, back = _gaps(tracker, line, bus, i, now, reference, h)
        if obs["can_use_cross_line"] and i > 2 and (flexible or tracker.config.berth_capacity == 1):
            left, right = _gaps(tracker, other, bus, i, now, reference, h)
        else:
            right = (published[i] + h / 2 - reference) % h
            left = h - right
        rate = tracker.local_rates[0] * scale if i > 2 else 0.0
        batch = (tracker.local_rates[1] - tracker.local_rates[0]) * scale * h if i == 4 else 0.0
        phase = (FEEDER_PHASE * h - now) % h + 1 - (reference - now)
        travel = published[i] - published[i-1] - tracker.dwell[i] if i > start else 0.0
        stages.append(Stop(front, back, min(left, front), min(right, back),
                           rate * (1 - flexible) / 2, rate * flexible, travel,
                           tracker.dwell[i], obs["eligible_queue"] if i == start else 0,
                           batch, phase, h))
    return stages


def sequence_costs(stages, sequences, load, capacity, single_berth, price):
    """Price a common command path in each of eight demand and travel scenarios.

    A longer focal service redistributes boardings from the following service.
    The follower's earlier clearance changes its next gap. A quadratic penalty
    values the resulting headway imbalance in each stream. Every local rider
    alights at 6, so transferring one discharge between buses with the same
    nominal through load has *zero* net marginal through-rider dwell cost.
    """
    actions = np.asarray(sequences, dtype=float).T[:, :, None]
    if len(actions) != len(stages):
        raise ValueError("Need one command per remaining stage")
    cost = shift = own_follow = merged_follow = 0.0
    initial = load
    for step, stop in enumerate(stages):
        hold = actions[step]
        shift = shift + stop.travel * SPEED
        if not (stop.captive or stop.flexible):
            shift = shift + hold
            cost = cost + load * hold
            continue
        own, shared = stop.captive * RATE, stop.flexible * RATE
        rate = own + shared
        front = np.maximum(0, stop.own_front + shift)
        merged = np.maximum(0, stop.merged_front + shift)
        # At the first decision every mandatory exchange has already completed.
        due = own * front + shared * merged if step else stop.queue
        served = np.minimum(capacity - load, due)
        if step:
            extra = np.maximum(4, 2.5 * served) - stop.dwell
            shift = shift + extra
            cost = cost + load * extra
        load = load + served
        shift = shift + hold
        late = rate * hold
        captured = np.minimum(capacity - load, late)
        cost = cost + (load + captured / 2) * hold
        load = load + captured
        if stop.batch:
            # Serial boarding starts one tick after the predicted feeder pulse.
            # Missing it leaves eligible riders until their next service.
            ready = shift >= stop.phase
            own_wait = np.maximum(0, stop.own_back + ERROR - stop.phase)
            shared_wait = np.maximum(0, stop.merged_back + ERROR - stop.phase)
            batch = stop.batch * RATE * rate / (2 * own + shared)
            take = np.minimum(capacity - load, batch) * ready
            wait = (own * own_wait + shared * shared_wait) / rate
            cost = cost + take * (np.abs(shift - stop.phase) - 2 * wait)
            load = load + take
            shift = shift + 2.5 * take
        # Propagate the marginal serial exchange time into the follower ETA.
        # Captive and flexible queues can have different next services.
        own_follow = own_follow + 2.5 * own * (own_follow - shift)
        merged_follow = merged_follow + 2.5 * shared * (merged_follow - shift)
        back = np.maximum(0, stop.own_back + own_follow + ERROR - shift)
        rival = np.maximum(0, stop.merged_back + merged_follow + ERROR - shift)
        # Rejoin the nominal service clock one bus beyond the follower.
        # Advancing its departure shortens one gap and lengthens the next.
        cost = (cost + own * (front**2 + back**2 + (stop.headway - own_follow)**2)
                + shared * (merged**2 + rival**2 + (stop.headway/2 - merged_follow)**2))
        imbalance = (own * (stop.own_front + shift - back)**2
                     + shared * (stop.merged_front + shift - rival)**2)
        # Service utilization (serial seconds of work arriving per second)
        # gives the first-order amplification of an imbalance through dwell.
        cost = cost + price * 2.5 * rate * imbalance
        wait = (own * back + shared * rival) / rate
        cost = cost + 2 * ((due - served) * (wait + hold) + (late - captured) * (wait + hold/2))
        if single_berth:
            blocked = np.maximum(0, shift + 4 - stop.merged_back - merged_follow - ERROR)
            cost = cost + blocked * initial
    return cost


@lru_cache(maxsize=256)
def _paths(first, depth):
    return np.asarray(list(product(first, *([GRID] * (depth - 1)))), dtype=float)


def best_sequence(stages, obs, single_berth, price):
    """Exhaust the remaining one to four stages. Replan at each departure."""
    grid = {*GRID, math.ceil(own_line_h_H(obs))}
    if stages[0].batch and 0 < stages[0].phase <= 60:
        grid.add(math.ceil(stages[0].phase))
    sequences = _paths(tuple(sorted(grid)), len(stages))
    costs = sequence_costs(stages, sequences, obs["onboard"], obs["capacity"], single_berth, price)
    return tuple(map(int, sequences[int(np.argmin(costs.mean(axis=1)))]))


def make_policy(arm, tracker, price=0.0):
    """Build an identical causal controller for a fresh live or fast tracker."""
    if arm not in ARMS:
        raise ValueError(f"Unknown Network B arm {arm}")
    if arm in SENSORS and tracker.cross != (arm == "L_MPC"):
        raise ValueError("ServiceTracker visibility must match the MPC arm")
    published = {bus: dict(times) for bus, times in tracker.eta.items()}
    single = tracker.config.berth_capacity == 1
    observed = {line: [] for line in tracker.by_line}
    nominal = tracker.config.through_load

    def choose(obs):
        if not obs["control"]:
            return 0
        start = perf_counter_ns()
        if arm in POLICIES:
            command = POLICIES[arm](obs)
        else:
            # After the first (partly filled) bus, shrink realized through
            # boardings towards a one-bus nominal prior, separately per line.
            counts = observed[obs["line"]]
            if obs["premerge"]:
                counts.append(obs["onboard"])
            scale = ((nominal + sum(counts[1:])) / (nominal * len(counts))
                     if counts and nominal else 1.0)
            stages = corridor(obs, tracker, published[obs["bus_id"]], scale)
            if not stages:
                return 0  # Discharge only. No later shared boarding is possible.
            command = best_sequence(stages, obs, single, price)[0]
            choose.depths.append(len(stages))
        choose.latency.append(perf_counter_ns() - start)
        return command

    choose.latency = []
    choose.depths = []
    return choose


def run_arm(tape, arm, price=0.0):
    cross = arm not in ("L0_MPC", "own_line_h_H", "zero")
    sim = FastSimulator(tape, can_use_cross_line=cross)
    choose = make_policy(arm, sim.tracker, price)
    outcome = sim.run(choose)
    if outcome["missed_alightings"] or outcome["teleports"] or sim.launched:
        raise RuntimeError("Unresolved service or an undrained vehicle")
    result = {key: outcome[key] for key in (
        "Y_core", "W_core", "V_core", "R_core", "Y_background", "bus_hours",
        "denials_core", "berth_wait_seconds", "manifest_sha256")}
    result["two_stage"] = sum(k >= 2 for k in choose.depths)
    result["depths"] = [choose.depths.count(k) for k in range(1, 5)]
    result["hold_s"] = sum(math.ceil(d["hold"]) for d in outcome["log"])
    return result, choose.latency


def _cell(job):
    seed, rho, pressure, regime, coupled, headway_s, candidates = job
    tape = make_tape(seed, rho, pressure, regime, coupled, headway_s)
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
                headway_s=headway_s, manifest_sha256=digest, arms=results), latencies


def _cases(days):
    for h, regimes in REGIMES.items():
        yield from product(days, (0.5, 2.0), (0.6, 1.0), regimes, (True, False), (h,))


def _fit(pool):
    if training_feeder_phase() != FEEDER_PHASE:
        raise RuntimeError("Historical interchange phase disagrees with the nominal prior")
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
            own_minus_restricted=scores["own_line_h_H"] - scores["L0_MPC"],
            own_minus_live=scores["own_line_h_H"] - scores["L_MPC"],
            best_other_minus_live=min(scores[a] for a in ARMS if a != "L_MPC") - scores["L_MPC"],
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
            topology = "coupled" if case[4] else "uncoupled"
            arms = [(a, a, fits[topology, a]["price"] if a in SENSORS else 0.0) for a in ARMS]
            jobs.append((*case, arms))
        for row, times in pool.map(_cell, jobs):
            rows.append(row)
            for arm in ARMS:
                latencies[arm].extend(times[arm])
            if len(rows) % 40 == 0:
                print(f"Evaluated {len(rows)}/{len(jobs)} paired manifests", flush=True)
    details = []
    summary = {}
    for h, regimes in REGIMES.items():
        panel = [r for r in rows if r["headway_s"] == h]
        for regime, rho, pressure in product(regimes, (0.5, 2.0), (0.6, 1.0)):
            sample = [r for r in panel if (r["regime"], r["rho"], r["pressure"])
                      == (regime, rho, pressure)]
            details.append(dict(headway_s=h, regime=regime, rho=rho, pressure=pressure,
                                **_comparison(sample)))
        for prefix in ("single", *(r for r in regimes if r.startswith("sigma")), "sigma"):
            sample = [r for r in panel if r["regime"].startswith(prefix)]
            if not sample:
                continue
            label = f"H{h}_" + ("recurring" if prefix == "sigma" else prefix)
            summary[label] = _comparison(sample)
            summary[label]["by_day"] = {
                seed: _comparison([r for r in sample if r["seed"] == seed])["double_difference"]
                for seed in DAYS}
            metrics = ("W_core", "V_core", "R_core", "Y_background", "bus_hours")
            summary[label]["live_minus_restricted"] = {
                m: mean(r["arms"]["L_MPC"][m] - r["arms"]["L0_MPC"][m] for r in sample
                        if r["topology"] == "coupled") for m in metrics}
    latency = {a: _latency(values) for a, values in latencies.items()}
    for a in SENSORS:
        latency[a]["two_stage_fraction"] = sum(r["arms"][a]["two_stage"] for r in rows) / latency[a]["n"]
        latency[a]["depths"] = [sum(r["arms"][a]["depths"][k] for r in rows) for k in range(4)]
    return dict(training_days=TRAIN, development_days=DAYS,
                nominal_feeder_phase=FEEDER_PHASE, regularization_grid=PRICES,
                price_fits={f"{t}_{a}": fit for (t, a), fit in fits.items()},
                summary=summary, latency=latency, details=details, trials=rows)


def markdown(report):
    rows = report["trials"]
    details = report["details"]
    recurring = [r["coupled"] for r in details if r["regime"].startswith("sigma")]
    wins = sum(c["best_other_minus_live"] > 0 for c in recurring)
    matched = sum(r["coupled"]["own_minus_restricted"] >= 0 for r in details)
    matched_null = sum(r["uncoupled"]["own_minus_restricted"] >= 0 for r in details)
    individual = [r["arms"] for r in rows if r["topology"] == "coupled"
                  and r["regime"].startswith("sigma")]
    day_wins = sum(a["L_MPC"]["Y_core"] < min(a[k]["Y_core"] for k in ARMS if k != "L_MPC")
                   for a in individual)
    controls = [r for r in rows if r["topology"] == "uncoupled"]
    exact = sum(r["arms"]["L0_MPC"] == r["arms"]["L_MPC"] for r in controls)
    text = [
        "# Network B coordination and transfer", "",
        f"L0_MPC matched or beat own_line_h_H in **{matched}/{len(details)}** coupled and "
        f"**{matched_null}/{len(details)}** uncoupled cells by six-day mean core Y. "
        f"L_MPC beat L0_MPC and every baseline in **{wins}/{len(recurring)}** coupled "
        f"recurring cell means and **{day_wins}/{len(individual)}** individual day-cell "
        f"comparisons. The two MPC arms agreed on every reported fast outcome in "
        f"**{exact}/{len(controls)}** uncoupled trials.", "",
        f"The fast screen paired six arms on {len(rows)} immutable manifests from "
        f"{len(DAYS)} held-out days {DAYS[0]}–{DAYS[-1]}. Each line direction has 20 "
        "core cycles at H = 360 s or 12 at H = 600 s. Departures have a half-period "
        "stagger and a random origin. Capacity is 50, transfer share is 10% and signals "
        "are off. Coupled demand has 70% flexible local riders and one berth. Its "
        "uncoupled twin uses the same entry times and OD pairs, captive service and "
        "four berths. All runs drained and reconciled passenger IDs.", "",
        "Core entries span [1800, 9000) s. Service continues to 12600 s and vehicles "
        "must retire before 14400 s. Core Y is twice waiting plus riding, in seconds "
        "per passenger, including unfinished journeys. Means weight days and cells "
        "equally. G is L0_MPC minus L_MPC. DD subtracts uncoupled G from coupled G. "
        "Positive differences favor the second arm.", "",
        "Single shocks affect one B eastbound approach. Recurring shocks use paired "
        "standard Gaussian draws scaled by σ over all 80 or 48 core launches. Both "
        "approach links must land on the one-second SUMO clock, so each receives "
        "the nearest integer to half the shock. Total delays are clipped to [−90, 150] "
        "s at H = 360 s and [−90, 250] s at H = 600 s. The −90 s floor preserves a "
        "70 s minimum link time. Clipping shifts the mean slightly positive. Rounding "
        "can yield zero. The earlier Track 3 report used continuous shocks and predates "
        "the three-second protection after the last exchange. The table compares all "
        "arms on the same updated service clock.", "",
        "## Fast estimates by headway", "",
        "| Panel | Coupled G | Uncoupled G | DD | Positive DD days | Own − L0 | "
        "Own − live | Best other − live |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for regime, s in report["summary"].items():
        c = s["coupled"]
        days = sum(d > 0 for d in s["by_day"].values())
        text.append(f"| {regime} | {c['G_live']:+.6f} | {s['uncoupled']['G_live']:+.6f} | "
                    f"{s['double_difference']:+.6f} | {days}/{len(DAYS)} | "
                    f"{c['own_minus_restricted']:+.6f} | {c['own_minus_live']:+.6f} | "
                    f"{c['best_other_minus_live']:+.6f} |")
    text += ["", "## Coupled trade-offs", "",
             "Changes are live minus restricted. Waiting and riding are unweighted seconds "
             "per core passenger. Completion is in percentage points. Background Y covers "
             "warm-up and tail riders. Bus hours cover the entire simulated day.", "",
             "| Panel | Δ waiting | Δ riding | Δ core completion | Δ background Y | Δ bus hours |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, group in report["summary"].items():
        d = group["live_minus_restricted"]
        values = d["W_core"], d["V_core"], 100*d["R_core"], d["Y_background"], d["bus_hours"]
        text.append(f"| {name} | " + " | ".join(f"{x:+.6f}" for x in values) + " |")
    text += ["", "## Paired fast cell contrasts", "",
             "Own denotes own_line_h_H. Best other is the best mean among L0_MPC "
             "and the four baselines. All three benchmark comparisons use coupled service.", "",
             "| H | Regime | ρ | Pressure | Coupled G | Uncoupled G | DD | "
             "Own − L0 | Own − live | Best other − live |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in details:
        c = r["coupled"]
        text.append(f"| {r['headway_s']} | {r['regime']} | {r['rho']} | {r['pressure']} | "
                    f"{c['G_live']:+.6f} | {r['uncoupled']['G_live']:+.6f} | "
                    f"{r['double_difference']:+.6f} | {c['own_minus_restricted']:+.6f} | "
                    f"{c['own_minus_live']:+.6f} | {c['best_other_minus_live']:+.6f} |")
    text += ["", "## Fast core Y by arm", "",
             "| H | Regime | ρ | Pressure | Topology | " + " | ".join(ARMS) + " |",
             "|---:|---|---:|---:|---|" + "---:|" * len(ARMS)]
    for r in details:
        for topology in ("coupled", "uncoupled"):
            values = " | ".join(f"{r[topology]['Y'][a]:.6f}" for a in ARMS)
            text.append(f"| {r['headway_s']} | {r['regime']} | {r['rho']} | "
                        f"{r['pressure']} | {topology} | {values} |")
    text += ["", "## Causal forecasts and calibration", "",
             "Both twins use the fresh tracker’s neutral timetable, published OD rates, "
             "own-line service history, current load, eligible queue and available seats. "
             "L0 imputes the rival’s half-period stagger. L adds observed departures and "
             "updated cross-line ETAs where riders or a berth are shared. Launch reveals "
             "approach speed. Neither controller receives a future delay, passenger tape, "
             "noise scale or pressure multiplier.", "",
             "Each line’s realized pre-merge load estimates demand. The first bus, which "
             "has a partial collection interval, is excluded. The cumulative mean includes "
             "one nominal bus as a prior. Nominal excess demand at the interchange is "
             "a periodic feeder pulse. Historical entries pooled over training days "
             "9801–9802 put its phase at H/2. Only the expected batch size and clock "
             "enter the forecast. No evaluation arrivals set this prior.", "",
             "Each twin exhausts up to four remaining decision stages, then executes only "
             "the first command. All stages use 0–60 s in 15 s increments. The first adds "
             "the rounded own-line rule and a feasible feeder connection. Each path is "
             "common across eight equiprobable rate (±15%), link time (±4.5%) and ETA "
             "(±12 s) scenarios. The objective integrates queue waiting, ride delay, "
             "capacity displacement and berth blocking. Displaced boardings alter the "
             "next bus’s dwell and downstream gaps. A further nominal service closes the "
             "wait integral. At stop 6 the focal and follower marginal alighting costs "
             "cancel under equal nominal through loads. A fluid approximation cannot "
             "resolve individual boardings, stochastic order changes or unequal loads. "
             "The linear follower dwell response to gap changes can overstate time saved "
             "when capacity binds. "
             "The fast and live evaluations use individual riders.", "",
             "A dimensionless penalty multiplies the squared front–back imbalance, "
             "weighted by stream arrival rate and door utilization. Each twin and "
             "topology independently selects one scalar by minimum mean training Y "
             "over days 9801–9802 and all 28 cells. Both headways share each frozen "
             "fit. G compares the two separately calibrated policies. It combines "
             "the sensor change with any difference in selected penalty. JSON contains "
             "the training grid and scores.", "",
             "| Twin and topology | Penalty |", "|---|---:|"]
    for name, fit in report["price_fits"].items():
        text.append(f"| {name} | {fit['price']} |")
    text += ["", "Policy timing includes extracting MPC forecasts. The final platform "
             "only discharges riders. MPC makes no decision there. Times depend on the host.", "",
             "| Arm | Decisions | p50 ms | p95 ms | p99 ms | Counts at depths 1, 2, 3, 4 |",
             "|---|---:|---:|---:|---:|---|"]
    for name, t in report["latency"].items():
        depth = ", ".join(map(str, t["depths"])) if name in SENSORS else "—"
        text.append(f"| {name} | {t['n']} | {t['p50_ms']:.6f} | "
                    f"{t['p95_ms']:.6f} | {t['p99_ms']:.6f} | {depth} |")
    if "live" in report:
        from bus_h2o.route_a_control_screen.network_b_live import live_markdown
        text.append(live_markdown(report["live"]))
    text += ["", "These synthetic development estimates do not establish transfer "
             "to a real city or qualify a learned controller.", ""]
    return "\n".join(text)


def main():
    from bus_h2o.route_a_control_screen.network_b_live import live_screen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = screen(args.workers)
    report["live"] = live_screen(report, min(6, args.workers))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))
                                           + "\n", encoding="utf-8")
    OUTPUT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["live"]["summary"], indent=2))


if __name__ == "__main__":
    main()
