"""Run the eight Pilot 1A arms in the aligned v7 event simulator."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace

import numpy as np

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.mdp_contract_v7 import RAW_EVENT_STATE_INDEX as IDX
from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
from bus_h2o.route_a.causal_prior import load_prior
from bus_h2o.route_a.fixed_table import TABLE_PATH
from bus_h2o.route_a.pilot_1a_runner import CORE_ARMS, choose_hold

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "diagnostics/pilot_1a_fast_summary"
HORIZON = 24_000
DEMANDS = (1.0, 1.25)
A0, A1, A2, A3, A4, A5 = CORE_ARMS
ARMS = (A0, A1, A2, A3, "A2_early_only", "A2_final_only", A4, A5)
PAIRS = [(arm, ref) for ref in (A0, A1) for arm in ARMS if arm != ref]
PAIRS.extend([(A2, A3), (A2, A4)])
METRICS = ("Y", "W", "V", "R_cmp", "U", "missed_alighting_events")


class PilotEnv(AllLinesSimEnv):
    """Look up every raw event at the physical stop, including shared stops."""

    def _eligible_arrival_rate(self, line_env, station, sim_time):
        return self.prior.rate(station.physical_stop_id, line_env.line_id, sim_time)


def _shift_line(line):
    """Retime this episode's operating trips after reset, preserving all targets."""
    trips = line.timetables
    published = [t.launch_time for t in trips]
    shifted = 0
    for i, trip in enumerate(trips):
        if 3600 <= published[i] < 18000:
            trip.launch_time += 150
            shifted += 1
        if trip.launch_turn != i or (i and trip.launch_time <= trips[i-1].launch_time):
            raise ValueError(f"Invalid shifted trip order on {line.line_id}")

    # launch_bus derives scheduled gaps from operating launches. Restore the
    # published gaps before the aligned simulator observes the first stop.
    launch = line.launch_bus

    def launch_with_published_targets(trip):
        launch(trip)
        bus = line.bus_all[-1]
        i = trip.launch_turn
        bus.scheduled_forward_headway = published[i] - published[i-1] if i else None
        bus.scheduled_backward_headway = (
            published[i+1] - published[i] if i+1 < len(published) else None
        )

    line.launch_bus = launch_with_published_targets
    return shifted


def _event(line, bus_id, raw):
    """Translate physical, unnormalized observations to the frozen SUMO policy API."""
    trip = line.bus_all[bus_id].trip_id
    forward = bool(raw[IDX["forward_bus_present"]])
    backward = bool(raw[IDX["backward_bus_present"]])
    base = compute_uncompressed_h_H(
        raw[IDX["forward_headway_seconds"]], raw[IDX["target_forward_headway_seconds"]], forward,
        raw[IDX["backward_headway_seconds"]], raw[IDX["target_backward_headway_seconds"]], backward,
    )
    return SimpleNamespace(
        line_id=line.line_id, stop_idx=int(raw[IDX["station_index"]]),
        sim_time=raw[IDX["sim_time_seconds"]],
        forward_bus_present=forward, backward_bus_present=backward,
        onboard_passengers=raw[IDX["onboard_passengers"]], bus_capacity=raw[IDX["bus_capacity"]],
        metadata=dict(b_x=base, trip_idx=trip, final_trip=trip == len(line.timetables) - 1,
                      causal_lambda=raw[IDX["eligible_arrival_rate_per_second"]]),
    )


def _metrics(n, wait, ride, completed, unfinished, misses):
    return dict(Y=(2 * wait + ride) / n, W=wait / n, V=ride / n,
                R_cmp=completed / n, U=unfinished, missed_alighting_events=misses)


def _episode(job):
    demand, arm, seed = job
    random.seed(seed)
    np.random.seed(seed)
    with redirect_stdout(io.StringIO()):
        env = PilotEnv(
            str(HERE.parent / "calibrated_env"), observation_schema="v7",
            episode_seconds=HORIZON, route_a_aligned=True,
            observation_speed_seed=seed, demand_scale=demand,
        )
        env.prior = load_prior()
        env.reset()
    lines = env.line_map.values()
    shifted = sum(_shift_line(line) for line in lines) if arm in (A4, A5) else 0
    while not env.done:
        actions = {
            (lid, bid): choose_hold(arm, _event(env.line_map[lid], bid, obs[-1]), table="empirical")
            for (lid, bid), obs in env.state.items() if obs
        }
        env.step_to_event(actions)

    journeys = env.last_episode_journey_summary
    ledger = env.passenger_time_snapshot
    n = journeys["departed_journeys"]
    completed = journeys["completed_journeys"]
    unfinished = journeys["unfinished_journeys"]
    buses = [bus for line in lines for bus in line.bus_all]
    cohort = sorted((p.journey_id, p.source_departure_time) for line in lines
                    for p in line.last_episode_passengers if p.leg_index == 0)
    if not (
        env.current_time == ledger.time_seconds == HORIZON
        and 0 < n == len(cohort) == journeys["generated_journeys"] == completed + unfinished
        and journeys["journey_state_balance_error"] == 0
        and len(buses) == 389 and all(b.terminal_arrival_time is not None for b in buses)
    ):
        raise RuntimeError(f"Failed cohort, service or horizon checks for {job}: {journeys}")
    wait, ride = ledger.accrued_wait_seconds, ledger.accrued_in_vehicle_seconds
    misses = sum(b.missed_alightings for b in buses)
    return dict(
        demand=demand, arm=arm, seed=seed, shifted_trips=shifted,
        cohort_sha256=sha256(json.dumps(cohort).encode()).hexdigest(),
        N_dep=n, completed=completed, accrued_wait_seconds=wait, accrued_in_vehicle_seconds=ride,
        **_metrics(n, wait, ride, completed, unfinished, misses),
    )


def _delta(candidate, reference):
    if (candidate["cohort_sha256"] != reference["cohort_sha256"]
            or candidate["N_dep"] != reference["N_dep"]):
        raise ValueError("Passenger cohorts differ between paired arms")
    # Difference the integer ledgers first, then divide by common departures.
    return _metrics(candidate["N_dep"], *(candidate[k] - reference[k] for k in (
        "accrued_wait_seconds", "accrued_in_vehicle_seconds", "completed",
        "U", "missed_alighting_events",
    )))


def _means(rows):
    return {k: mean(row[k] for row in rows) for k in METRICS}


def _report(episodes, seeds):
    index = {(r["demand"], r["arm"], r["seed"]): r for r in episodes}
    means, pairs = [], []
    for demand in DEMANDS:
        for arm in ARMS:
            rows = [index[demand, arm, seed] for seed in seeds]
            means.append(dict(demand=demand, arm=arm, **_means(rows)))
        for arm, ref in PAIRS:
            differences = [_delta(index[demand, arm, s], index[demand, ref, s]) for s in seeds]
            pairs.append(dict(
                demand=demand, candidate=arm, reference=ref, **_means(differences),
                by_seed={k: [row[k] for row in differences] for k in METRICS},
            ))
    return dict(
        route_a_aligned=True, horizon_seconds=HORIZON, simulator_seeds=seeds,
        prior_sha256=load_prior().sha256, table_sha256=sha256(TABLE_PATH.read_bytes()).hexdigest(),
        pairing="Candidate minus reference within demand and seed. Arrays follow simulator_seeds.",
        episodes=episodes, means=means, paired_deltas=pairs,
    )


def _markdown(report):
    seeds = ", ".join(map(str, report["simulator_seeds"]))
    lines = [
        "# Pilot 1A aligned fast simulator", "",
        f"{len(report['episodes'])} episodes at {HORIZON:,} s with seeds {seeds}. "
        "Each seed has equal weight. Y = 2W + V in seconds per departed passenger. "
        "U counts unfinished journeys. Misses count missed alighting events.", "",
        "All arms use the frozen nominal arrival prior. A3 uses the frozen empirical F table. "
        "A4 and A5 delay launches in [3600, 18000) by 150 s and retain published headway targets.", "",
        "| Demand | Arm | Y | W | V | R_cmp (%) | U | Misses |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["means"]:
        lines.append(f"| {r['demand']:.2f} | {r['arm']} | {r['Y']:.3f} | {r['W']:.3f} | "
                     f"{r['V']:.3f} | {100*r['R_cmp']:.4f} | {r['U']:.1f} | "
                     f"{r['missed_alighting_events']:.1f} |")
    lines += [
        "", "## Paired differences", "",
        "Each difference subtracts the reference within a seed before averaging. "
        "Negative ΔY favors the candidate. JSON stores completion as a fraction.", "",
        "| Demand | Candidate | Reference | ΔY | ΔW | ΔV | ΔR_cmp (pp) | ΔU | ΔMisses |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["paired_deltas"]:
        lines.append(f"| {r['demand']:.2f} | {r['candidate']} | {r['reference']} | "
                     f"{r['Y']:+.3f} | {r['W']:+.3f} | {r['V']:+.3f} | "
                     f"{100*r['R_cmp']:+.4f} | {r['U']:+.1f} | {r['missed_alighting_events']:+.1f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5, help="Consecutive seeds starting at 9921")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1:
        parser.error("seeds and workers must be positive")
    seeds = list(range(9921, 9921 + args.seeds))
    jobs = list(product(DEMANDS, ARMS, seeds))
    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, result in zip(jobs, pool.map(_episode, jobs)):
            episodes.append(result)
            print(f"[{len(episodes)}/{len(jobs)}] {job} Y={result['Y']:.3f}", flush=True)
    report = _report(episodes, seeds)
    markdown = _markdown(report)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    OUTPUT.with_suffix(".md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
