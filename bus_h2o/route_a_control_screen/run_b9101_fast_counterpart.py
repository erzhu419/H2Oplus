"""Replay Pilot 1A block 9101 on its exact SUMO passenger files in the v2 fast simulator.

Run with python -m bus_h2o.route_a_control_screen.run_b9101_fast_counterpart
--scenario-root PATH --workers 4. PATH contains both Pilot 1A demand folders.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
from itertools import combinations, product
import json
from pathlib import Path
import random

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "bus_h2o.route_a_control_screen"

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a import planned_comparators as pc
from bus_h2o.route_a.causal_prior import _digest, load_prior
from bus_h2o.route_a.continuation import (
    DEADLINE, DRAIN_END, ROUTE_NAMES, cohort_accounting, continuation_fleet, frozen_tail_launches,
)
from bus_h2o.route_a.fleet_blocks import CausalResourceMask, fleet_metrics_from_snapshot
from bus_h2o.route_a_sim.pilot_1a_fast_counterpart import _event
from bus_h2o.sumo_provenance import sha256
from .run_changsha_screen import ART, BASE, ROOT, tails, unpack

BLOCK = 9101
SEED = pilot.BLOCKS[BLOCK]
DEMANDS = (1.0, 1.25)
ARMS = dict(zip(("A0", "A1", "A2", "F_closed"), pilot.CORE_ARMS[:4]))
OUTPUT = ROOT / "diagnostics" / "changsha_b9101_fast_counterpart.json"


def _scenario(root, demand):
    """Validate the portable files in the scenario directory without loading SUMO."""
    scale = format(demand, "g").replace(".", "p")
    folder = root / f"demand_{scale}_jitter120s_seed{SEED}"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if ((manifest["selection_seed"], manifest["demand_scale"], manifest["depart_jitter_seconds"])
            != (SEED, demand, 120)):
        raise ValueError(f"unexpected block 9101 demand manifest in {folder}")
    hashes = {Path(k).name: v for k, v in manifest["scenario_sha256"].items()}
    if set(hashes) != {*ROUTE_NAMES, "passenger_objects.add.xml", "scenario.sumocfg"}:
        raise ValueError("incomplete scenario hashes")
    for name, digest in hashes.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"changed scenario file {folder / name}")
    return folder, dict(scenario_sha256=hashes, registered_core=manifest["scaled_total_persons"],
                        generator_sha256=manifest["generator_sha256"])


def _table():
    table = unpack(json.loads((ART / "F_closed_v2.json").read_bytes())["s_0"])
    provenance = table.provenance
    if (BASE.sha256 != provenance["timetable_sha256"]
            or tails() != provenance["common_tail"]
            or load_prior(continuation=True).sha256 != provenance["prior"]
            or any(sha256(pc._calibration_path() / name) != digest
                   for name, digest in provenance["calibration_sha256"].items())):
        raise ValueError("F_closed and the evaluation inputs disagree")
    return table


def _simulate(folder, continued, arm, table):
    random.seed(BLOCK)
    np.random.seed(BLOCK)
    calibration = pc._calibration_path()
    with redirect_stdout(io.StringIO()):
        env = AllLinesSimEnv(
            str(calibration), observation_schema="v7", observation_speed_seed=BLOCK,
            network_xml=str(calibration.parent / "network_data/a_sorted_busline_edge.xml"),
            route_a_service_v2=True, scenario_dir=folder, demand_seed=SEED,
            continuation=continued, published_timetable=BASE.launches,
            episode_seconds=DRAIN_END if continued else DEADLINE,
            resource_mask=CausalResourceMask(),
        )
        env.reset()
    if env.current_observation_speed_profile["demand_scale"] != 1.0:
        raise RuntimeError("expected nominal v2 observation speeds")
    while not env.done:
        commands = {
            (line, bus): pilot.choose_hold(
                ARMS[arm], _event(env.line_map[line], bus, obs[-1]),
                table=table, continuation=continued)
            for (line, bus), obs in env.state.items() if obs
        }
        env.step_to_event(commands)

    departures = {r["journey_id"]: r["source_departure_time"]
                  for r in env._pending_initial_journeys}
    final = env.capture_full_system_snapshot()
    if (final["time_seconds"] != env.episode_seconds
            or final["missed_alighting_events"] or env.resource_mask.projection_count
            or env.last_episode_journey_summary["journey_state_balance_error"]
            or set(final["departed_ids"]) != departures.keys()):
        raise RuntimeError("incomplete passenger reconciliation")
    if continued:
        fleet = continuation_fleet(final, env.expected_trip_ids)
    else:
        fleet = fleet_metrics_from_snapshot(final, {k: k.rsplit("_", 1)[0] for k in BASE.launches})
    snapshots = {DEADLINE: env.deadline_snapshot} if continued else {}
    snapshots[int(env.episode_seconds)] = final
    cohorts = cohort_accounting(departures, final, snapshots[DEADLINE])
    episode = dict(
        arm=arm, decision_count=len(env.resource_mask.log),
        quantized_hold_seconds=sum(env.resource_mask.spent.values()),
        departures_sha256=_digest(departures), prior_sha256=env.prior.sha256,
        K_min=fleet["min_fleet_lower_bound"], bus_hours=fleet["active_bus_hours"],
        fleet_blocks=fleet, cohorts=cohorts,
        snapshots={t: _summary(s) for t, s in snapshots.items()},
    )
    return episode, snapshots


def _summary(snapshot):
    fields = ("time_seconds", "registered_count", "departed_count", "completed_count",
              "unfinished_count", "waiting_passengers", "in_vehicle_passengers",
              "accrued_wait_seconds", "accrued_in_vehicle_seconds", "missed_alighting_events")
    n = snapshot["departed_count"]
    w, v = snapshot["accrued_wait_seconds"], snapshot["accrued_in_vehicle_seconds"]
    return dict({k: snapshot[k] for k in fields}, W=w / n, V=v / n, Y=(2 * w + v) / n,
                R_phys=snapshot["completed_count"] / n,
                departed_ids_sha256=_digest(snapshot["departed_ids"]))


def _difference(first, second, background):
    left, right = [pilot._cohort_snapshot(s, background=background) for s in (first, second)]
    pair = pilot.matched_pair(left, right)

    def mean_delta(field):
        return (right[field] - left[field]) / pair["departed_count"]

    return dict(delta_Y=pair["delta_welfare_seconds_per_passenger"],
                delta_W=mean_delta("accrued_wait_seconds"),
                delta_V=mean_delta("accrued_in_vehicle_seconds"),
                delta_R_pp=pair["delta_completion_pp"])


def _cell(job):
    root, demand, continued = job
    folder, evidence = _scenario(root, demand)
    table = _table()
    episodes, snapshots = {}, {}
    for arm in ARMS:
        episode, snapshots[arm] = _simulate(folder, continued, arm, table)
        episodes[arm] = episode
        core = episode["cohorts"]["core"]
        if core["N"] != evidence["registered_core"]:
            raise RuntimeError("core cohort differs from SUMO manifest")
        print(f"{demand:.2f} continued={continued} {arm} core Y={core['Y']:.6f}", flush=True)
    if len({e["departures_sha256"] for e in episodes.values()}) != 1:
        raise RuntimeError("paired departure tapes differ")
    pairs = []
    for ref, candidate in combinations(ARMS, 2):
        deltas = {}
        for time, left in snapshots[ref].items():
            right = snapshots[candidate][time]
            deltas[time] = dict(core=_difference(left, right, False))
            if continued:
                deltas[time]["background"] = _difference(left, right, True)
        a, b = episodes[ref], episodes[candidate]
        pairs.append(dict(reference=ref, candidate=candidate, snapshots=deltas,
                          delta_K_min=b["K_min"] - a["K_min"],
                          delta_bus_hours=b["bus_hours"] - a["bus_hours"]))
    return dict(demand=demand, mode="continued" if continued else "finite",
                horizon_s=DRAIN_END if continued else DEADLINE, **evidence,
                episodes=list(episodes.values()), paired_deltas=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    jobs = list(product((args.scenario_root,), DEMANDS, (False, True)))
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        cells = list(pool.map(_cell, jobs))
    table = _table()
    report = dict(
        block=BLOCK, demand_seed=SEED, background_seed_if_continued=SEED + 100000,
        depart_jitter_seconds=120, simulator="AllLinesSimEnv", route_a_service_v2=True,
        timetable="s_0", core_launches_sha256=BASE.sha256,
        tail_launches_sha256=_digest(dict(frozen_tail_launches())),
        arms=ARMS, F_closed_sha256=table.sha256,
        calibration_sha256=table.provenance["calibration_sha256"],
        shock="none", trip_hold_cap=None, continuation_controller="common h_H from 18000 s",
        accounting="Y = 2W + V in seconds per departed passenger at each snapshot. "
                   "Paired deltas are candidate minus reference. "
                   "Completion deltas are percentage points.",
        cells=cells,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
