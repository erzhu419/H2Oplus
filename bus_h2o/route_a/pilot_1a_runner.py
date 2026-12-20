"""Run Pilot 1A with one libsumo process per worker.

The default grid is the 12-episode screen. Run from the project root with
`python -m bus_h2o.route_a.pilot_1a_runner --output-dir /path/to/results`.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

if not __package__:  # Also support direct invocation by file path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bus_h2o.route_a.causal_prior import PRIOR_PATH, load_prior
from bus_h2o.route_a.continuation import DEADLINE, DRAIN_END, prepared_scenario
from bus_h2o.route_a.depot_shift import shifted_scenario
from bus_h2o.route_a.fleet_blocks import CausalResourceMask, fleet_metrics_from_snapshot
from bus_h2o.route_a.shocks import SHOCK_TYPES
from bus_h2o.route_a.fixed_table import (
    FixedFloorTable,
    TABLE_PATH,
    causal_60_active,
    fixed_table_empirical,
    fixed_table_starter,
)
from bus_h2o.sumo_provenance import (
    FORMAL_V7_SUMO_VERSION,
    configure_sumo_backend_environment,
    load_validated_scenario,
    sha256,
)
from reproducibility.build_passenger_scenarios import build_scenario

PACKAGE = Path(__file__).resolve().parent
SCENARIOS = PACKAGE.parent / "route_a_scenarios" / "pilot_1a"
BLOCKS = {9101: 9201, 9102: 9202, 9103: 9203}
DEMANDS = (0.75, 1.0, 1.25)
CORE_ARMS = (
    "A0_zero",
    "A1_h_H",
    "A2_causal_h_H_60",
    "A3_fixed_table_F_h_H",
    "A4_depot_p150_h_H",
    "A5_depot_p150_causal_h_H_60",
)
ARMS = CORE_ARMS + ("A2_early_only", "A2_final_only", "A6_schedule_earliness")
FLOORS = {"starter": fixed_table_starter, "empirical": fixed_table_empirical}
DEFAULT_TABLE = "empirical"


def resolve_sumo_root(sumo_root=None) -> Path:
    """Locate the read-only sibling network in a checkout or nested worktree."""
    candidates = (
        [Path(sumo_root).expanduser()] if sumo_root is not None
        else (parent / "SUMO_ruiguang" for parent in PACKAGE.parents)
    )
    for root in candidates:
        if (root / "online_control/control_sim_traci_period.sumocfg").is_file():
            return root.resolve()
    raise FileNotFoundError("Set --sumo-root to the SUMO_ruiguang directory")


def configure_runtime(sumo_root=None) -> Path:
    """Bind the in-process backend before importing the bridge or sim_obj."""
    online = resolve_sumo_root(sumo_root) / "online_control"
    if str(online) not in sys.path:
        sys.path.insert(0, str(online))
    configure_sumo_backend_environment("libsumo")
    import sumo

    os.environ["SUMO_HOME"] = sumo.SUMO_HOME
    # traci imports libsumo. Importing them in reverse order leaves traci
    # partially initialized in version 1.25.
    import traci

    if not traci.isLibsumo():
        raise RuntimeError("Pilot 1A requires libsumo as traci")
    packages = ("eclipse-sumo", "libsumo", "traci", "sumolib")
    versions = {name: version(name) for name in packages}
    versions["loaded"] = traci.getVersion()[1].split()[-1]
    if set(versions.values()) != {FORMAL_V7_SUMO_VERSION}:
        raise RuntimeError(f"Expected SUMO {FORMAL_V7_SUMO_VERSION}, found {versions}")
    return online


def generate_scenario(
    block=9101, demand=1.0, *, scenario_root=SCENARIOS, sumo_root=None
) -> Path:
    """Generate once per paired cell, before any worker starts reading it."""
    if block not in BLOCKS or demand not in DEMANDS:
        raise ValueError("Pilot 1A requires a fresh block and a registered demand")
    root = resolve_sumo_root(sumo_root)
    online = root / "online_control"
    routes = root / "e_passenger_rou"
    manifest = build_scenario(
        base_config=online / "control_sim_traci_period.sumocfg",
        passenger_routes=(
            routes / "3_modified_period_workday_passenger_VC_0805.rou.xml",
            routes / "3_modified_transfer_passenger_0805.rou.xml",
        ),
        passenger_objects=online / "initialize_obj/save_obj_passenger.add.xml",
        output_root=Path(scenario_root).resolve(),
        scale=float(demand),
        seed=BLOCKS[block],
        depart_jitter_seconds=120.0,
    )
    return manifest.parent


def choose_hold(arm, event, *, table=DEFAULT_TABLE) -> float:
    """Return a physical hold in seconds. No demand label or scoring horizon enters."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    if arm == "A0_zero":
        return 0.0
    meta = event.metadata
    if arm == "A6_schedule_earliness":
        # tdag059 uses actual arrival, before mandatory passenger exchange.
        return min(60.0, max(0.0, meta["scheduled_arrival_time"] - meta["arrive_time"]))
    base = meta["b_x"]
    if arm in ("A1_h_H", "A4_depot_p150_h_H"):
        return base
    if arm == "A3_fixed_table_F_h_H":
        floor = FLOORS[table](event) if isinstance(table, str) else fixed_table_empirical(event, table)
        return max(base, floor)
    if arm == "A2_early_only" and (meta["final_trip"] or not 0 <= event.stop_idx <= 4):
        return base
    if arm == "A2_final_only" and not meta["final_trip"]:
        return base
    if causal_60_active(
        event.sim_time, event.forward_bus_present, event.backward_bus_present,
        meta["causal_lambda"], event.onboard_passengers, event.bus_capacity,
    ):
        return 60.0
    return base


def _accounting_times(horizon, snapshots):
    if snapshots is None:
        snapshots = (24000, horizon) if horizon > 24000 else (horizon,)
    times = tuple(snapshots)
    if not times or len(times) != len(set(times)) or not all(0 < t <= horizon for t in times):
        raise ValueError("Snapshot times must be distinct and in (0, horizon]")
    return times


def _verify_host_schedule(online):
    """Check the published inputs before any private depot retiming or SUMO start."""
    sources = json.loads(PRIOR_PATH.read_bytes())["provenance"]["source_sha256"]
    for name in ("save_obj_bus.add.xml", "save_obj_line.add.xml"):
        path = online / "initialize_obj" / name
        if not path.is_file() or sha256(path) != sources.get(name):
            raise RuntimeError(f"Host schedule SHA-256 differs from frozen prior for {path}")


def _validate_full_snapshot(snapshot, scheduled_ids):
    now = snapshot["time_seconds"]
    if now < 24000:
        return
    if set(snapshot["departed_ids"]) != set(snapshot["registered_ids"]):
        raise RuntimeError(f"Departed and registered passenger IDs differ at {now}")
    for field in ("departed_trip_ids", "completed_trip_ids"):
        ids = set(snapshot[field])
        if len(snapshot[field]) != 389 or len(ids) != 389 or ids != scheduled_ids:
            raise RuntimeError(
                f"Expected all 389 scheduled trips in {field} at {now}, "
                f"missing={sorted(scheduled_ids - ids)}, unexpected={sorted(ids - scheduled_ids)}"
            )


def run_episode(
    scenario_dir, arm, *, block=9101, horizon=None, snapshots=None,
    table=DEFAULT_TABLE, sumo_root=None, service_v2=False, continuation=False,
    shock="none", trip_hold_cap=None, sumo_diagnostics_dir=None, custom_table_json=None,
    timetable_launches=None,
) -> dict:
    """Evaluate a fresh matched arm and collect all accounting times in one run."""
    if horizon is None:
        horizon = DRAIN_END if continuation else 27000
    if custom_table_json is not None:
        table = FixedFloorTable.from_json(custom_table_json)
    elif isinstance(table, dict):
        table = FixedFloorTable(table)
    if (continuation or shock != "none" or trip_hold_cap is not None
            or sumo_diagnostics_dir is not None or timetable_launches is not None):
        service_v2 = True
    snapshots = _accounting_times(horizon, snapshots)
    if continuation and horizon >= DRAIN_END:
        snapshots = tuple(sorted(set(snapshots) | {DEADLINE, DRAIN_END}))
    if (arm not in ARMS or block not in BLOCKS or shock not in SHOCK_TYPES
            or not (isinstance(table, FixedFloorTable) or table in FLOORS)):
        raise ValueError("Invalid Pilot 1A arm, table, or block")
    scenario_dir = Path(scenario_dir)
    runtime, scenario = load_validated_scenario(scenario_dir / "manifest.json")
    if (
        scenario["selection_seed"] != BLOCKS[block]
        or scenario["demand_scale"] not in DEMANDS
        or scenario["depart_jitter_seconds"] != 120.0
    ):
        raise ValueError("Scenario does not match the Pilot 1A block design")
    online = configure_runtime(sumo_root)
    _verify_host_schedule(online)
    from bus_h2o.sumo_env.rl_bridge import SumoRLBridge

    retimed = arm in ("A4_depot_p150_h_H", "A5_depot_p150_causal_h_H_60")
    if service_v2:
        context = prepared_scenario(
            scenario_dir, online_control=online, continuation=continuation,
            shock_type=shock, shift_seconds=150 if retimed else 0,
            timetable_launches=timetable_launches,
        )
    else:
        context = shifted_scenario(scenario_dir, online_control=online) if retimed else nullcontext()
    with context as shifted:
        bridge = SumoRLBridge(
            root_dir=str(shifted.root_dir if shifted else online),
            sumo_cfg=str(shifted.config_path if shifted else runtime["sumo_cfg"]),
            passenger_obj_xml=str(shifted.passenger_obj_xml) if service_v2 else runtime["passenger_obj_xml"],
            seed=block,
            max_steps=horizon,
            route_a_strict=True,
            snapshot_times=snapshots,
            published_launches=shifted.published_launches if shifted else None,
            route_a_service_v2=service_v2,
            causal_arrival_rate_prior=load_prior(continuation=continuation) if service_v2 else None,
            shock_type=shock, sumo_log_dir=sumo_diagnostics_dir,
            resource_mask=CausalResourceMask(trip_hold_cap) if service_v2 else None,
        )
        try:
            bridge.reset()
            while not bridge.done:
                events, _, _ = bridge.fetch_events()
                for event in events:
                    bridge.apply_action(event, choose_hold(arm, event, table=table))
            if bridge.current_time != horizon or set(bridge.snapshots) != set(snapshots):
                raise RuntimeError("Incomplete Pilot 1A episode or missing accounting snapshot")
            for snapshot in bridge.snapshots.values():
                if service_v2:
                    if set(snapshot["registered_ids"]) != shifted.departures.keys():
                        raise RuntimeError("SUMO registered IDs differ from prepared passenger inputs")
                    if snapshot["missed_alighting_events"]:
                        raise RuntimeError("incomplete physical service")
                    if continuation:
                        # At 24,000 s the tail is still in service.
                        continue
                if snapshot["registered_count"] != scenario["scaled_total_persons"]:
                    raise RuntimeError("SUMO cohort size differs from the passenger manifest")
                _validate_full_snapshot(snapshot, bridge.bus_obj_dic.keys())
            custom = isinstance(table, FixedFloorTable)
            result = {
                "arm": arm,
                "block": block,
                "demand": scenario["demand_scale"],
                "demand_seed": BLOCKS[block],
                "horizon_seconds": horizon,
                "sumo_version": FORMAL_V7_SUMO_VERSION,
                "scenario": scenario,
                "prior_sha256": bridge.causal_arrival_rate_prior.sha256,
                "table": ("custom" if custom else table) if arm == "A3_fixed_table_F_h_H" else None,
                "table_sha256": (
                    (table.sha256 if custom else sha256(TABLE_PATH) if table == "empirical" else None)
                    if arm == "A3_fixed_table_F_h_H" else None
                ),
                "depot_shift": shifted.metadata if retimed else None,
                "fleet_metrics": bridge.fleet_metrics(),
                "snapshots": bridge.snapshots,
                "decision_log": bridge.decision_log,
            }
            if service_v2:
                mask = bridge.resource_mask
                audit = bridge.audit_bus_service_semantics(require_all_departed_trips_completed=False)
                if not audit["passed"]:
                    raise RuntimeError(f"invalid completed trip service: {audit['checks']}")
                result.update(
                    route_a_service_v2=True,
                    inputs=shifted.metadata,
                    background_vehicle_teleports=bridge.background_vehicle_teleports,
                    service_audit=audit,
                    prior_schema=bridge.causal_arrival_rate_prior.schema,
                    resource_mask=dict(max_trip_hold_s=trip_hold_cap,
                                       projection_count=mask.projection_count,
                                       projection_rate=mask.projection_rate),
                    uncontrolled_visits=[r for r in bridge.service.log if not r.get("controlled", True)],
                    physical_exits=bridge.service.exits,
                )
                final = bridge.snapshots[max(snapshots)]
                if final["completed_trip_times"].keys() == bridge.bus_obj_dic.keys():
                    result["fleet_blocks"] = fleet_metrics_from_snapshot(
                        final, {key: b.belong_line_id_s for key, b in bridge.bus_obj_dic.items()}
                    )
                if continuation and horizon >= DRAIN_END:
                    from bus_h2o.route_a.continuation import cohort_accounting
                    result["cohorts"] = cohort_accounting(
                        shifted.departures, bridge.snapshots[DRAIN_END], bridge.snapshots[DEADLINE]
                    )
            return result
        finally:
            bridge.shutdown()


def matched_pair(reference, candidate) -> dict:
    """Reconcile candidate minus reference in passenger-seconds before averaging."""
    departed = set(reference["departed_ids"])
    if not departed or departed != set(candidate["departed_ids"]):
        raise ValueError("Paired arms require the same nonempty departed cohort")
    n = len(departed)
    left, right = reference["passenger_seconds_by_id"], candidate["passenger_seconds_by_id"]
    a, b = set(reference["completed_ids"]), set(candidate["completed_ids"])
    totals = []
    for snapshot, complete, costs in ((reference, a, left), (candidate, b, right)):
        if (
            n != snapshot["departed_count"] or n != len(snapshot["departed_ids"])
            or costs.keys() != departed or not complete <= departed
            or departed - complete != set(snapshot["unfinished_ids"])
        ):
            raise ValueError("Unreconciled matched cohort")
        total = 2 * snapshot["accrued_wait_seconds"] + snapshot["accrued_in_vehicle_seconds"]
        # Strict SUMO uses one-second ticks. Never round a fractional discrepancy away.
        if any(value != int(value) for value in costs.values()) or sum(costs.values()) != total:
            raise ValueError("Per-ID passenger-seconds do not reconcile with the ledger")
        totals.append(int(total))
    groups = {
        "both_complete": a & b,
        "newly_complete": b - a,
        "newly_incomplete": a - b,
        "neither_complete": departed - (a | b),
    }
    contributions = {
        name: sum(int(right[i]) - int(left[i]) for i in ids)
        for name, ids in groups.items()
    }
    delta = totals[1] - totals[0]
    if sum(contributions.values()) != delta:
        raise ValueError("Matched cohort contributions do not sum to the welfare difference")
    for snapshot, total in zip((reference, candidate), totals):
        if snapshot["welfare_seconds_per_passenger"] != total / n:
            raise ValueError("Reported welfare differs from departed passenger-seconds")
    row = {
        "departed_count": n,
        "delta_welfare_seconds_per_passenger": delta / n,
        "delta_completion_pp": 100 * (len(b) - len(a)) / n,
    }
    for name, ids in groups.items():
        row[name] = len(ids)
        row[name + "_delta_seconds_per_passenger"] = contributions[name] / n
    return row


def _worker(job):
    output_dir, scenario, arm, options = job
    result = run_episode(scenario, arm, **options)
    name = f"{result['block']}_d{result['demand']:.2f}_{arm}.json"
    target = output_dir / name
    temporary = target.with_suffix(".json.partial")
    with temporary.open("w") as handle:
        json.dump(result, handle, allow_nan=False, separators=(",", ":"))
    temporary.replace(target)
    print(f"Saved {target}", flush=True)
    # Keep full decision histories on disk, outside the process pool's result queue.
    return result["block"], result["demand"], arm, result["snapshots"]


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        if not rows:  # A single-arm run has no matched pairs.
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_comparisons(output_dir, results):
    cells = {}
    summary, pairs = [], []
    for block, demand, arm, snapshots in results:
        for t, snapshot in snapshots.items():
            cells.setdefault((block, demand, t), {})[arm] = snapshot
    for (block, demand, t), snapshots in sorted(cells.items()):
        key = {"block": block, "demand": demand, "time_seconds": t}
        arms = sorted(snapshots, key=ARMS.index)
        for arm in arms:
            snapshot = snapshots[arm]
            summary.append({
                **key, "arm": arm,
                **{field: snapshot[field] for field in (
                    "registered_count", "departed_count", "completed_count", "unfinished_count",
                    "welfare_seconds_per_passenger", "wait_seconds_per_passenger",
                    "in_vehicle_seconds_per_passenger", "completion_rate",
                    "accrued_wait_seconds", "accrued_in_vehicle_seconds",
                    "capacity_denied_count", "distinct_denied_passengers",
                    "missed_alighting_events", "distinct_missed_alighting_passengers",
                )},
                "departed_trip_count": len(snapshot["departed_trip_ids"]),
                "completed_trip_count": len(snapshot["completed_trip_ids"]),
                **snapshot["fleet_metrics"],
                **snapshot["counts"],
            })
        for first, second in combinations(arms, 2):
            pairs.append({
                **key, "reference": first, "candidate": second,
                **matched_pair(snapshots[first], snapshots[second]),
            })
    _write_csv(output_dir / "summary.csv", summary)
    _write_csv(output_dir / "matched_pairs.csv", pairs)


def _values(tokens, convert):
    return tuple(convert(value) for token in tokens for value in token.split(","))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", nargs="+", default=["9101"],
                        help="SUMO seeds 9101,9102,9103 paired with demand seeds 9201,9202,9203")
    parser.add_argument("--demands", nargs="+", default=["1.00", "1.25"])
    parser.add_argument("--arms", nargs="+", default=CORE_ARMS, help=", ".join(ARMS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--horizon", type=int, help="default 27000, or 28800 with continuation")
    parser.add_argument("--service-v2", action="store_true")
    parser.add_argument("--continuation", action="store_true", help="add tail service and enable v2")
    parser.add_argument("--shock", choices=SHOCK_TYPES, default="none")
    parser.add_argument("--trip-hold-cap", type=float)
    parser.add_argument("--sumo-diagnostics-dir", type=Path)
    parser.add_argument("--custom-table-json", type=Path)
    parser.add_argument("--snapshots", nargs="+", help="e.g. 24000,27000")
    parser.add_argument("--table", choices=FLOORS, default=DEFAULT_TABLE,
                        help=f"A3 floor table (default {DEFAULT_TABLE})")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario-root", type=Path, default=SCENARIOS)
    parser.add_argument("--sumo-root", type=Path)
    args = parser.parse_args(argv)
    if args.horizon is None:
        args.horizon = DRAIN_END if args.continuation else 27000
    try:
        CausalResourceMask(args.trip_hold_cap)
        table = FixedFloorTable.from_json(args.custom_table_json) if args.custom_table_json else args.table
        blocks = _values(args.blocks, int)
        demands = _values(args.demands, float)
        arms = _values(args.arms, str)
        snapshots = _accounting_times(
            args.horizon, _values(args.snapshots, int) if args.snapshots else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    if set(blocks) - BLOCKS.keys() or set(demands) - set(DEMANDS) or set(arms) - set(ARMS):
        parser.error("Choose blocks 9101–9103, demands 0.75/1.00/1.25 and registered arm names")
    if any(len(values) != len(set(values)) for values in (blocks, demands, arms)):
        parser.error("Duplicate grid values are not allowed")
    if args.workers < 1:
        parser.error("Workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for block, demand in product(blocks, demands):
        scenario = generate_scenario(
            block, demand, scenario_root=args.scenario_root, sumo_root=args.sumo_root
        )
        for arm in arms:
            diagnostics = args.sumo_diagnostics_dir
            if diagnostics:
                diagnostics = diagnostics / f"{block}_d{demand:.2f}_{arm}"
            options = dict(block=block, horizon=args.horizon, snapshots=snapshots,
                           table=table, sumo_root=args.sumo_root, service_v2=args.service_v2,
                           continuation=args.continuation, shock=args.shock,
                           trip_hold_cap=args.trip_hold_cap, sumo_diagnostics_dir=diagnostics)
            jobs.append((args.output_dir, scenario, arm, options))
    if args.workers == 1:
        write_comparisons(args.output_dir, map(_worker, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            write_comparisons(args.output_dir, pool.map(_worker, jobs))


if __name__ == "__main__":
    main()
