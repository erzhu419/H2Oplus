"""Train and freeze nominal Route A comparators before any evaluation reset.

Pass a selected plan's launches to published_timetable (fast simulator) or
timetable_launches (private SUMO scenario). Both operations and targets change.
A fixed overlay is executed as max(uncompressed headway baseline, floor).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from types import MappingProxyType

from .causal_prior import NOMINAL_SEEDS, PACKAGE, PRIOR_PATH, _digest, load_prior
from .continuation import CORE_END, DRAIN_END, MIN_TAIL_GAP, fast_accounting, frozen_tail_launches
from .continuation import published_lines as _published
from .fixed_table import FixedFloorTable, _manifest, causal_60_active
from .fleet_blocks import CausalResourceMask


OFFSETS = (-150, 0, 75, 150, 225, 300)
PROFILES = ((30,), (60,), (30, 30, 15), (60, 30, 0), (60, 60, 30))


@dataclass(frozen=True)
class PublishedTimetable:
    """Immutable rows of line, trip ID, launch and adjacent published gaps."""

    rows: tuple
    _provenance_json: str

    @property
    def launches(self):
        return MappingProxyType({bus: t for _, bus, t, _, _ in self.rows})

    @property
    def target_headways(self):
        return MappingProxyType({bus: (f, b) for _, bus, _, f, b in self.rows})

    @property
    def sha256(self):
        # The identical schedule gets the same ID in fitting and execution.
        return _digest(dict(self.launches))

    @property
    def provenance(self):
        return json.loads(self._provenance_json)


def _gaps(times):
    return [b - a for a, b in zip(times, times[1:])]


class _InvalidGap(ValueError):
    pass


def redesign_timetable(offset_s=0, *, line_offsets=None, min_gap_s=120, max_gap_s=1800):
    """Shift core slots, tapering the final slot before the fixed tail if needed."""
    lines = _published()
    tail = frozen_tail_launches()
    overrides = dict(line_offsets or {})
    if overrides.keys() - lines.keys() or not 0 < min_gap_s <= max_gap_s < math.inf:
        raise ValueError("invalid line offsets or gap bounds")
    rows, tapered = [], {}
    offsets = {line: float(overrides.get(line, offset_s)) for line in lines}
    for line, trips in lines.items():
        offset = offsets[line]
        if not offset.is_integer():
            raise ValueError("published offsets must be finite whole seconds")
        shifted = [t + offset if 3600 <= t < CORE_END else t for t, _ in trips]
        latest = tail[f"{line}_{len(trips) + 1}"] - max(MIN_TAIL_GAP, math.ceil(min_gap_s))
        if shifted[-1] > latest:
            shifted[-1] = tapered[trips[-1][1]] = latest
        gaps = _gaps(shifted)
        if not all(min_gap_s <= gap <= max_gap_s for gap in gaps):
            raise _InvalidGap(f"invalid redesigned gap on {line}")
        default = median(gaps)
        rows.extend((line, bus, t, fwd, bwd)
                    for (_, bus), t, fwd, bwd in zip(
                        trips, shifted, [default] + gaps, gaps + [default]))
    metadata = dict(mode="redesigned_published_timetable", line_offsets=offsets,
                    tapered_launches=tapered,
                    min_gap_s=min_gap_s, max_gap_s=max_gap_s)
    return PublishedTimetable(tuple(rows), json.dumps(metadata, sort_keys=True))


def _seeds(training_seeds):
    seeds = tuple(sorted(training_seeds))
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(not isinstance(s, int) or s not in NOMINAL_SEEDS for s in seeds)):
        raise ValueError("expected distinct, nominal training seeds 1201 through 1210")
    return seeds


def _provenance(seeds, continuation, max_trip_hold_s):
    manifests = {str(s): sha256((_manifest(s)[0] / "manifest.json").read_bytes()).hexdigest()
                 for s in seeds}
    path = _calibration_path()
    calibrated = {name: sha256((path / name).read_bytes()).hexdigest() for name in (
        "simulator_journeys_v1.json", "observation_speed_profiles_v7_v1.npz",
        "segment_runtime_calibration_v7_v4.json")}
    metadata = dict(training_seeds=seeds, route_a_service_v2=True, demand_scale=1.0,
                    continuation=continuation, max_trip_hold_s=max_trip_hold_s,
                    manifest_sha256=manifests, calibration_sha256=calibrated,
                    prior_sha256=load_prior(continuation=continuation).sha256)
    if continuation:
        metadata.update(tail_launches_sha256=_digest(dict(frozen_tail_launches())),
                        continuation_controller="h_H")
    return metadata


def _training_scenario(seed):
    """Use the exact nominal passenger files pinned by the training prior."""
    folder, manifest = _manifest(seed)
    expected = json.loads(PRIOR_PATH.read_bytes())["provenance"]["source_sha256"]
    root = folder if (folder / "passengers_direct.rou.xml").is_file() else Path(
        manifest["passenger_routes"][0]).parent
    if (root / "manifest.json").read_bytes() != (folder / "manifest.json").read_bytes():
        raise ValueError(f"unexpected training manifest for seed {seed}")
    for name in ("passengers_direct.rou.xml", "passengers_transfer.rou.xml"):
        if sha256((root / name).read_bytes()).hexdigest() != expected[f"{folder.name}/{name}"]:
            raise ValueError(f"training passenger file changed for seed {seed}")
    return root


def _calibration_path():
    for root in PACKAGE.parents:
        path = root / "bus_h2o" / "calibrated_env"
        if (path / "observation_speed_profiles_v7_v1.npz").is_file():
            return path
    raise FileNotFoundError("missing v7 fast simulator calibration")


def _rollout(seed, timetable, table, continuation, max_trip_hold_s, *, diagnostic_replay=False):
    """Run one fresh nominal v2 day. A missing table selects closed-loop A2."""
    import numpy as np
    from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
    from bus_h2o.route_a_sim.pilot_1a_fast_counterpart import _event
    from .pilot_1a_runner import choose_hold, common_continuation_event

    path = _calibration_path()
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        horizon = DRAIN_END if continuation else 24000
        env = AllLinesSimEnv(
            str(path), observation_schema="v7", episode_seconds=horizon,
            network_xml=str(path.parent / "network_data/a_sorted_busline_edge.xml"),
            demand_scale=1.0, demand_seed=seed, observation_speed_seed=seed,
            scenario_dir=_training_scenario(seed),
            route_a_service_v2=True, continuation=continuation,
            published_timetable=timetable.launches,
            resource_mask=CausalResourceMask(max_trip_hold_s),
        )
        env.reset()
        activated, trace = set(), []
        arm = "A2_causal_h_H_60" if table is None else "A3_fixed_table_F_h_H"
        while not env.done:
            actions = {}
            for (line, bus), obs in env.state.items():
                if not obs:
                    continue
                event = _event(env.line_map[line], bus, obs[-1])
                meta = event.metadata
                hold = choose_hold(arm, event, table=table, continuation=continuation,
                                   diagnostic_replay=diagnostic_replay)
                if table is None:
                    key = (line, int(meta["trip_idx"]), event.stop_idx)
                    # A baseline of 60 alone is not an A2 activation.
                    common = continuation and not diagnostic_replay and common_continuation_event(event)
                    if not common and causal_60_active(
                            event.sim_time, event.forward_bus_present, event.backward_bus_present,
                            meta["causal_lambda"], event.onboard_passengers, event.bus_capacity):
                        activated.add(key)
                    trace.append((*key, event.sim_time, meta["b_x"], hold))
                actions[line, bus] = hold
            env.step_to_event(actions)
        ledger = env.passenger_time_snapshot
        summary = env.last_episode_journey_summary
        n = summary["departed_journeys"]
        expected = set(timetable.launches)
        if continuation:
            expected.update(frozen_tail_launches())
        if (ledger.time_seconds != horizon or n != summary["generated_journeys"] or not n
                or summary["journey_state_balance_error"]
                or expected != env.departed_trip_times.keys()
                or expected != env.completed_trip_times.keys()
                or any(b.missed_alightings for line in env.line_map.values() for b in line.bus_all)):
            raise RuntimeError(f"invalid training rollout on seed {seed}")
        if continuation:
            accounting = fast_accounting(env)
            score = accounting["core"]["Y"]
        else:
            score = (2 * ledger.accrued_wait_seconds + ledger.accrued_in_vehicle_seconds) / n
        mask = env.resource_mask
        increments = [math.ceil(r["projected_hold"]) - math.ceil(r["feasible_baseline"])
                      for r in mask.log]
        audit = dict(trace_sha256=_digest(trace), decisions=len(mask.log),
                     projection_count=mask.projection_count, activations=len(activated),
                     incremental_overrides=sum(s > 0 for s in increments),
                     additional_hold_seconds=sum(increments))
        if continuation:
            audit.update(fleet_blocks=accounting["fleet_blocks"], diagnostic_replay=diagnostic_replay)
        return score, activated, audit
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def fit_closed_loop_floor(training_seeds=NOMINAL_SEEDS, *, timetable=None,
                          continuation=False, max_trip_hold_s=None):
    """Fit F_closed with one A2 activation vote per key per nominal block.

    Reproduce the original at-least-half rule. Missing opportunities count as
    nonactivations and a tie qualifies.
    """
    seeds = _seeds(training_seeds)
    plan = timetable or redesign_timetable()
    votes, audits = Counter(), {}
    for seed in seeds:
        _, active, audits[str(seed)] = _rollout(seed, plan, None, continuation, max_trip_hold_s)
        votes.update(active)
    provenance = _provenance(seeds, continuation, max_trip_hold_s)
    provenance.update(method="A2_causal_h_H_60_closed_loop", timetable_sha256=plan.sha256,
                      nominal_seeds=seeds,
                      threshold="2 * activated_blocks >= all_blocks", training_runs=audits,
                      votes=[[*key, count] for key, count in sorted(votes.items())])
    return FixedFloorTable({k: 60 for k, count in votes.items() if 2 * count >= len(seeds)},
                           provenance)


def _select(candidates, seeds, continuation, max_trip_hold_s):
    """Minimize equal-seed mean core 2W + V. Ties retain the first candidate."""
    best = None
    scores = []
    for name, plan, table in candidates:
        values = [_rollout(s, plan, table, continuation, max_trip_hold_s)[0] for s in seeds]
        if not all(map(math.isfinite, values)):
            raise ValueError("invalid training welfare")
        scores.append(dict(candidate=name, per_seed=values))
        if best is None or mean(values) < best[0]:
            best = mean(values), name, plan, table
    if best is None:
        raise ValueError("no feasible training candidate")
    metadata = _provenance(seeds, continuation, max_trip_hold_s)
    metadata.update(selected=best[1], objective="mean core 2W + V", scores=scores)
    return best[2], best[3], metadata


def fit_timetable_s_star(training_seeds=NOMINAL_SEEDS, *, offsets=OFFSETS,
                         frequency_group_offsets=None, min_gap_s=120, max_gap_s=1800,
                         continuation=False, max_trip_hold_s=None):
    """Select a published plan under A1. Group offsets are (frequent, infrequent).

    The default grid crosses both offsets, including all six uniform shifts.
    Frequency is fixed from the original median gap before any retiming.
    """
    seeds = _seeds(training_seeds)
    offsets = tuple(offsets)
    groups = {line: int(median(_gaps([t for t, _ in trips])) > 480)
              for line, trips in _published().items()}
    pairs = product(offsets, repeat=2) if frequency_group_offsets is None else frequency_group_offsets
    candidates = []
    zero = FixedFloorTable({})
    for pair in dict.fromkeys([(o, o) for o in offsets] + [tuple(p) for p in pairs]):
        if len(pair) != 2:
            raise ValueError("each frequency group candidate needs two offsets")
        try:
            plan = redesign_timetable(line_offsets={l: pair[g] for l, g in groups.items()},
                                      min_gap_s=min_gap_s, max_gap_s=max_gap_s)
        except _InvalidGap:
            continue
        candidates.append((pair, plan, zero))
    selected, _, metadata = _select(candidates, seeds, continuation, max_trip_hold_s)
    metadata.update(selected.provenance, frequency_cutoff_s=480)
    return replace(selected, _provenance_json=json.dumps(metadata, sort_keys=True))


def fit_low_dim_overlay(training_seeds=NOMINAL_SEEDS, *, timetable=None, closed_floor=None,
                        profiles=PROFILES, continuation=False, max_trip_hold_s=None):
    """Select P_s from zero, the matching plan's vote and early-stop profiles."""
    seeds = _seeds(training_seeds)
    plan = timetable or redesign_timetable()
    if closed_floor is None:
        closed_floor = fit_closed_loop_floor(
            seeds, timetable=plan, continuation=continuation, max_trip_hold_s=max_trip_hold_s)
    origin = closed_floor.provenance
    vote_seeds = _seeds(origin.get("training_seeds", ()))
    if (not set(vote_seeds) <= set(seeds)
            or _seeds(origin.get("nominal_seeds", vote_seeds)) != vote_seeds):
        raise ValueError("closed floor nominal seeds must be a subset of the overlay training seeds")
    required = _provenance(vote_seeds, continuation, max_trip_hold_s)
    if (origin.get("timetable_sha256") != plan.sha256
            or origin.get("method") != "A2_causal_h_H_60_closed_loop"
            or any(origin.get(k) != v for k, v in required.items() if k != "training_seeds")):
        raise ValueError("vote must match the training blocks, plan and operating regime")
    candidates = [("zero", plan, FixedFloorTable({})), ("vote", plan, closed_floor)]
    for profile in profiles:
        cells = {}
        indices = Counter()
        for line, _, t, _, _ in plan.rows:
            if 3600 <= t < 18000:
                for stop, hold in enumerate(profile):
                    cells[line, indices[line], stop] = hold
            indices[line] += 1
        candidates.append((tuple(profile), plan, FixedFloorTable(cells)))
    _, selected, metadata = _select(candidates, seeds, continuation, max_trip_hold_s)
    metadata.update(method="low_dim_overlay", timetable_sha256=plan.sha256,
                    vote_sha256=closed_floor.sha256, table_sha256=closed_floor.sha256,
                    nominal_seeds=vote_seeds)
    return FixedFloorTable(selected, metadata)
