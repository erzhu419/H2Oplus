"""Frozen Pilot 1C paired deviations and independent live SUMO reconciliation."""

import os
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c import diagnostics, native
from bus_h2o.network_b_pilot1c.arch_b import _directions, _snapshot
from bus_h2o.network_b_pilot1c.model import Actor, predict

from .common import ARTIFACTS, load_model, pilot_records, policy
from .protocol_rl import (
    AccountingSimulator, CONTROL_STOPS, FRESH_DEV_BLOCK_1, FRESH_PANEL_A,
    HIGHLIGHTS, SEEDS, make_tape,
)

AUDIT_ARMS = ("ArchA_intercept_L0", "ArchA_intercept_L1", "RL1_hybrid")


def _decisions(log):
    return sum(v["stop_index"] in CONTROL_STOPS for v in log)


def _elapsed(sim):
    return int(sim.bus_seconds + sum(sim.now - t for t in sim.launched.values()))


class _FrozenActor(Actor):
    """Memoize deterministic choices for byte-identical rows on one tape."""

    def __init__(self, tracker, model, live, cache):
        super().__init__(tracker, model, live)
        self.cache = cache

    def choose(self, encoder, obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        row = encoder(obs, self.live)
        key = b"".join(x.tobytes() for x in row)
        direction = obs["line"][-2:]
        if direction not in self.first:
            j, scores = predict(self.model, row)
            self.first[direction] = scores[row[-1]].copy()
            self.cache[key] = int(row[-2][j])
        elif key not in self.cache:
            j, _ = predict(self.model, row, scores_only=True)
            self.cache[key] = int(row[-2][j])
        return self.cache[key]

    def __call__(self, obs):
        return self.choose(self.encoder, obs)


def _suffix(sim, actor, hold, direction, resources):
    """Continue with the original mask and the encoder history at this fork."""
    branch, encoder = _snapshot(sim, actor.encoder)

    branch.apply_hold(hold)
    costs = diagnostics._finish(branch, lambda obs: actor.choose(encoder, obs))
    resources["suffix_vehicle_seconds"] += _elapsed(branch) - _elapsed(sim)
    resources["suffix_decisions"] += _decisions(branch.log[len(sim.log):])
    return tuple(map(float, costs[direction].total[:2]))


def audit_day(arm, seed, day, cell):
    """Apply the Pilot 1C diagnostics._audit_day protocol to either mask.

    Preserve the pilot decision indices, RNG key, cost units and tie handling.
    Return raw observations for diagnostics._summarize, plus separate resource
    charges for the full day, replayed prefix and physical suffixes.
    """
    start = perf_counter()
    cell = tuple(cell)
    if (arm not in AUDIT_ARMS or seed not in SEEDS or cell not in HIGHLIGHTS
            or day not in FRESH_PANEL_A + FRESH_DEV_BLOCK_1):
        raise ValueError("Unassigned paired audit")
    live = arm != "ArchA_intercept_L0"
    model = load_model(arm, seed).eval()
    pilot = next(t for t in pilot_records()["training"] if t["seed"] == seed)
    for saved, expected in zip((model.mu, model.sd), pilot["normalization"]):
        np.testing.assert_array_equal(saved.numpy(), np.asarray(expected, dtype=np.float32))
    tape = make_tape(day, cell)
    base = AccountingSimulator(tape)
    cache = {}
    actor = _FrozenActor(base.tracker, model, live, cache)
    costs = diagnostics._finish(base, actor)
    starts = [
        dict(day=day, cell=cell, direction=d,
             predicted=float(actor.first[d][0] + labels.increments[0, 0]),
             actual=float(labels.total[0]))
        for d, labels in costs.items()
    ]
    start_core = tape.config.warmup_seconds
    end_core = start_core + tape.config.core_window_seconds
    candidates = [i for i, v in enumerate(base.log)
                  if v["stop_index"] in CONTROL_STOPS and start_core <= v["decision_time"] < end_core]
    n = diagnostics.FORKS_PER_CELL
    if len(candidates) < n:
        raise AssertionError("Insufficient distinct core decisions")
    indices = {candidates[i] for i in np.linspace(0, len(candidates) - 1, n, dtype=int)}
    rng = Random(f"pilot1c-forks-{day}-{cell}")
    # The two directions have disjoint stops and passengers. Use the pilot's
    # checked split after drawing all shocks, keeping both lines in each fork.
    # Traverse the joint log in order to retain the original RNG sequence.
    replays = {d: AccountingSimulator(part) for d, part in _directions(tape)}
    actors = {d: _FrozenActor(sim.tracker, model, live, cache) for d, sim in replays.items()}
    resources = dict(base_vehicle_seconds=_elapsed(base), base_decisions=_decisions(base.log),
                     suffix_vehicle_seconds=0, suffix_decisions=0)
    rows = []
    for i, visit in enumerate(base.log):
        direction = visit["line"][-2:]
        replay, actor = replays[direction], actors[direction]
        obs = replay.next_decision()
        command = actor(obs)
        if (visit["bus_id"], visit["decision_time"], visit["hold"]) != (
                obs["bus_id"], obs["time"], command):
            raise AssertionError("Frozen-policy prefix drift")
        if i in indices:
            labels = costs[direction]
            encoded = actor.encoder(obs, live)
            _, delta = predict(model, encoded, scores_only=True)
            actions, ref = encoded[-2:]
            if np.any(delta[ref] != 0):
                raise AssertionError("Nonzero reference-action difference")
            alt = rng.choice([k for k, a in enumerate(actions) if a >= 0 and k != ref])
            a, r = int(actions[alt]), int(actions[ref])
            predicted = float(model.sd_A[0]) * float(delta[alt, 0])
            ya, ba = _suffix(replay, actor, a, direction, resources)
            yr, br = _suffix(replay, actor, r, direction, resources)
            if command in (a, r):
                matched = (ya, ba) if command == a else (yr, br)
                if np.max(np.abs(labels.total[:2] - matched)) >= 1e-9:
                    raise AssertionError("Matched suffix differs from base")
            # Round physical seconds before differencing to preserve closed
            # +/-0.05 ties under both the core and stationary definitions.
            core, bg = labels.n_core, labels.n_bg
            dc = round(ya * core) - round(yr * core)
            db = round(ba * bg) - round(br * bg)
            actual = dc / core
            rows.append(dict(day=day, cell=cell, direction=direction, time=obs["time"],
                             stop=obs["stop_index"], a=a, r=r, predicted=predicted,
                             actual=actual, y_a=ya, y_r=yr,
                             regret=max(0., actual if predicted < 0 else -actual),
                             n_core=core, n_bg=bg, bg_ratio=bg / core,
                             bg_a=ba, bg_r=br, delta_bg=db / bg if bg else 0.,
                             actual_stationary=(dc + db) / core))
            if len(rows) == n:
                break
        replay.apply_hold(command)
    if len(rows) != n:
        raise AssertionError("Incomplete paired audit")
    resources.update(prefix_vehicle_seconds=sum(_elapsed(s) for s in replays.values()),
                     prefix_decisions=sum(_decisions(s.log) for s in replays.values()),
                     wall_s=perf_counter() - start)
    for key in ("decisions", "vehicle_seconds"):
        resources[key] = sum(resources[f"{part}_{key}"] for part in ("base", "prefix", "suffix"))
    return starts, rows, resources


def exact_parity(record):
    """Recheck recorded evidence without trusting a cached pass flag."""
    checks = (*native.CHECKS, "fast_premature_departures", "different_metrics",
              "different_visits", "different_passengers", "delta_Y_core")
    return (record["seed"] == 42 and record["version"] == "SUMO 1.25.0"
            and record["libsumo_as_traci"] == "1" and record["forecast"] == "link_one"
            and not any(record[key] for key in checks)
            and record["fast"] == record["sumo"]
            and record["Y_core"] == record["fast"]["Y_core"]
            and record["manifest_sha256"] == record["fast"]["manifest_sha256"]
            and record["fast_passenger_sha256"] == record["sumo_passenger_sha256"]
            and record["stop_visits"] == record["expected_visits"]
            and record["passenger_ids_reconciled"] == record["expected_passengers"]
            and record["vehicle_seconds"] == record["fast_vehicle_seconds"]
            and record["decisions"] == record["fast_decisions"])


def parity(arm, day, cell):
    """Recompute both event streams and reconcile every visit and passenger."""
    start = perf_counter()
    cell = tuple(cell)
    if day not in FRESH_DEV_BLOCK_1[:2] or cell not in HIGHLIGHTS:
        raise ValueError("Unassigned native transfer")
    model = load_model(arm, 42).eval()
    tape = make_tape(day, cell)

    def bind(tracker):
        return policy(model, tracker, live=arm != "ArchA_intercept_L0")

    sim = FastSimulator(tape, forecast_mode="link_one")
    fast = sim.run(bind(sim.tracker))
    # The runner imports libsumo lazily, after configuring the worker.
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="native-", dir=ARTIFACTS) as directory:
        live = run_sumo_episode(tape, None, directory, forecast_mode="link_one",
                                policy_factory=bind, include_passenger_ledger=True)
    fv, nv = native._visits(fast), native._visits(live)
    fp = native._ledger(tape, (sim.boarded, sim.alighted, sim.denials), sim.carrier)
    npax = native._ledger(tape, live["passenger_ledger"], live["passenger_carrier"])
    fields = sorted((fast.keys() & live.keys()) - {"log", "terminal_log"})
    record = dict(
        arm=arm, seed=42, day=day, cell=cell, manifest_sha256=tape.sha256,
        forecast="link_one", version=live["version"], stop_visits=len(nv),
        libsumo_as_traci=os.environ["LIBSUMO_AS_TRACI"],
        expected_visits=sum(len(t.stops) for t in tape.trips),
        expected_passengers=len(tape.passengers),
        Y_core=live["Y_core"], delta_Y_core=live["Y_core"] - fast["Y_core"],
        fast={k: fast[k] for k in fields}, sumo={k: live[k] for k in fields},
        passenger_ids_reconciled=live["passenger_ids_reconciled"],
        premature_departures=native._premature(nv), fast_premature_departures=native._premature(fv),
        missed_alightings=live["missed_alightings"], teleports=live["teleports"],
        warnings=live["warnings"], different_metrics=[k for k in fields if live[k] != fast[k]],
        different_visits=sum(fv.get(k) != nv.get(k) for k in fv.keys() | nv.keys()),
        different_passengers=sum(a != b for a, b in zip(fp, npax)) + abs(len(fp) - len(npax)),
        fast_passenger_sha256=native._digest(fp), sumo_passenger_sha256=native._digest(npax),
        vehicle_seconds=round(live["bus_hours"] * 3600), decisions=_decisions(live["log"]),
        fast_vehicle_seconds=_elapsed(sim), fast_decisions=_decisions(fast["log"]),
        wall_s=perf_counter() - start,
    )
    record["exact"] = exact_parity(record)
    return record
