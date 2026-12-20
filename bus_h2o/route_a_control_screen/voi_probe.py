"""Local, paired information probes, in seconds per core passenger per intervention.

Every prefix is reached under the same frozen planned rule. A sampled decision
is the first eligible visit after a prespecified time in its stratum. The
sampling population puts equal mass on the four strata within each day. The
joint experiment uses the early prefix again, with a precommitted second
command at the same trip's immediately following stop. Missing that decision
means no second override. No counterfactual outcomes enter prefix selection.
"""

from __future__ import annotations

from collections import Counter
import gc
from hashlib import sha256
from math import ceil, fsum
import pickle
import random

import numpy as np


def _copy_graph(state):
    """Copy a local cyclic graph with alias preservation, including sensor FIFOs.

    Both RNGs and all pending decisions remain part of the inherited v2
    clone_state/restore_state protocol. No serialized data crosses a trust
    boundary. Fall back to the stock cycle-breaking copy for long chains.
    """
    try:
        return pickle.loads(pickle.dumps(state, protocol=5))
    except (RecursionError, pickle.PicklingError, TypeError):
        from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
        return AllLinesSimEnv._copy_simulation(state)


def _stratum(env, key, bus, selected, thresholds):
    t = env.clock
    j = bus.last_station.station_id
    line = key[0]
    early, shock, shared, middle = thresholds
    if "early" not in selected and j <= 1 and t >= early:
        return "early"
    if "shock_window" not in selected and shock <= t < shock + 450:
        return "shock_window"
    compatible = env.sensors.alternatives[line, j]
    if "shared" not in selected and t >= shared and compatible:
        # Prefer a capacity-constrained visit. Relax only at fixed clock
        # thresholds on light days and report that relaxation explicitly.
        fraction = len(bus.passengers) / bus.capacity
        if fraction >= .8 or (t >= 13500 and fraction >= .5) or t >= 16200:
            return "shared"
    if ("middle" not in selected and t >= middle and not compatible
            and 4 <= j < len(env.sensors.stop_ids[line]) - 3):
        return "middle"
    return None


def _thresholds(cell):
    seed, _, shock = cell
    rng = random.Random(seed + 70000)
    start = {"none": 6900, "pulse_early": 6300, "pulse_late": 7500,
             "speed_drop_primary": 8400}[shock]
    return (rng.randrange(3600, 6000), start + rng.randrange(150),
            rng.randrange(6700, 9500), rng.randrange(10800, 14400))


def _signature(env):
    """Compare the entire resource trace, physical trip times and leg ledgers."""
    digest = sha256()
    for record in env.resource_mask.log:
        digest.update(repr(record).encode())
    digest.update(repr(env.completed_trip_times).encode())
    for line in env.line_map.values():
        for passenger in line.last_episode_passengers:
            digest.update(repr((passenger.journey_id, passenger.boarding_time,
                                passenger.arrive_time)).encode())
    return digest.hexdigest()


def _suffix(env, table, key, stop, action, second):
    from .run_changsha_screen import P, base, planned, score

    commands = planned(env, P, table)
    if action is not None:
        commands[key] = action
    env.advance(commands)
    realized = None
    while not env.done:
        commands = planned(env, P, table)
        if second is not None and key in env.state:
            bus = env.state[key]
            if bus.last_station.station_id == stop + 1 and env.clock < 18000:
                realized = ceil(base(bus)) if second == "b" else second
                mask = env.resource_mask
                if mask.max_trip_hold_s is not None:
                    trip = f"{key[0]}_{bus.trip_id + 1}"
                    realized = min(realized, int(mask.max_trip_hold_s - mask.spent[trip]))
                commands[key] = realized
            # Never move the intervention to a later stop.
            second = None
        env.advance(commands)
    return score(env, False), realized


def _probe(env, key, table, cell, stratum):
    from .run_changsha_screen import base

    bus = env.state[key]
    trip, stop = int(bus.trip_id), int(bus.last_station.station_id)
    visit = (key[0], trip, stop)
    z = env.sensors.from_headway(env, *visit, env.clock, base(bus), table.get(visit, 0.))
    x = env.sensors.live(env, key, z)
    # Fixed physical scales, with no normalization estimated on held-out days.
    observed = dict(seed=cell[0], demand=cell[1], shock=cell[2], stratum=stratum,
                    visit=[*visit, int(env.clock)], weight=1.,
                    z=[1., trip / 30., stop / 20., z.now / 18000., z.launch / 18000.,
                       z.headway / 600., z.b / 60., z.p / 60., z.floor_active],
                    x=[x.x1, x.x2 / 2., x.x3])
    # Reuse the uninterrupted planned trajectory as the reference for every
    # fork. A dedicated no-op suffix below checks exact replay after restore.
    snapshot = env.clone_state()
    rows = []
    for kind in (("single", "joint") if stratum == "early" else ("single",)):
        actions = {"ref": z.p_tick}
        second_ticks, outcomes = {}, {}
        for name, tick in (("zero", 0), ("high", z.project(60)), ("b", z.b_tick)):
            if tick in actions.values() and (kind == "single" or name == "b"):
                continue
            actions[name] = tick
            second = None if kind == "single" else ("b" if name == "b" else tick)
            outcome, second_ticks[name] = _suffix(env, table, key, stop, tick, second)
            outcomes[name] = outcome
            env.restore_state(snapshot)
            gc.collect()
        rows.append(dict(observed, kind=kind, actions=actions, second=second_ticks,
                         outcomes=outcomes))
    replay = None
    if stratum == "middle":
        outcome, _ = _suffix(env, table, key, stop, None, None)
        replay = outcome, _signature(env)
        env.restore_state(snapshot)
    return rows, replay


def probe_job(job):
    """Collect four singles and one consecutive-stop pair on one exogenous day."""
    from .run_changsha_screen import start

    cell, plan, table, cap = job
    env = start(cell, plan, cap, True, True)
    env._copy_simulation = _copy_graph
    try:
        return _paired_day(env, cell, table)
    finally:
        # Do not change the cached engine used for other policy rollouts.
        env.__dict__.pop("_copy_simulation", None)
        gc.collect()


def _paired_day(env, cell, table):
    from .run_changsha_screen import P, planned, score

    thresholds = _thresholds(cell)
    selected, rows, noop = set(), [], None
    while not env.done:
        if len(selected) < 4 and env.clock < 18000:
            for key, bus in env.state.items():
                name = _stratum(env, key, bus, selected, thresholds)
                if name is not None:
                    sampled, replay = _probe(env, key, table, cell, name)
                    selected.add(name)
                    rows.extend(sampled)
                    if replay:
                        noop = replay
                    break
        env.advance(planned(env, P, table))
    if len(selected) != 4:
        raise RuntimeError(f"missing prefix for {cell}, observed {sorted(selected)}")
    reference = score(env, False)
    if noop != (reference, _signature(env)):
        raise RuntimeError(f"planned suffix replay diverged after restore for {cell}")
    for row in rows:
        outcomes = row.pop("outcomes")
        for output, field in (("D", "Y"), ("R24_pp", "R24"), ("hours", "hours")):
            row[output] = {"ref": 0., **{a: float(outcome[field] - reference[field])
                                         for a, outcome in outcomes.items()}}
    return rows


def block_folds(rows):
    """Four deterministic whole-day folds. All siblings follow their seed."""
    seeds = sorted({r["seed"] for r in rows})
    if len(seeds) < 2:
        raise ValueError("cross-fitting requires independent day blocks")
    for i in range(min(len(seeds), 4)):
        test = set(seeds[i::4])
        yield ([r for r in rows if r["seed"] not in test],
               [r for r in rows if r["seed"] in test])


def _features(row, live):
    return np.asarray(row["z"] + (row["x"] if live else []), dtype=float)


def _ridge(train, live):
    """Ridge conditional differences per override, with the reference fixed at 0."""
    coefficients = {}
    for name in ("zero", "high", "b"):
        rows = [r for r in train if name in r["D"]]
        if rows:
            design = np.stack([_features(r, live) for r in rows])
            cost = np.array([r["D"][name] for r in rows])
            weights = np.array([r["weight"] for r in rows])
            weighted = design.T * weights
            coefficients[name] = np.linalg.solve(weighted @ design + np.eye(design.shape[1]),
                                                  weighted @ cost)
    return coefficients


def _choose(row, coefficients, live):
    features = _features(row, live)
    # The common menu is observed before choosing. The realized second
    # trigger, day labels and all realized fork costs remain hidden.
    action, best = "ref", 0.
    for name in row["actions"]:
        if name in coefficients:
            predicted = float(features @ coefficients[name])
            if predicted < best:
                action, best = name, predicted
    return action


def _evaluate(train, test):
    if not train or {r["seed"] for r in train} & {r["seed"] for r in test}:
        raise ValueError("training and evaluation blocks must be disjoint")
    restricted, live = _ridge(train, False), _ridge(train, True)
    results = []
    for row in test:
        a0 = _choose(row, restricted, False)
        a1 = _choose(row, live, True)
        costs = row["D"]
        results.append(dict(seed=row["seed"], weight=row["weight"], a0=a0, a1=a1,
                            V_fitted=costs[a0] - costs[a1],
                            clairvoyant_ceiling=costs[a0] - min(costs.values()),
                            D_restricted=costs[a0], D_live=costs[a1],
                            R24_pp_live_minus_restricted=row["R24_pp"][a1] - row["R24_pp"][a0],
                            hours_live_minus_restricted=row["hours"][a1] - row["hours"][a0]))
    return results


def _summary(rows):
    if not rows:
        return None
    total = fsum(row["weight"] for row in rows)
    values = {key: fsum(r["weight"] * r[key] for r in rows) / total for key in (
        "V_fitted", "clairvoyant_ceiling", "D_restricted", "D_live",
        "R24_pp_live_minus_restricted", "hours_live_minus_restricted")}
    return dict(values, n=len(rows), days=sorted({r["seed"] for r in rows}),
                changed=sum(r["a0"] != r["a1"] for r in rows),
                restricted_actions=dict(Counter(r["a0"] for r in rows)),
                live_actions=dict(Counter(r["a1"] for r in rows)))


def _panels(rows, groups):
    return {name: _summary([r for r in rows if r["seed"] in seeds])
            for name, seeds in groups.items()}


def analyze(rows, external=()):
    """Cross-fit the 12 discovery blocks and transfer frozen rules to dev panels."""
    rows, external = list(rows), list(external)
    if {r["seed"] for r in rows} & {r["seed"] for r in external}:
        raise ValueError("external evaluation reuses a fitting block")
    folds = list(block_folds(rows))
    output = dict(
        units="s/core passenger per intervention, never multiplied by visit count",
        model="Per-override ridge (L2=1) on fixed-scale inputs, ties at planned reference",
        design="The cyclic design makes the four day folds leave one shock out. "
               "Leave-one-day-out sensitivity retains the other days of the same shock.",
        ceiling="Clairvoyant realized best alternative versus fitted restricted, not deployable",
        weighting="Equal prefix mass within each experiment and balanced day panel",
        replay_check="No-op restored suffix must match resource commands, trip and leg times, and welfare",
        folds=[dict(train=sorted({r["seed"] for r in train}),
                    test=sorted({r["seed"] for r in test})) for train, test in folds],
        shared_below_80pct=sum(r["stratum"] == "shared" and r["x"][0] > .2 for r in rows),
        missing_second=sum(t is None for r in rows if r["kind"] == "joint"
                           for t in r["second"].values()))
    for kind in ("single", "joint"):
        training = [r for r in rows if r["kind"] == kind]
        if not training:
            continue
        external_test = [r for r in external if r["kind"] == kind]
        predictions = []
        for train, test in folds:
            predictions.extend(_evaluate([r for r in train if r["kind"] == kind],
                                         [r for r in test if r["kind"] == kind]))
        transfer = _evaluate(training, external_test) if external_test else []
        loo = []
        for day in sorted({r["seed"] for r in training}):
            loo.extend(_evaluate([r for r in training if r["seed"] != day],
                                 [r for r in training if r["seed"] == day]))
        output[kind] = dict(_summary(predictions),
                            leave_one_day_out=_summary(loo),
                            panels=_panels(predictions, {"A": range(9851, 9857),
                                                         "B": range(9857, 9863)}),
                            external=_panels(transfer, {"A": range(9921, 9924),
                                                        "B": range(9931, 9934)}),
                            external_pooled=_summary(transfer))
    return output
