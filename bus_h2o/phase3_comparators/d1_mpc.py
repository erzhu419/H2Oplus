"""Phase 3 lookahead family. All prices are fixed before development replay."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from statistics import mean

import numpy as np

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c.opponents import make_policy as pilot_policy, mpc_action
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, GRID, menu, own_skip6
from bus_h2o.route_a_control_screen.run_network_b_screen import corridor, sequence_costs

from .protocol_p3 import OFFLINE_P3, make_tape_p3


ARMS = ("L0_MPC_p4", "L_MPC_p4", "L0_MPC_p8", "one_move_MPC_p4", "one_move_MPC_p8",
        "L0_MPC_s5fix", "L_MPC_s5fix", "one_move_MPC_nonzero_cont", "beam_mpc_follower")
PRICES = (0, 0.25, 1, 4, 8, 16, 32)
FAMILIES = ("L0_MPC_matched", "L_MPC_matched", "one_move_MPC")
BEAM_WIDTH = 3


def corridor_s5fix(obs, tracker, published, scale=1.0):
    """Restore the published composition when there is no *downstream* demand.

    At stop 5 both downstream rates in observe() vanish. Passing the composition
    to corridor() also restores rival gap sensing for flexible multi-berth cases.
    """
    if obs["stop_index"] != 5:
        return corridor(obs, tracker, published, scale)
    share = tracker.config.flexible_share
    informed = dict(obs, arrival_rate=share, captive_rate=(1 - share) / 2)
    stage, = corridor(informed, tracker, published, scale)
    rate = tracker.local_rates[0] * scale
    return [replace(stage, captive=rate * (1 - share) / 2, flexible=rate * share)]


def continuation_paths(obs, stages):
    """Roll out a deterministic own-line gap response after each first move."""
    candidates = []
    for first in menu(obs):
        path = [first]
        delay = first
        for index, stage in enumerate(stages[1:], obs["stop_index"] + 1):
            synthetic = dict(stop_index=index, control=True, headway_s=stage.headway,
                             forward_headway=stage.own_front + delay,
                             backward_headway=max(0, stage.own_back - delay))
            path.append(own_skip6(synthetic))
            delay += path[-1]
        candidates.append(path)
    return np.asarray(candidates, dtype=float)


def _follower_response(stages, paths, onboard):
    """Change in the next own bus's two waiting triangles and onboard time.

    This response is additional to the eight scenarios' serial clearance model.
    Propagate earlier holds on *both* buses. Assume the service behind the
    follower remains on the published headway and a nominal equal load.
    """
    shift = np.cumsum(paths, axis=1)
    response = np.zeros(len(paths))
    change = np.zeros(len(paths))
    for i, stage in enumerate(stages):
        before = np.maximum(0, stage.own_back - shift[:, i])
        after = np.maximum(0, before + response)
        back = np.maximum(0, stage.headway - response)
        hold = np.clip(np.ceil((back - after) / 2), 0, 60)
        response += hold
        rate = stage.captive + stage.flexible / 2
        change += (rate * ((after + hold)**2 + (back - hold)**2
                           - before**2 - stage.headway**2) + onboard * hold)
    return change


def beam_action(obs, stages, single, price):
    """Rank full zero-completed paths and keep at most three prefixes per depth."""
    prefixes = [()]
    for depth in range(len(stages)):
        options = menu(obs) if depth == 0 else GRID
        expanded = [prefix + (a,) for prefix in prefixes for a in options]
        paths = np.zeros((len(expanded), len(stages)))
        paths[:, :depth + 1] = expanded
        costs = sequence_costs(stages, paths, obs["onboard"], obs["capacity"], single, price)
        score = costs.mean(axis=1) + _follower_response(stages, paths, obs["onboard"])
        prefixes = [expanded[j] for j in np.argsort(score, kind="stable")[:BEAM_WIDTH]]
    return prefixes[0][0]


def make_policy(arm, tracker, fit=None, donor=None):
    """Bind at reset. The price labels name fixed arms, independent of sweep rank."""
    if arm not in ARMS:
        raise ValueError(f"unknown D1 arm {arm}")
    if arm.endswith(("_p4", "_p8")):
        family, price = arm.rsplit("_p", 1)
        if family != "one_move_MPC":
            family += "_matched"
        return pilot_policy(family, tracker, {"matched": int(price)}, donor=donor)

    live = not arm.startswith("L0_")
    if live and not tracker.cross:
        raise ValueError("live controller requires cross-line observations")
    published = {bus: times.copy() for bus, times in tracker.eta.items()}
    single = tracker.config.berth_capacity == 1
    nominal = tracker.config.through_load
    counts = {line: [] for line in tracker.by_line}
    build = corridor_s5fix if arm.endswith("_s5fix") else corridor

    def choose(obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        source = tracker
        if not live:
            obs = dict(obs, can_use_cross_line=False, competing_eta=None, g_minus=None, g_plus=None)
        elif donor is not None:
            obs, source = donor(obs, tracker)
        history = counts[obs["line"]]
        if obs["premerge"]:
            history.append(obs["onboard"])
        scale = (nominal + sum(history[1:])) / (nominal * len(history)) if nominal and history else 1.
        stages = build(obs, source, published[obs["bus_id"]], scale)
        if arm.endswith("_s5fix"):
            return mpc_action(obs, stages, single, 4)
        if arm == "beam_mpc_follower":
            return beam_action(obs, stages, single, 4)
        candidates = continuation_paths(obs, stages)
        costs = sequence_costs(stages, candidates, obs["onboard"], obs["capacity"], single, 4)
        return int(candidates[costs.mean(axis=1).argmin(), 0])

    return choose


def _sweep_day(pair):
    if pair not in OFFLINE_P3:
        raise ValueError("price search requires a locked OFFLINE allocation")
    tape = make_tape_p3(*pair)
    result = {}
    for family in FAMILIES:
        result[family] = []
        for price in PRICES:
            sim = FastSimulator(tape, forecast_mode="link_one")
            policy = pilot_policy(family, sim.tracker, {"matched": price})
            result[family].append(sim.run(policy)["Y_core"])
    return result


def tune(workers=1):
    """Replicate all 3 × 7 price curves with shared 48-day offline tapes."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        daily = list(pool.map(_sweep_day, OFFLINE_P3))
    costs = {family: [mean(r[family][i] for r in daily) for i in range(len(PRICES))]
             for family in FAMILIES}
    costs["matched"] = [mean(pair) for pair in zip(*(costs[f] for f in FAMILIES[:2]))]
    selected = {k: PRICES[v.index(min(v))] for k, v in costs.items()}
    return dict(days=[day for day, _ in OFFLINE_P3], grid=list(PRICES), costs=costs,
                selected=selected, episodes=len(daily) * len(PRICES) * len(FAMILIES))
