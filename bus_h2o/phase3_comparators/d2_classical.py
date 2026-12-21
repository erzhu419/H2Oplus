"""Classical holding adaptations on the common Network B service clock. See D2.md."""

from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, project

from .protocol_p3 import OFFLINE_P3, make_tape_p3


# The same OFFLINE optimum is used with and without menu projection.
GRIDS = {
    "Daganzo_2009": (.1, .3, .5, .7, .9),
    "Bartholdi_Eisenstein_2012": (.01, .025, .05, .1, .5),
    "Laskaris_2018_merge": (1., 2., 4., 8.),
    "Laskaris_2021_diverge": (0., .25, .5, .75, 1.),
    "Heterogeneous_2025": ((.25, .125, .125, .0625), (.5, .25, .125, .0625),
                           (.75, .5, .25, .125), (1., .75, .5, .25),
                           (.25, .5, .75, 1.), (.25, 1., .5, .25)),
}
PRIMARY = tuple(GRIDS)
CONTINUOUS = tuple(name + "_continuous" for name in PRIMARY)
ARMS = PRIMARY + CONTINUOUS


def _forecast(tracker, obs, target, *, joint):
    """Bracket a projected service completion with departures known or forecast now."""
    now, line, bus = obs["time"], obs["line"], obs["bus_id"]
    ref = now + sum(tracker.config.travel_s(j) + tracker.dwell[j]
                    for j in range(obs["stop_index"] + 1, target + 1))
    rival = ("B" if line[0] == "A" else "A") + line[1:]
    front, back = None, None
    for route in ((line, rival) if joint else (line,)):
        last = tracker.last.get((route, target))
        if last is not None and (front is None or ref - last < front):
            front = ref - last
        for vehicle in tracker.by_line[route]:
            eta = tracker.eta[vehicle].get(target)
            if vehicle == bus or eta is None:
                continue
            offset = max(now, eta) - ref
            if offset < 0:
                if front is None or -offset < front:
                    front = -offset
            elif back is None or offset < back:
                back = offset
    period = obs["headway_s"] / (2 if joint else 1)
    return (period if front is None else front, period if back is None else back)


def _gaps(obs, *, joint):
    keys = ("g_minus", "g_plus") if joint else ("forward_headway", "backward_headway")
    period = obs["headway_s"] / (2 if joint else 1)
    return tuple(period if obs[key] is None else obs[key] for key in keys)


def _rates(tracker, stop):
    # Include the current stop, including at stop 5. The stage observations
    # themselves only report strictly downstream demand on the trunk.
    total = sum(tracker.local_rates[max(0, stop - 3):])
    share = tracker.config.flexible_share
    return total * (1 - share) / 2, total * share


def _balance(gaps):
    return (gaps[1] - gaps[0]) / 2


def _daganzo(obs, tracker, alpha):
    i = obs["stop_index"]
    beta = 2.5 * tracker.local_rates[i - 3] / 2 if i >= 3 else 0.
    return (alpha + beta) * (obs["headway_s"] - _gaps(obs, joint=False)[0])


def _bartholdi(obs, tracker, alpha):
    back = obs["backward_headway"]
    return 0. if back is None else alpha * back


def _merge(obs, tracker, beta):
    stop = obs["stop_index"]
    captive, flexible = _rates(tracker, stop)
    if stop == 2:
        total = captive + flexible / 2
        if not total:
            return 0.
        own = _balance(_gaps(obs, joint=False))
        joint = _balance(_forecast(tracker, obs, 3, joint=True))
        # One stop to the merge. The position bonus is entirely on the trunk.
        balance = (captive * own + flexible / 2 * joint) / total + joint
    else:
        total = 2 * captive + flexible
        if not total:
            return 0.
        balance = _balance(_gaps(obs, joint=True))
    return balance - obs["onboard"] / (2 * beta * total)


def _diverge(obs, tracker, alpha):
    stop = obs["stop_index"]
    if stop == 2:
        return _merge(obs, tracker, 2.)
    captive, flexible = _rates(tracker, stop)
    total = captive + flexible
    if not total:
        return 0.
    split = 6
    position = 1 / (split - stop)
    joint = _balance(_gaps(obs, joint=True))
    own = _balance(_gaps(obs, joint=False))
    exit_gap = _balance(_forecast(tracker, obs, split, joint=False))
    return ((flexible / total + alpha * (1 - position)) * joint
            + (captive / total + (1 - alpha) * (1 - position)) * own
            + position * exit_gap - obs["onboard"] / (4 * total))


def _heterogeneous(obs, tracker, strengths):
    i, h = obs["stop_index"], obs["headway_s"]
    captive, flexible = _rates(tracker, i)
    own = _gaps(obs, joint=False)
    joint = _forecast(tracker, obs, 3, joint=True) if i == 2 else _gaps(obs, joint=True)
    own_mass, joint_mass = h * captive, h / 2 * flexible
    mass = own_mass + joint_mass + obs["onboard"]
    if not mass:
        return 0.
    return strengths[i - 2] * (own_mass * (h - own[0]) + joint_mass * (h / 2 - joint[0])) / mass


_RULES = {
    "Daganzo_2009": _daganzo,
    "Bartholdi_Eisenstein_2012": _bartholdi,
    "Laskaris_2018_merge": _merge,
    "Laskaris_2021_diverge": _diverge,
    "Heterogeneous_2025": _heterogeneous,
}


def make_policy(arm, tracker, fit):
    """Bind a trained rule at episode reset. All forecast reads are causal."""
    if arm not in ARMS:
        raise ValueError("Unknown D2 arm")
    if tracker.forecast_mode != "link_one" or not tracker.cross:
        raise ValueError("D2 requires the live link_one service tracker")
    primary = arm in PRIMARY
    name = arm if primary else arm[:-len("_continuous")]
    rule, parameter = _RULES[name], fit["selected"][name]

    def choose(obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        hold = min(60., max(0., rule(obs, tracker, parameter)))
        return project(obs, hold) if primary else hold

    return choose


def _training_day(job):
    if job not in OFFLINE_P3:
        raise ValueError("D2 tuning requires an assigned OFFLINE day")
    tape = make_tape_p3(*job)
    result = {}
    for name, grid in GRIDS.items():
        result[name] = []
        for value in grid:
            sim = FastSimulator(tape, forecast_mode="link_one")
            policy = make_policy(name, sim.tracker, {"selected": {name: value}})
            result[name].append(sim.run(policy)["Y_core"])
    return result


def tune(workers=1):
    """Minimize the equal-day mean core cost on the 48 training assignments."""
    if workers == 1:
        days = list(map(_training_day, OFFLINE_P3))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            days = list(pool.map(_training_day, OFFLINE_P3))
    costs = {name: [mean(col) for col in zip(*(row[name] for row in days))]
             for name in PRIMARY}
    selected = {name: GRIDS[name][scores.index(min(scores))] for name, scores in costs.items()}
    return dict(selected=selected, grids=GRIDS, Y_core=costs, days=len(days),
                episodes=len(days) * sum(map(len, GRIDS.values())))
