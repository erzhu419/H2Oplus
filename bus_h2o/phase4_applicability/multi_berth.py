"""Paired native SUMO qualification for the shared-parking Panel 4B designs."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
import os
from statistics import mean

from . import native_p4 as native, panel4a as a, panel4b as b

DAYS = a.FRESH_DEV_P4[:4]
CELLS = ((0., 1), (0., 4), (.7, 1), (.7, 4), (.7, 2), (.35, 2))
PAIRS = ((a.M0, a.M1), (a.B0+"@42", a.B1+"@42"), (a.D0+"@42", a.D1+"@42"))
ENGINES = ("fast", "native")
OUTCOMES = ("core", "all")


def jobs():
    for day, (f, capacity), pair in product(DAYS, CELLS, PAIRS):
        for key in pair:
            yield day, b.Design(360, 75, .5, 1., f, capacity), key
    for key in (a.M0, a.M1, a.B0+"@44", a.B1+"@44"):
        yield 14003, b.Design(360, 75, .5, .85, .7, 4), key
    for capacity, key in product((2, 4), ("zero", a.M0, a.M1)):
        yield 14005, b.Design(360, 75, .5, 1., 0., capacity), key


PLAN = tuple(jobs())


def totals(result):
    """Keep integer passenger seconds so that tiny paired changes survive subtraction."""
    totals = {}
    for tag, source in (("core", "core"), ("all", "combined")):
        n, cost = result["N_"+source], result["Y_"+source]
        total = a.integer(cost*n)
        if total/n != cost:
            raise ValueError("unreconciled native cost")
        totals[tag] = [total, n]
    return totals


@a.torch.inference_mode()
def _replay(job):
    if job not in PLAN:
        raise ValueError("unassigned native case")
    day, cell, key = job
    tape = b.manifest(day, cell)
    arm, _, seed = key.partition("@")

    def factory(tracker):
        return b.policy(_models, arm, int(seed) if seed else None, tracker)

    fast, live = native._pair(tape, factory)
    check = native._compare(tape, fast, live)
    fields = ("version", "safety", "manifest_sha256", "visits", "passengers", "different_visits",
              "different_clocks", "different_actions", "different_passengers", "differences",
              "fast_digest", "native_digest", "peak")
    return dict(day=day, cell=list(cell), key=key, fast=totals(fast), native=totals(live),
                **{k: check[k] for k in fields})


def run(workers=6):
    global _models
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("expected 1 to 6 native workers")
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    a.worker_init()
    _models, _ = a.frozen_inputs(load=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=a.worker_init) as pool:
        return list(pool.map(_replay, PLAN))


def cost(row, engine, tag):
    return Fraction(*row[engine][tag])


def contrast(fast, live):
    return dict(fast=float(fast), native=float(live), delta=float(live-fast))


def summarize(rows):
    """Subtract within day and policy pair before taking any averages or maxima."""
    by_case = {(x["day"], b.Design(*x["cell"]), x["key"]): x for x in rows}
    if tuple(by_case) != PLAN or len(rows) != len(PLAN):
        raise ValueError("incomplete or reordered qualification")
    pairs, summaries = [], {}
    direct = [row for (day, cell, _), row in by_case.items() if day in DAYS and cell.p == 1.]
    for restricted, live in PAIRS:
        subset = [row for row in direct if row["key"] in (restricted, live)]
        results = dict(actions=sum(row["different_actions"] for row in subset),
                       carriers=sum(row["differences"]["carrier"] for row in subset))
        for tag in OUTCOMES:
            gains, effects = {}, {}
            for day, engine in product(DAYS, ENGINES):
                g = gains[day, engine] = {}
                for f, capacity in CELLS:
                    cell = b.Design(360, 75, .5, 1., f, capacity)
                    g[f, capacity] = (cost(by_case[day, cell, restricted], engine, tag)
                                      - cost(by_case[day, cell, live], engine, tag))
                effects[day, engine] = (g[.7, 1]-g[.7, 4]) - (g[0., 1]-g[0., 4])
            daily = [dict(day=d, interaction=contrast(*(effects[d, e] for e in ENGINES)),
                          gains=[dict(f=f, B=k, **contrast(*(gains[d, e][f, k] for e in ENGINES)))
                                 for f, k in CELLS]) for d in DAYS]
            results[tag] = dict(
                interaction=contrast(*(mean(effects[d, e] for d in DAYS) for e in ENGINES)),
                max_abs_delta_Y=float(max(abs(cost(x, "native", tag)-cost(x, "fast", tag)) for x in subset)),
                max_abs_delta_G=max(abs(x["delta"]) for row in daily for x in row["gains"]),
                max_abs_delta_I=max(abs(row["interaction"]["delta"]) for row in daily), daily=daily)
        summaries[live] = results

    for day, cell, key in PLAN:
        if day in DAYS and cell.p == 1.:
            continue
        if key in (a.M1, a.B1+"@44"):
            ref = a.M0 if key == a.M1 else a.B0+"@44"
            pairs.append(dict(day=day, cell=list(cell), live=key, restricted=ref, **{
                tag: contrast(*(cost(by_case[day, cell, ref], e, tag) -
                                cost(by_case[day, cell, key], e, tag) for e in ENGINES))
                for tag in OUTCOMES}))
    return dict(episodes=len(rows), interactions=summaries, sentinel_gains=pairs,
                direct_episodes=len(direct), sentinel_episodes=len(rows)-len(direct),
                direct_differences={k: sum(x["differences"][k] for x in direct)
                                    for k in ("boarding", "alighting", "carrier", "denial")},
                different_actions=sum(x["different_actions"] for x in rows),
                carrier_switches=sum(x["differences"]["carrier"] for x in rows),
                different_visits=sum(x["different_visits"] for x in rows),
                different_passengers=sum(x["different_passengers"] for x in rows),
                max_abs_delta_Y={tag: float(max(abs(cost(x, "native", tag)-cost(x, "fast", tag))
                                                for x in rows)) for tag in OUTCOMES},
                max_abs_delta_G={tag: max([v[tag]["max_abs_delta_G"] for v in summaries.values()] +
                                          [abs(v[tag]["delta"]) for v in pairs]) for tag in OUTCOMES},
                max_abs_delta_I={tag: max(v[tag]["max_abs_delta_I"] for v in summaries.values())
                                 for tag in OUTCOMES})
