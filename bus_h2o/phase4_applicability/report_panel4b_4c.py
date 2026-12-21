"""Build the Stage 4.3 report from verified integer and forecast-error ledgers."""

import base64
from collections import Counter
import gc
from hashlib import sha256
from itertools import product
import json
import math
import zlib

from . import age_sensitivity as age, multi_berth as mb, verify_b2
from . import panel4a as a, panel4b as b, panel4c as c, preregister_p5 as p5, report_panel4a as ra
import numpy as np

DEST = a.DIAGNOSTICS / "panel4b_4c_report"
DAYS = a.FRESH_DEV_P4
COSTS = ra.COSTS
SERVICE = ("denials_core", "denials_bg", "R_core", "R_bg", "bus_hours")
MECH = ("berth_wait_seconds", "berth_blocked_count", "service_order_changes",
        "schedule_inversions", "flexible_reassignments")
METRICS = COSTS + SERVICE
BLOCKS = {"Pooled": slice(None), "Block 1": slice(8), "Block 2": slice(8, 16)}
PAIRS = {a.M1: a.M0, a.B1: a.B0}
CORNERS = ((.7, 1), (.7, 4), (0., 1), (0., 4))
HEADWAYS = (360, 600)
CENTRE = (.35, 2)


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def encode(data):
    raw = canonical(data)
    return dict(codec="base64(zlib(JSON))", sha256=sha256(raw).hexdigest(),
                data=base64.b64encode(zlib.compress(raw, 6)).decode())


def decode(packed):
    raw = zlib.decompress(base64.b64decode(packed["data"], validate=True))
    if packed["codec"] != "base64(zlib(JSON))" or sha256(raw).hexdigest() != packed["sha256"]:
        raise ValueError("damaged evidence")
    return json.loads(raw)


def protocol():
    return dict(days=list(DAYS), seeds=list(a.SEEDS), donors=list(a.DONOR_P4),
                blocks={k: list(DAYS[s]) for k, s in BLOCKS.items()},
                outcomes=list(METRICS), mechanisms=list(MECH), interval=["mean", "low95", "high95"],
                unit="16 paired whole traffic days, 8 per block, two-sided exploratory Student t",
                primary_all="equal-cell Y_all", sensitivity="passenger_pooled_Y_all",
                census="original 14400 s horizon, accrue 2W+V over all entrants including unfinished riders",
                evidence="Decode each panel with base64 then zlib then JSON. Ordered by design then day. "
                         "Columns after ledger_fields are given by panel suffix. Controller order in designs.",
                ledger_fields=list(ra.FIELDS),
                B_suffix=list(MECH) + ["peak", "saturation_events", "donor_peak", "donor_saturation_events"],
                C_suffix=["optional_errors"], clocks=["n", "sum_x", "sum_y", "sum_xx", "sum_yy", "sum_xy"],
                errors=["n", "sum_absolute", "sum_squared", "order_pairs", "order_errors"],
                B_cell=["H", "sigma", "rho", "p", "f", "B", "layout"],
                C_cell=["H", "sigma", "rho", "p", "kappa"],
                parking_qualification=dict(
                    version="SUMO 1.25.0", paired_days=list(mb.DAYS),
                    cells_f_B=list(map(list, mb.CELLS)), restricted_live_pairs=list(map(list, mb.PAIRS)),
                    totals=["integer passenger seconds (2W+V)", "entrants"],
                    delta="native minus fast", gain="restricted minus live",
                    interaction="G(.70,1) - G(.70,4) - G(0,1) + G(0,4)",
                    domain="Tick identity restricted to tested inline B=1. Shared parking B=2,4 "
                           "is a microscopic approximation, including unqueued service.",
                    limitations=["reinsertion blocking despite follower braking",
                                 "rear-first 14.5 m versus assumed 29 m refill",
                                 "same-tick departure and passenger exchange ordering"]),
                berth_diagnostics=dict(
                    berth_delay_s="legacy charged approach delay, including clearance",
                    berth_wait_s="berth_wait_seconds integrates full occupancy between free approach and admission",
                    queued_at_full_pair="saturation_events record arrivals queuing behind two admitted buses"),
                designs={label: [[list(cell), list(keys)] for cell, keys in module.PLAN.items()]
                         for module, label in ((b, "B"), (c, "C"))})


def pack(row, module):
    cols = ra.pack(row)
    if module is b:
        donor = row.get("donor_guard", {})
        cols.extend(row[k] for k in MECH)
        cols.extend([row["peak"], row["saturation"], donor.get("peak"), donor.get("saturation")])
    else:
        cols.append(row.get("errors"))
    return cols


def read_cache(module, bindings):
    generation = a.digest(bindings)
    folder = module.CACHE / generation
    if json.loads((folder / "inputs.json").read_bytes()) != bindings:
        raise ValueError("input binding changed")
    if len(list(folder.glob("*.jsonl"))) != len(module.PLAN)*len(DAYS):
        raise ValueError("incomplete or unexpected cache files")
    ledger = []
    for cell, keys in module.PLAN.items():
        for day in DAYS:
            path = folder / (a.digest([day, cell]) + ".jsonl")
            with path.open() as f:
                info = json.loads(next(f))
            if (info["cell"], info["day"], info["generation"]) != (list(cell), day, generation):
                raise ValueError("cache assignment mismatch")
            rows = a.read_cache(path, info, keys)
            ledger.append([info, [pack(rows[k], module) for k in keys]])
    return ledger


def validate_errors(e, regime, h):
    events = 4 * 12600 // h
    if e["delivered"] < 0 or e["dropped"] < 0 or e["delivered"]+e["dropped"] > events*21:
        raise ValueError("bad message count")
    if not regime.startswith("missing") and e["dropped"]:
        raise ValueError("unregistered dropout")
    if len(e["lead"]) != 2:
        raise ValueError("missing lead")
    for n, absolute, square, pairs, wrong in e["lead"]:
        if (any(type(i) is not int for i in (n, pairs, wrong)) or n != 5*events
                or not 0 <= wrong <= pairs <= n or not pairs or not math.isfinite(absolute+square)
                or min(absolute, square) < 0 or absolute**2 > n*square + 1e-5):
            raise ValueError("bad forecast ledger")


def validate_guard(row, cell, key, coverage):
    wait, blocked, changes, schedule, reassign, peak, saturation, other, donor_events = row
    cap = 2 if cell.layout == "split_lanes" else cell.b
    if (any(type(i) is not int or i < 0 for i in row[:6]) or wait < blocked
            or bool(wait) != bool(blocked) or cell.f == 0 and reassign or cap == 1 and changes):
        raise ValueError("invalid physical ledger")
    shuffled = a.SHUFFLE in key
    if shuffled != (other is not None) or shuffled != (donor_events is not None):
        raise ValueError("missing donor occupancy")
    for high, entries in ((peak, saturation), (other, donor_events)):
        if high is None:
            continue
        if not 1 <= high <= cap or entries and (cell.b != 2 or high != 2):
            raise ValueError("occupancy violation")
        if cell.b == 2:
            coverage["guarded_B2"] += 1
            coverage["B2_peak"] = max(coverage["B2_peak"], high)
            coverage["saturation_events"] += len(entries)
            coverage["saturated_runs"] += int(bool(entries))
            if any(not stop or not bus or not 0 <= tick < 14400 for stop, tick, bus in entries):
                raise ValueError("invalid saturation event")


def index_panel(module, data, generation):
    index, hashes = {}, set()
    coverage = Counter(tapes=len(data), scored=0, donor_replays=0, guarded_B2=0,
                       saturation_events=0, saturated_runs=0, B2_peak=0, reused=0)
    if len(data) != len(DAYS)*len(module.PLAN):
        raise ValueError("missing day-cell")
    for (cell, d), (info, rows) in zip(product(module.PLAN, DAYS), data):
        keys = module.PLAN[cell]
        if (info["generation"] != generation or info["day"] != d or info["cell"] != list(cell)
                or len(rows) != len(keys)):
            raise ValueError("unpaired physical day or controller")
        ids = [info["manifest_sha256"]]
        if module is b:
            expected = a.DONOR_P4[DAYS.index(d)] if b.shuffle(cell) else None
            if info["donor_day"] != expected or bool(info["donor_sha256"]) != bool(expected):
                raise ValueError("mismatched donor day")
            if expected:
                ids.append(info["donor_sha256"])
        else:
            if (info["clocks"][0] != 4*7200//cell.h or len(info["clocks"]) != 6
                    or any(type(x) is not int for x in info["clocks"])):
                raise ValueError("invalid link statistics")
            available = a.PLAN[cell.origin] if cell.kappa == 1 else ()
            if info["reused"] != [key for key in keys if key in available]:
                raise ValueError("incomplete or unexpected Panel 4A reuse")
            coverage["reused"] += len(info["reused"])
        for h in ids:
            if len(h) != 64 or len(bytes.fromhex(h)) != 32 or h in hashes:
                raise ValueError("invalid or repeated physical manifest")
            hashes.add(h)
        indexed = {}
        for key, row in zip(keys, rows):
            ra.validate_row(row[:len(ra.FIELDS)], a.Cell(*cell[:4]))
            if module is b:
                validate_guard(row[len(ra.FIELDS):], cell, key, coverage)
                coverage["donor_replays"] += int(a.SHUFFLE in key)
            else:
                regime, _, arm = key.rpartition("/")
                expected = cell.kappa == 1 and cell.origin in a.BRIDGE and arm.split("@")[0] in c.QUALITY
                if len(row) != len(ra.FIELDS)+1 or (row[-1] is not None) != expected:
                    raise ValueError("wrong sensor coverage")
                if expected:
                    validate_errors(row[-1], regime, cell.h)
                    coverage["scored_ETA"] += 1
            indexed[key] = row
        coverage["scored"] += len(rows)
        index[d, cell] = (info, indexed)
    return index, dict(coverage)


def variants(module, arms):
    """Map each reporting label to one or three independent execution keys."""
    for arm in arms:
        keys = module.keys(arm)
        yield arm, keys
        if len(keys) > 1:
            for key in keys:
                yield key, (key,)


def cell_values(rows, physical):
    """Seed x day x cell x columns -> day x cell x metrics, before pairing."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 4 or np.any(x[..., :2] != x[0, 0, :, :2]):
        raise ValueError("census must match across days and fits")
    core, bg = x[..., 0], x[..., 1]
    sc, sb = 2*x[..., 2]+x[..., 4], 2*x[..., 3]+x[..., 5]
    all_cost = (sc+sb)/(core+bg)
    values = [sc/core, sb/bg, all_cost, all_cost, x[..., 8], x[..., 9],
              x[..., 6]/core, x[..., 7]/bg, x[..., 10]/3600]
    if physical:
        values.extend(x[..., len(ra.FIELDS)+i] for i in range(len(MECH)))
    return np.stack(values, axis=-1).mean(axis=0)


def daily(x, weights):
    """One paired vector per day. Entrant counts are fixed by design cell."""
    if len(weights) != x.shape[1] or any(w <= 0 for w in weights):
        raise ValueError("unmatched cells")
    out = x.mean(axis=1)
    out[:, 3] = np.average(x[:, :, 3], axis=1, weights=weights)
    return out


def estimate(x, fields=COSTS, blocks=False):
    def one(v):
        return {k: ra.ci(v[:, j]) for j, k in enumerate(fields)}
    return {name: one(x[s]) for name, s in BLOCKS.items()} if blocks else one(x)


def means(x, fields):
    return {key: float(v) for key, v in zip(fields, x.mean(axis=0))}


class Group:
    """Precompute fit-specific columns for a matched set of day-cells."""

    def __init__(self, index, module, cells, arms, prefix=""):
        self.weights = [sum(ra.census(a.Cell(*cell[:4]))) for cell in cells]
        self.values, self.errors = {}, {}
        self.fields = METRICS + MECH if module is b else METRICS
        width = len(ra.FIELDS) + (len(MECH) if module is b else 0)
        for label, keys in variants(module, arms):
            rows = [[[index[d, cell][1][prefix+key] for cell in cells] for d in DAYS] for key in keys]
            self.values[label] = cell_values([[[r[:width] for r in day] for day in fit] for fit in rows],
                                             module is b)
            if module is c and rows[0][0][0][-1] is not None:
                self.errors[label] = error_summary(rows)

    def outcomes(self):
        return {k: means(daily(v, self.weights), self.fields) for k, v in self.values.items()}

    def difference(self, left, right):
        return daily(self.values[left]-self.values[right], self.weights)

    def versus(self, other, key):
        if self.weights != other.weights:
            raise ValueError("different entrants")
        return daily(self.values[key]-other.values[key], self.weights)


def suffixes(module, name):
    return ("",) + tuple(k[len(name):] for k in module.keys(name) if "@" in k)


def gains(group, pairs, module, shuffled=False):
    return {live+s: group.difference((live+a.SHUFFLE if shuffled else baseline)+s, live+s)
            for live, baseline in pairs.items() for s in suffixes(module, live)}


def interaction(g):
    return (g[.7, 1]-g[.7, 4]) - (g[0., 1]-g[0., 4])


def curvature(g):
    values = {}
    if (.7, 2) in g:
        first, second = g[.7, 1]-g[.7, 2], g[.7, 2]-g[.7, 4]
        values.update(B12=first, B24=second, B_step_difference=first-second)
    for berth in (1, 2, 4):
        if (.35, berth) in g and (0., berth) in g and (.7, berth) in g:
            low, high = g[.35, berth]-g[0., berth], g[.7, berth]-g[.35, berth]
            values.update({f"B{berth}_f_low": low, f"B{berth}_f_high": high,
                           f"B{berth}_f_step_difference": high-low})
    if CENTRE in g:
        values["center_minus_corner_mean"] = g[CENTRE]-sum(g[k] for k in CORNERS)/4
    return values


def b_cells(rho, heads, pressures, f, berth, layout="panel4b"):
    return [b.Design(h, {360: 75, 600: 120}[h], rho, p, f, berth, layout)
            for h, p in product(heads, pressures)]


def b_strata():
    for rho, shuffled in product((.5, 2.), (False, True)):
        pressures = (.6, 1.) if rho == 2 else ((.6, 1., 1.15) if shuffled else b.PRESSURES)
        coords = [k for k in product((0., .35, .7), (1, 2, 4))
                  if (rho == .5 or k[0] != .35) and (not shuffled or k in CORNERS+(CENTRE,))]
        for h, p in product((None, *HEADWAYS), (None, *pressures)):
            label = f"rho{rho:g}/" + ("shuffle" if shuffled else "restricted")
            label += f"/H{h}" if h else "/both"
            label += f"/p{p:g}" if p else "/pooled"
            yield label, shuffled, {k: b_cells(rho, (h,) if h else HEADWAYS, (p,) if p else pressures, *k)
                                    for k in coords}
    # A like-for-like comparator for the three-pressure shuffle subset.
    yield "rho0.5/restricted/both/shuffle_support", False, {
        k: b_cells(.5, HEADWAYS, (.6, 1., 1.15), *k) for k in CORNERS}


def panel_b(index):
    interactions, shape, ledger, controls = {}, {}, {}, {}
    for label, shuffled, design in b_strata():
        arms = b.ARMS + (b.SHUFFLED if shuffled else ())
        groups = {k: Group(index, b, cells, arms) for k, cells in design.items()}
        paired = {k: gains(group, b.PAIRS, b, shuffled) for k, group in groups.items()}
        pooled = label.endswith("/both/pooled")
        interactions[label], shape[label] = {}, {}
        for arm in paired[CORNERS[0]]:
            g = {k: values[arm] for k, values in paired.items()}
            interactions[label][arm] = estimate(interaction(g), blocks=True)
            shape[label][arm] = {key: estimate(value, blocks=pooled)
                                 for key, value in curvature(g).items()}
        if pooled:
            ledger[label] = {f"f{f:g}/B{berth}": dict(
                outcomes=group.outcomes(),
                gain={arm: estimate(x, group.fields) for arm, x in paired[f, berth].items()})
                for (f, berth), group in groups.items()}
    for layout in ("bridge", "split_lanes"):
        bridge = layout == "bridge"
        pressures = (.6, 1.) if bridge else b.PRESSURES
        for f, p, h in product((0., .7) if bridge else (0.,), (None, *pressures), (None, *HEADWAYS)):
            args = (.5, (h,) if h else HEADWAYS, (p,) if p else pressures, f, 1 if bridge else 4)
            shared = Group(index, b, b_cells(*args), b.ARMS)
            alternative = Group(index, b, b_cells(*args, layout), b.ARMS)
            left, right = (shared, alternative) if bridge else (alternative, shared)
            name = f"{layout}/f{f:g}/" + (f"H{h}" if h else "both") + (f"/p{p:g}" if p else "/pooled")
            alt_gain = gains(right, b.PAIRS, b)
            controls[name] = dict(
                delta={k: estimate(left.versus(right, k), left.fields) for k in left.values},
                gain_delta={k: estimate(v-alt_gain[k])
                            for k, v in gains(left, b.PAIRS, b).items()})
            if h is None and p is None:
                controls[name].update(shared=shared.outcomes(), alternative=alternative.outcomes())
    by_cell = {"/".join(map(str, cell)): Group(index, b, [cell], b.ARMS+(
        b.SHUFFLED if b.shuffle(cell) else ())).outcomes() for cell in b.PLAN}
    return dict(interactions=interactions, curvature=shape, ledger=ledger, controls=controls,
                cell_outcomes=by_cell)


def error_summary(rows):
    """Average episode scores in fit, cell and day order. Keep event totals too."""
    x = np.asarray([[[r[-1]["lead"] for r in day] for day in fit] for fit in rows], dtype=float)
    result = {}
    for j in (0, 1):
        n, absolute, square, pairs, errors = np.moveaxis(x[..., j, :], -1, 0)
        scores = np.stack((absolute/n, np.sqrt(square/n), errors/pairs), axis=-1)
        by_day = scores.mean(axis=0).mean(axis=1)
        result[str(j+1)] = dict(estimate(by_day, ("mae", "rmse", "order_error")),
                                forecasts=int(n.sum()), pairs=int(pairs.sum()), errors=int(errors.sum()),
                                pooled_mae=float(absolute.sum()/n.sum()),
                                pooled_rmse=math.sqrt(square.sum()/n.sum()),
                                pooled_order_error=float(errors.sum()/pairs.sum()))
    for field in ("delivered", "dropped"):
        result[field] = sum(r[-1][field] for fit in rows for day in fit for r in day)
    return result


def moments(index, cells):
    n, x, y, xx, yy, xy = map(int, np.sum([index[d, cell][0]["clocks"]
                                          for d, cell in product(DAYS, cells)], axis=0))
    vx, vy, cov = (n*xx-x*x)/n**2, (n*yy-y*y)/n**2, (n*xy-x*y)/n**2
    return dict(n=n, correlation=cov/math.sqrt(vx*vy), var_sum=vx+vy+2*cov,
                var_difference=vx+vy-2*cov)


def degradation(base, current):
    change, retention = {}, {}
    for arm, x in current.items():
        y = base[arm]
        change[arm] = estimate(y-x, METRICS, blocks=True)
        retention[arm] = {name: {k: float(x[s, j].mean()/y[s, j].mean()) if y[s, j].mean() > 0 else None
                                 for j, k in enumerate(COSTS)} for name, s in BLOCKS.items()}
    return change, retention


def panel_c(index):
    physical, quality = {}, {}
    for scope, origins in c.GROUPS.items():
        physical[scope] = {}
        for kappa in c.KAPPAS:
            cells = [c.Design(*t[:4], kappa) for t in origins]
            group = Group(index, c, cells, c.PHYSICAL)
            live = gains(group, {**PAIRS, c.MC: a.M0, c.BC: a.B0}, c)
            if kappa == 1:
                reference = live
            change, retention = degradation(reference, live)
            cal = {cal+s: estimate(group.difference(frozen+s, cal+s), METRICS, True)
                   for cal, frozen in c.CAL.items() for s in suffixes(c, cal)}
            physical[scope][str(kappa)] = dict(
                outcomes=group.outcomes(), clocks=moments(index, cells),
                gain={arm: estimate(x, METRICS, True) for arm, x in live.items()},
                frozen_minus_calibrated=cal, gain_loss=change, retention=retention)
        if scope == "H180":
            continue
        quality[scope] = {}
        cells = [c.Design(*t[:4], 1.) for t in origins]
        for regime in c.SENSORS:
            group = Group(index, c, cells, c.QUALITY, "" if regime == "clean" else regime+"/")
            live = gains(group, PAIRS, c)
            if regime == "clean":
                clean, baseline = live, group
            change, retention = degradation(clean, live)
            quality[scope][regime] = dict(
                outcomes=group.outcomes(), errors=group.errors,
                gain={arm: estimate(x, METRICS, True) for arm, x in live.items()},
                cost_minus_clean={k: estimate(group.versus(baseline, k), METRICS, True) for k in group.values},
                gain_loss=change, retention=retention)
    return dict(physical=physical, quality=quality)


def saturation_cases(index):
    for (day, cell), (info, rows) in index.items():
        if cell.b != 2:
            continue
        for key, row in rows.items():
            for donor, events in ((False, row[-3]), (True, row[-1])):
                if events:
                    yield dict(day=day, cell=list(cell), key=key, donor=donor, events=events,
                               executed_day=info["donor_day"] if donor else day,
                               donor_role="donor" if donor else "recipient",
                               executed_policy=key.replace(a.SHUFFLE, "") if donor else key,
                               manifest_sha256=info["donor_sha256" if donor else "manifest_sha256"])


@a.torch.inference_mode()
def saturation_checks(index):
    """Check every observed queue at a full pair in native SUMO, outside the estimands."""
    from . import native_p4

    cases = list(saturation_cases(index))
    if not cases:
        return []
    models, _ = a.frozen_inputs(load=True)
    for case in cases:
        cell, d, key = b.Design(*case["cell"]), case["day"], case["key"]
        tape = b.manifest(d, cell, case["donor"])
        if tape.sha256 != case["manifest_sha256"]:
            raise ValueError("saturation tape changed")
        name, _, number = key.partition("@")
        arm = name.split(a.SHUFFLE)[0]
        seed = int(number) if number else None
        rival = None
        if name != arm and not case["donor"]:
            donor = b.manifest(d, cell, True)
            other = b.GuardedSimulator(donor)
            rival = other.tracker = a._DonorTracker(donor, "link_one")
            other.run(b.policy(models, arm, seed, rival), ledger=False)

        def factory(tracker):
            return b.policy(models, arm, seed, tracker, rival)

        try:
            fast, native = native_p4._pair(tape, factory)
        except RuntimeError as error:
            if "berth capacity exceeded" not in str(error):
                raise
            case["rejected"] = str(error)
        else:
            comparison = native_p4._compare(tape, fast, native)
            case["comparison"] = {k: comparison[k] for k in (
                "version", "safety", "visits", "different_visits", "different_clocks", "different_actions",
                "different_passengers", "passengers", "differences", "fast_digest", "native_digest", "peak")}
            totals = dict(fast=mb.totals(fast), native=mb.totals(native))
            for tag in mb.OUTCOMES:
                case["comparison"]["delta_Y_"+tag] = float(
                    mb.cost(totals, "native", tag)-mb.cost(totals, "fast", tag))
            if not case["donor"]:
                row = index[d, cell][1][key]
                if abs(fast["Y_core"]-(2*row[2]+row[4])/row[0]) > 1e-9:
                    raise ValueError("saturation replay disagrees with scored episode")
            del fast, native
        gc.collect()
    return cases


def render_saturation(out, cases):
    if not cases:
        return
    out += ["### Native checks at the two-berth boundary", "",
            "Every fast replay with a full-pair queue triggered an additional native SUMO 1.25.0 check. "
            "The stop, second and arriving vehicle identify each event. ΔY is native minus fast core cost. "
            "Disagreements limit native interpretation of these cases. Rejected native trajectories have "
            "no native score. Donor days run the ordinary live policy to supply the rival history for the "
            "recipient shuffle. These diagnostics leave the complete fast factorial intact."]
    rows = []
    for case in cases:
        h, _, rho, p, f, _, _ = case["cell"]
        name = f"H{h} ρ{rho:g} p{p:g} f{f:g}"
        events = ", ".join(f"{stop} {tick} {bus}" for stop, tick, bus in case["events"])
        x = case.get("comparison")
        extra = ([x["peak"], x["different_visits"], x["different_passengers"], x["different_actions"],
                  f"{x['delta_Y_core']:+.8f}", f"{x['delta_Y_all']:+.8f}"] if x
                 else [case["rejected"], "—", "—", "—", "—", "—"])
        rows.append([case["executed_day"], case["donor_role"], name, case["executed_policy"],
                     f"{case['day']} {case['key']}", events, *extra])
    table(out, ["Day", "Role", "Design", "Executed policy", "Recipient day and key", "Queued arrival",
                "Peak", "Visits Δ", "Riders Δ", "Actions Δ", "ΔY core", "ΔY all"], rows)
    accepted = [case["comparison"] for case in cases if "comparison" in case]
    if accepted:
        count = sum(bool(x["different_visits"] or x["different_passengers"]) for x in accepted)
        out += [f"Of {len(accepted)} admissible runs, {count} differed on visits or passengers. "
                f"Maximum absolute ΔY was {max(abs(x['delta_Y_core']) for x in accepted):.9f} core and "
                f"{max(abs(x['delta_Y_all']) for x in accepted):.9f} all. "
                f"Changed actions totaled {sum(x['different_actions'] for x in accepted)} and carrier "
                f"switches totaled {sum(x['differences']['carrier'] for x in accepted)}.", ""]


def render_qualification(out, data):
    out += ["### Paired native interaction and unqueued parking checks", "",
            "The 150 Stage 4.1 replays on two development days matched exactly across their mixed "
            "regimes. We restrict tick-by-tick identity claims to the tested inline B=1 domain. "
            "Shared parking at B=2 and B=4 is a microscopic approximation, even without a full-pair "
            "queue. The observed maxima below describe these tapes and policies only.", "",
            "Both engines independently chose holds in SUMO 1.25.0 and fast replays at H360/σ75, ρ=0.5. "
            "The main comparison crosses days 14001–14004 at p=1 with four interaction corners and "
            "(f,B) = (0.70,2) and (0.35,2). Six policy executions per cell give 144 runs. "
            "Each live policy uses its own matched L0. Δ means native minus fast. The table averages "
            "daily I across four days. Maxima use individual executions for Y, paired cells for G "
            "and whole days for I. Counts cover both masks and all six cells. All 48 B=1 runs had "
            "positive full-occupancy waiting. The B=2 and B=4 runs had zero such waiting."]
    table(out, ["Live policy", "Outcome", "I fast", "I native", "ΔI", "Max abs ΔY", "Max abs ΔG",
                "Max abs ΔI", "Actions Δ", "Carrier switches"],
          ([key, tag, *(f"{x['interaction'][k]:+.12f}" for k in (*mb.ENGINES, "delta")),
            *(f"{x['max_abs_delta_'+k]:.12f}" for k in "YGI"), result["actions"], result["carriers"]]
           for _, key in mb.PAIRS for result in [data["interactions"][key]]
           for tag in mb.OUTCOMES for x in [result[tag]]))
    out += ["Daily gains at all six designs and the integer cost totals for each execution are in the "
            "JSON. Each pair below gives fast / native daily interactions in seconds per entrant."]
    table(out, ["Day", "Live policy", "Core I fast / native", "All I fast / native"],
          ([day, key, *(f"{v['fast']:+.9f} / {v['native']:+.9f}" for tag in mb.OUTCOMES
                        for v in [data["interactions"][key][tag]["daily"][j]["interaction"]])]
           for j, day in enumerate(mb.DAYS) for _, key in mb.PAIRS))
    out += ["#### Unqueued regression sentinels", "",
            "The additional ten runs use the same headway, noise and ρ. Zero has no paired gain."]
    table(out, ["Day", "p", "f", "B", "Executed policy", "ΔY core", "ΔY all", "Visits Δ",
                "Riders Δ", "Actions Δ", "Carrier switches"],
          ([row["day"], *row["cell"][3:6], row["key"],
            *(f"{float(mb.cost(row, 'native', tag)-mb.cost(row, 'fast', tag)):+.12f}" for tag in mb.OUTCOMES),
            row["different_visits"], row["different_passengers"], row["different_actions"],
            row["differences"]["carrier"]] for row in data["records"] if row["day"] not in mb.DAYS
           or row["cell"][3] != 1.))
    table(out, ["Day", "B", "Live policy", "G core fast", "G core native", "G all fast", "G all native"],
          ([x["day"], x["cell"][5], x["live"],
            *(f"{x[tag][e]:+.12f}" for tag in mb.OUTCOMES for e in mb.ENGINES)] for x in data["sentinel_gains"]))
    out += [f"Across {data['episodes']} runs, {data['different_visits']} visits and "
            f"{data['different_passengers']} passenger records differed, with {data['different_actions']} "
            f"changed holds and {data['carrier_switches']} changes of boarding vehicle. "
            f"The four-day grid had {data['direct_differences']['denial']} denial differences, "
            f"{data['direct_differences']['boarding']} boarding and "
            f"{data['direct_differences']['alighting']} alighting differences. "
            "The following maxima include the ten sentinels for Y and their matched pairs for G. "
            "Only the four complete days supply I."]
    table(out, ["Outcome", "Max abs ΔY", "Max abs ΔG", "Max abs ΔI"],
          ([tag, *(f"{data['max_abs_delta_'+k][tag]:.12f}" for k in "YGI")] for tag in mb.OUTCOMES))
    out += ["Three parking approximations explain the observed limits. The five-second follower check "
            "can defer front-bus reinsertion even when a follower has braked or stopped. A queued refill "
            "assumes 29 m and seven seconds, although a rear-first opening can require only 14.5 m and "
            "about five seconds. On a shared tick, SUMO can exchange passengers before a neighboring "
            "bus departs, while fast service order can count a denial first. The 27 queue-triggered "
            "comparisons below measure a separate exposure. Neither sample bounds individual rider errors.", ""]


def build():
    a.worker_init()
    _, frozen = a.frozen_inputs()
    contract = p5.verify(archives=True)
    inputs = c.inputs(frozen)
    report = dict(protocol=protocol(), contract_sha256=contract, inputs=inputs,
                  evidence={}, coverage={}, cache_inputs={})
    for label, module, process in (("B", b, panel_b), ("C", c, panel_c)):
        binding = ra.cache_inputs(module.CACHE, module.inputs(frozen))
        report["cache_inputs"][label] = binding
        ledger = read_cache(module, binding)
        index, counts = index_panel(module, ledger, a.digest(binding))
        report["coverage"][label] = counts
        report["evidence"][label] = encode(ledger)
        report[label] = process(index)
        if module is b:
            verify_b2.check_panel_reference(index)
            rows = mb.run()
            report["multi_berth"] = dict(records=rows, **mb.summarize(rows))
            report["saturation_checks"] = saturation_checks(index)
        else:
            report["age_sensitivity"] = age.build(index, frozen)
        del ledger, index
        gc.collect()
    report["b2_regression"] = verify_b2.receipts(frozen)
    return report


def ci(triple):
    return f"{triple[0]:+.3f} [{triple[1]:+.3f}, {triple[2]:+.3f}]"


def table(lines, names, rows):
    lines.extend(["", "| " + " | ".join(names) + " |", "|" + "---|"*len(names)])
    for row in rows:
        if len(row) != len(names):
            raise ValueError("Markdown column mismatch")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


COLUMNS = ["Core", "BG", "All", "Pooled"]
SERVE = ["Denials C / BG", "R C / BG", "Bus h"]


def cost_cells(row):
    return [ci(row[k]) for k in COSTS]


def outcome_cells(row):
    return [*(f"{row[k]:.3f}" for k in COSTS), f"{row['denials_core']:.2f} / {row['denials_bg']:.2f}",
            f"{row['R_core']:.5f} / {row['R_bg']:.5f}", f"{row['bus_hours']:.3f}"]


def render_b(out, data, count):
    main = "rho0.5/restricted/both/pooled"
    highlights = data["interactions"][main]
    bc_headways = [data["interactions"][f"rho0.5/restricted/H{h}/pooled"][a.B1]["Pooled"]["Y_core"]
                   for h in HEADWAYS]
    corner = data["ledger"][main]["f0.7/B1"]
    restricted, live = (corner["outcomes"][k] for k in (a.M0, a.M1))
    center = data["ledger"][main]["f0.35/B2"]["gain"]
    out += ["## 4B · Flexibility and shared berths", "",
            f"**The interaction depends on the controller.** The pooled core estimates are "
            f"{ci(highlights[a.M1]['Pooled']['Y_core'])} for frozen MPC and "
            f"{ci(highlights[a.D1]['Pooled']['Y_core'])} for replicated dropout BC. "
            f"The original BC pair changes from {ci(bc_headways[0])} at H360 to {ci(bc_headways[1])} "
            f"at H600. Its pooled interval {ci(highlights[a.B1]['Pooled']['Y_core'])} includes zero. "
            "The original pair uses separately trained masks. The shared-weight and same-policy shuffle "
            "comparisons help distinguish this fit sensitivity from a response to rival forecasts.", "",
            f"The {count['tapes']:,} recipient tapes supplied {count['scored']:,} scores and "
            f"{count['donor_replays']:,} additional same-policy donor runs. Both H360/σ75 and H600/σ120 "
            "use shared parking with one lane across B=1, 2 and 4. All three flexibility levels threshold "
            "one rider rank. The ρ=0.5 grid covers p=0.60, 0.85, 1.00 and 1.15. The ρ=2 sentinels use "
            "f=0 and 0.70 at p=0.60 and 1.00. The frozen p4 and student encoders distinguish only single "
            "versus multiple berths. The capacity challenger uses a first-free-berth queue with approximate "
            "dwell and the corrected stop-5 composition. It changes both those modeling choices.",
            "", f"All {count['guarded_B2']:,} two-berth recipient and donor runs passed the Stage 4.1 "
            f"half-open occupancy check. Peak occupancy was {count['B2_peak']}. "
            f"{count['saturation_events']} arrivals queued at a full pair in {count['saturated_runs']} runs. "
            "An excess admission aborts scoring. The prior native saturation counterexample remains outside "
            "the validated domain. All factorial estimates use fast simulation. The four-day native "
            "qualification below includes unqueued B=2 and B=4 discrepancies.", "",
            "### Interaction", "",
            "G is restricted minus live cost. I = [G(0.70,1) − G(0.70,4)] − [G(0,1) − G(0,4)]. "
            "Positive I means flexibility increases the value of sensing more at one berth. The placebo "
            "substitutes shuffled minus live on dispatch-aligned, same-policy donor days. The main shuffle "
            "excludes p=0.85 by design. The high-through-demand shuffle covers both sentinel pressures."]
    for rho in (.5, 2.):
        prefix = f"rho{rho:g}"
        contrasts = [("restricted", f"{prefix}/restricted/both/pooled"),
                     ("shuffle", f"{prefix}/shuffle/both/pooled")]
        if rho == .5:
            contrasts.insert(1, ("restricted on shuffle pressures", "rho0.5/restricted/both/shuffle_support"))
        out.append(f"#### Through-to-local demand ratio {rho:g}")
        table(out, ["Contrast", "Live policy", *COLUMNS],
              ([kind, arm, *cost_cells(data["interactions"][path][arm]["Pooled"])]
               for (kind, path), arm in product(contrasts, b.PAIRS)))
    out += ["#### Headway, pressure and block checks", "",
            "Each pressure row pools the two anchors. Each headway row pools the four pressures. "
            "The JSON also crosses headway with pressure and reports both blocks and individual fits "
            "for each restricted and placebo contrast."]
    subsets = [(label.split("restricted/")[1], rows, "Pooled") for label, rows in data["interactions"].items()
               if label.startswith("rho0.5/restricted/") and label != main and not label.endswith("shuffle_support") and
               ("/both/" in label or label.endswith("/pooled"))]
    subsets += [(block, data["interactions"][main], block) for block in ("Block 1", "Block 2")]
    table(out, ["Subset", "Live policy", *COLUMNS],
          ([name, arm, *cost_cells(group[arm][block])] for name, group, block in subsets for arm in b.PAIRS))
    out += ["### Intermediate steps", "",
            f"At f=0.35 and B=2 the core gains are {ci(center[a.M1]['Y_core'])} for p4 MPC, "
            f"{ci(center[b.C1]['Y_core'])} for capacity MPC, {ci(center[a.B1]['Y_core'])} for frozen BC "
            f"and {ci(center[a.D1]['Y_core'])} for dropout BC. Moving from one to two berths accounts "
            "for almost the entire drop in live gain at f=0.70.", "",
            "B12 and B24 are successive falls in G at f=0.70. B step difference is B12 minus B24. "
            "The low and high f steps at B=2 are successive increases in G from 0 to 0.35 to 0.70. "
            "The f step difference subtracts low from high. Berth increments have unequal widths. "
            "The center comparison subtracts the mean G of the four corners."]
    table(out, ["Live policy", "Contrast", *COLUMNS],
          ([arm, key, *cost_cells(data["curvature"][main][arm][key]["Pooled"])]
           for arm in b.PAIRS for key in ("B12", "B24", "B_step_difference", "B2_f_low", "B2_f_high",
                                         "B2_f_step_difference", "center_minus_corner_mean")))
    out += ["### Parking and separation controls", "",
            "The bridge compares parked minus inline at B=1. The split check compares separate inline lanes "
            "minus shared parking at f=0, B=4, so it changes both parking and lane geometry. ΔG is the "
            "corresponding change in restricted-minus-live gain. The JSON gives every arm and pressure."]
    table(out, ["Comparison", "Live policy", "Core cost change", "All cost change", "ΔG core", "ΔG all"],
          ([label.split("/both")[0], arm, ci(rows["delta"][arm]["Y_core"]), ci(rows["delta"][arm]["Y_all"]),
            ci(rows["gain_delta"][arm]["Y_core"]), ci(rows["gain_delta"][arm]["Y_all"])]
           for label, rows in data["controls"].items() if label.endswith("both/pooled") for arm in b.PAIRS))
    out += ["### Mechanism and welfare ledger", "",
            f"At f=0.70 and B=1, live p4 MPC gains {ci(corner['gain'][a.M1]['Y_core'])} core seconds. "
            f"Berth waiting falls from {restricted['berth_wait_seconds']:.2f} to {live['berth_wait_seconds']:.2f} "
            f"bus seconds and core denials from {restricted['denials_core']:.2f} to {live['denials_core']:.2f}. "
            f"Average reassignments change from {restricted['flexible_reassignments']:.2f} to "
            f"{live['flexible_reassignments']:.2f}. The totals alone cannot identify which riders switched.", "",
            "Legacy `berth_delay_s` accumulates approach delays charged by the motion engine, including "
            "clearance. Some parking paths bypass this counter. Mechanism `berth_wait_s` (Wait, stored "
            "as `berth_wait_bus_s` and exported as `berth_wait_seconds`) integrates full occupancy from "
            "projected free approach to admission in bus-seconds. Blocked counts visits with positive wait. "
            "`queued_at_full_pair` is an event captured in `saturation_events` when a new B=2 arrival joins "
            "a queue behind two admitted buses. Its trigger can precede the projected free approach. "
            "For zero on day 14012 at H360, ρ=0.5, p=1, f=0.35, B=2 the legacy counter is zero and Wait "
            "is 38. Two triggered recipient runs have zero Wait.", "",
            "Order counts reversals from arrival to departure. Schedule "
            "counts launch-to-arrival inversions. Reassigned counts flexible riders boarding a different "
            "carrier from their captive assignment. These are trajectory diagnostics. They do not estimate "
            "causal mediation. The JSON includes paired differences, sentinel ledgers and every controller."]
    for live, baseline in b.PAIRS.items():
        out.append("#### " + live)
        table(out, ["Layout", "View", *COLUMNS, *SERVE, "Wait", "Blocked", "Order", "Schedule", "Reassigned"],
              ([layout, view, *outcome_cells(row), *(f"{row[k]:.2f}" for k in MECH)]
               for layout, pair in data["ledger"][main].items() for view, arm in (("L0", baseline), ("L", live))
               for row in [pair["outcomes"][arm]]))


def render_c(out, data, count, fits):
    broad = data["physical"]["Broad"]
    independent = broad["0.0"]["frozen_minus_calibrated"]
    out += ["## 4C-1 · Physical correlation", "",
            f"**Calibration recovers part of the lost gain.** At κ=0, the broad core improvement is "
            f"{ci(independent[c.MC]['Pooled']['Y_core'])} for MPC and "
            f"{ci(independent[c.BC]['Pooled']['Y_core'])} for the frozen student. "
            f"Across the same κ ladder, broad Var(X₁ + X₂) falls from {broad['1.0']['clocks']['var_sum']:.1f} "
            f"to {broad['0.0']['clocks']['var_sum']:.1f} s². The change in traffic dispersion precludes "
            "attributing the entire gain reduction to forecast quality.", "",
            f"Across {count['tapes']:,} physical tapes there are {count['scored']:,} distinct controller, fit "
            f"and sensor outcomes in 4C, including {count['reused']:,} exact Stage 4.2 ledger matches. "
            "Clean sensor scores replay the controllers to recover missing forecast diagnostics and require "
            "integer equality against the prior cache. All cells use inline B=1, f=0.70. Broad contains the "
            "16 recurring cells. Stressed takes just H360/σ75 and H600/σ120 at ρ=0.5, p=1. H180 adds four "
            "σ36 cells at both ρ and p levels.", "",
            "Core-launch residuals use a shared first Gaussian draw and an independent second innovation. "
            "Each link rounds and clips before scoring. Lower κ changes both physical dispersion and first-link "
            "predictability. The frozen predictor extrapolates the first measured residual. Calibrated variants "
            "use α + βX₁ from the Stage 4.1 OFFLINE and VAL_P4 fit, frozen before development scoring."]
    table(out, ["κ", "Training pairs", "α", "β"], ([r["kappa"], r["n"], f"{r['alpha']:.6f}",
          f"{r['beta']:.6f}"] for r in fits))
    table(out, ["Scope", "κ", "Launch pairs", "Corr", "Var sum (s²)", "Var difference (s²)"],
          ([scope, k, x["n"], f"{x['correlation']:.5f}", f"{x['var_sum']:.2f}", f"{x['var_difference']:.2f}"]
           for scope in c.GROUPS for k in map(str, c.KAPPAS) for x in [data["physical"][scope][k]["clocks"]]))
    for scope in c.GROUPS:
        series = {str(k): data["physical"][scope][str(k)] for k in c.KAPPAS}
        out.append("### " + scope)
        table(out, ["κ", "Contrast", *COLUMNS],
              ([k, contrast, *cost_cells(result["Pooled"])]
               for k, row in series.items() for contrast, result in
               [(arm+" gain", row["gain"][arm]) for arm in (a.M1, c.MC, a.B1, c.BC)] +
               [(arm+" frozen − cal", row["frozen_minus_calibrated"][arm]) for arm in c.CAL]))
        table(out, ["κ", "Policy", *COLUMNS, *SERVE],
              ([k, arm, *outcome_cells(row["outcomes"][arm])] for k, row in series.items() for arm in c.PHYSICAL))
    quality = data["quality"]["Broad"]
    out += ["## 4C-2 · Forecast-only changes", "",
            f"**Stale or missing rival messages are especially costly for the student.** "
            f"The event-only student retains {quality['event_only']['retention'][a.B1]['Pooled']['Y_core']:.1%} "
            f"of its clean broad core gain. The gain reverses to "
            f"{ci(quality['delayed_60s']['gain'][a.B1]['Pooled']['Y_core'])} with 60 s delay and "
            f"{ci(quality['missing_50pct']['gain'][a.B1]['Pooled']['Y_core'])} with 50% dropout. "
            "Despite larger arrival-order errors under q=0, that regime keeps a positive broad core gain. "
            "Order errors alone do not rank these information losses.", "",
            f"All {count['scored_ETA']:,} forecast runs share one κ=1 physical tape per day-cell across "
            "the eight regimes. Closed-loop service can change. q perturbs the standardized measured first-link "
            "residual on both receivers with independent noise per day and vehicle, replacing both time anchor "
            "and extrapolation until link two. Event-only uses realized stop messages with zero extrapolation. "
            "Delay and dropout affect rival messages only. Decisions use the sanitized snapshot. The original "
            "Laskaris factory accepts link_one only. Its event-only adapter calls the same frozen merge rule, "
            "60 s clip and Pilot projection with the event-only view.", "",
            "Retention divides mean gain by the corresponding positive clean mean gain. Gain loss subtracts "
            "the degraded gain from the clean gain. Uncertainty uses the linear contrasts. "
            "The two leads score predicted arrivals at stops 2–6 from actual departures with expected dwell "
            "removed. For trunk stops the closest predicted approaching other-line arrival gives the comparison. "
            "Order errors include unmatched ties. The table averages within-episode scores across fits, cells "
            "and days. JSON also gives event-pooled rates, forecast and pair counts, all fits and block checks."]
    for scope in ("Broad", "Stressed"):
        series = {key: data["quality"][scope][key] for key in c.SENSORS}
        out.append("### " + scope)
        table(out, ["Regime", "Live policy", *COLUMNS, "Retained core / all", "Core gain loss"],
              ([name, arm, *cost_cells(row["gain"][arm]["Pooled"]),
                " / ".join("n/a" if v is None else f"{v:.1%}"
                           for v in (row["retention"][arm]["Pooled"][k] for k in ("Y_core", "Y_all"))),
                ci(row["gain_loss"][arm]["Pooled"]["Y_core"])]
               for name, row in series.items() for arm in PAIRS))
        table(out, ["Regime", "Policy", "1 MAE", "1 RMSE", "1 order error", "2 MAE", "2 RMSE", "2 order error"],
              ([name, arm, *(f"{score[k][0]:.3%}" if k == "order_error" else f"{score[k][0]:.3f}"
                             for lead in ("1", "2") for score in [row["errors"][arm][lead]]
                             for k in ("mae", "rmse", "order_error"))]
               for name, row in series.items() for arm in c.QUALITY))
        table(out, ["Regime", "Policy", *COLUMNS, *SERVE],
              ([name, arm, *outcome_cells(row["outcomes"][arm])]
               for name, row in series.items() for arm in c.QUALITY))


def render(report):
    lines = ["# Stage 4.3 · Berth mechanisms and forecast uncertainty", "",
             "**Development only.** The confirmation bank remains sealed. The 16 fresh days are "
             "14001–14016 and paired donors are 14901–14916. Each interval is an exploratory two-sided "
             "95% Student interval over paired whole days, conditional on the fitted policies, with no "
             "multiplicity correction. The chronological blocks contain eight days each.", "",
             "Costs are accrued seconds per entrant, 2W + V at 14,400 s. Lower is better. Core, BG and All "
             "weight cells equally. All is the primary all-passenger companion. Pooled weights by entrant count "
             "as a sensitivity. R is the completion fraction. The analysis averages the three fits 42–44 "
             "inside each day-cell before aggregating cells and days. Every difference uses matched traffic "
             "and demand. Counts and active bus hours are episode means.", "",
             "The [JSON report](panel4b_4c_report.json) contains the per-seed results, all paired estimates "
             "and compressed audit ledgers. No confirmation traffic was generated.", ""]
    render_b(lines, report["B"], report["coverage"]["B"])
    training, panel = (report["b2_regression"][k] for k in ("training", "panel"))
    lines += ["### Fast capacity regression", "",
              "A delayed entry reserves capacity until the atomic admission check, including when the "
              "mechanism ledger is disabled. Occupancy uses [arrival, departure). The four-launch "
              "0/20/30/71 s fixture peaks at two in both modes. The separate four-bus SUMO failure "
              "at tick 378 remains excluded.", "",
              f"Replays matched {training['teacher']:,} B=2 teacher episodes byte-for-byte on features "
              f"and labels and {training['validation']:,} saved validation costs exactly. "
              f"All {panel['recipients']:,} recipient rows and {panel['donors']:,} donor occupancy "
              "records matched, with zero cached result changes. The original generations and checksums "
              "are preserved in cache_inputs. The verification sources are in inputs.", ""]
    render_qualification(lines, report["multi_berth"])
    render_saturation(lines, report["saturation_checks"])
    render_c(lines, report["C"], report["coverage"]["C"], report["inputs"]["fits"])
    age.render(lines, report["age_sensitivity"], table)
    lines += ["## Phase 5 registration", "",
              "The [metadata-only contract](phase5_preregistration_contract.json) keeps the original BC pair, "
              "100-day budget, seven ordered one-sided tests, per-fit safety vetoes and native sentinels. "
              "The previous 90% stressed-power assurance is withdrawn. Release requires independent clearance "
              "and binding the future checkpoint hashes before access.", "",
              f"Contract file SHA-256 is `{report['contract_sha256']}`.", ""]
    return "\n".join(lines)


def write(report):
    raw = canonical(report) + b"\n"
    if len(raw) >= 15_000_000:
        raise ValueError(f"report too large at {len(raw)} bytes")
    md = render(json.loads(raw)).encode()
    DEST.with_suffix(".json").write_bytes(raw)
    DEST.with_suffix(".md").write_bytes(md)
    print("Report bytes", len(raw), "Markdown bytes", len(md), report["coverage"])


if __name__ == "__main__":
    write(build())
