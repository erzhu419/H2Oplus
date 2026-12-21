"""Reconcile Stage 4.2 integer ledgers, paired day estimates and development reports."""

from collections import Counter
from itertools import product
import json
import math

from . import panel4a as p
from .panel4a import A0, A1, B0, B1, BS, D0, D1, FIX, LASK, M0, M1, MS, P4, P8, TREE
import numpy as np
from scipy.stats import t

DEST = p.DIAGNOSTICS / "panel4a_report"
DAYS = p.FRESH_DEV_P4
BLOCKS = {"Block 1": slice(0, 8), "Block 2": slice(8, 16), "Pooled": slice(0, 16)}
CRITICAL = {n: float(t.ppf(.975, n - 1)) for n in (8, 16)}
FIELDS = ("N_core", "N_bg", "W_core", "W_bg", "V_core", "V_bg", "completed_core",
          "completed_bg", "denials_core", "denials_bg", "bus_seconds", "berth_delay_s",
          "denied_people", "repeat_denied")
COSTS = ("Y_core", "Y_bg", "Y_all", "passenger_pooled_Y_all")
REC_COSTS = ("recovered_Y_core", "recovered_Y_bg", "recovered_Y_all",
             "recovered_passenger_pooled_Y_all")
SAFE = (M0, M1, P4, P8, "own_skip6")
NOMINAL = tuple(c for c in p.SURFACE if c.p != 1.4)
OVERLOAD = tuple(c for c in p.SURFACE if c.p == 1.4)

# Preserve original cache identities and row checksums. Only these exact pairs of
# verification and production bindings qualify for the Round 5 reconciliation.
# A and C run inline. B additionally requires the full B2 regression receipt.
ARCHIVED = {
    "f31879db77769ac43f9fbbbfe4e808cee5dc8f2467942f0c4cad8ff4c7765893":
        "32a9e047a5797a5829a5ac2789921c67b13f251058fa6d3558bd246f9dc12775",
    "3d6064ef0114b8376d1fc3aae2a95e9df86647372396e6b5695c80f7d01d81ea":
        "fa5c86658e9c77fa45eb38e8ee2ac65a8c6bd7d5856518c27c4c7df7c558139f",
    "3b08183759998256e97ccd1357811293ef6ec1c9a76a51c3bab4808dab576a80":
        "62e4623d32f79e7588fad56aaf27d42845561d2b4007eb09d06e1eb2e64d34a3",
}


def cache_inputs(folder, current):
    generation = p.digest(current)
    if (folder / generation).exists() or generation not in ARCHIVED:
        return current
    archived = json.loads((folder / ARCHIVED[generation] / "inputs.json").read_bytes())
    if p.digest(archived) != ARCHIVED[generation]:
        raise ValueError("changed historical cache binding")
    return archived


def pack(row):
    values = [row[f] for f in FIELDS]
    if "recovery" in row:
        rec = row["recovery"]
        values.extend(rec[f] for f in FIELDS)
        values.append(rec["clearance_time_s"])
    return values


def read_ledgers(inputs):
    generation = p.digest(inputs)
    folder = p.CACHE / generation
    if json.loads((folder / "inputs.json").read_text()) != inputs:
        raise ValueError("stale generation")
    ledger = []
    for path in sorted(folder.glob("*.jsonl")):
        with path.open() as stream:
            info = json.loads(next(stream))
        c = p.Cell(*info["cell"])
        if (c not in p.PLAN or info["day"] not in DAYS or info["generation"] != generation
                or path.stem != info["manifest_sha256"]):
            raise ValueError("unexpected cached manifest")
        rows = p.read_cache(path, info, p.PLAN[c])
        ledger.append(dict(info, rows={k: pack(rows[k]) for k in p.PLAN[c]}))
    return ledger


def census(c):
    load = 480 * c.h / 7200 if c.mode == "480" else 40 * c.p
    counts = [round(load * 4 * seconds / c.h) for seconds in (1800, 7200, 3600)]
    return [counts[1], counts[0] + counts[2]]


def validate_row(row, c):
    size = len(FIELDS)
    over = c.p == 1.4
    if len(row) != (2*size+1 if over else size):
        raise ValueError("wrong horizon")
    for start in ((0, size) if over else (0,)):
        values = row[start:start+size]
        if any(type(v) is not int or v < 0 for v in values) or values[:2] != census(c):
            raise ValueError("invalid integer ledger or unpaired census")
        n, b, _, _, _, _, nc, nb, dc, db, seconds, _, denied, repeat = values
        if (nc > n or nb > b or not seconds or denied > n+b or repeat > denied
                or denied+repeat > dc+db or (dc+db > 0) != (denied > 0)):
            raise ValueError("inconsistent service counts")
    if over:
        clear = row[-1]
        if (any(row[i+size] < row[i] for i in range(size)) or row[10+size] <= row[10]
                or (n+b == nc+nb) != (clear is not None)
                or clear is not None and (type(clear) is not int or not 0 <= clear < 5400)):
            raise ValueError("inconsistent recovery prefix or clearance")


def index_ledgers(ledger, generation):
    index, hashes = {}, set()
    for entry in ledger:
        c, d = p.Cell(*entry["cell"]), entry["day"]
        if (type(d) is not int or d not in DAYS or c not in p.PLAN or (d, c) in index
                or entry["generation"] != generation or set(entry["rows"]) != set(p.PLAN[c])):
            raise ValueError("unauthorized, incomplete or duplicated day-cell")
        shuffled = MS in p.PLAN[c]
        if entry["donor_day"] != (p.DONOR_P4[DAYS.index(d)] if shuffled else None):
            raise ValueError("wrong donor day")
        for key, required in (("manifest_sha256", True), ("donor_sha256", shuffled),
                              ("extended_sha256", c.p == 1.4)):
            h = entry[key]
            if required:
                if len(h) != 64 or len(bytes.fromhex(h)) != 32 or h in hashes:
                    raise ValueError("duplicate or invalid manifest digest")
                hashes.add(h)
            elif h is not None:
                raise ValueError("unexpected supplementary tape")
        for row in entry["rows"].values():
            validate_row(row, c)
        index[d, c] = entry
    if set(index) != set(product(DAYS, p.PLAN)):
        raise ValueError("incomplete registered panel")
    return index


def protocol():
    return dict(days=list(DAYS), donors=list(p.DONOR_P4), seeds=list(p.SEEDS),
                blocks={name: list(DAYS[s]) for name, s in BLOCKS.items()},
                cell_order=["headway_s", "sigma_s", "rho", "p", "mode"],
                designs={k: dict(cells=list(map(list, cs)), arms=list(arms))
                         for k, (cs, arms) in p.DESIGNS.items()},
                challenge_support={label(c): "reference" if c in p.BRIDGE else "out_of_support"
                                   for c in p.CHALLENGE},
                forecast="link_one", kappa=1, flexible_share=.7, berth_capacity=1,
                parking=False, signal_offsets_s=[17, 34, 51], jitter_bound_s=30,
                fixed_hourly_per_direction=480, published_riders_per_bus=40,
                original_horizon_s=14400, extended_horizon_s=19800,
                recovery=dict(departures_per_line=20, headway_s=180, hold_s=0, new_demand=0),
                primary="equal-cell Y_all", sensitivity="passenger_pooled_Y_all",
                interval=["mean", "low_95", "high_95"], unit="whole traffic day",
                fields=list(FIELDS), overload_suffix=[*("final_" + k for k in FIELDS), "clearance_time_s"],
                development_only=True)


def coverage(index):
    planned = sum(len(cs)*sum(len(p.keys(a)) for a in arms)*len(DAYS)
                  for cs, arms in p.DESIGNS.values())
    scored = sum(len(v["rows"]) for v in index.values())
    return dict(requested=planned, scored=scored, reused=planned-scored, manifests=len(index),
                bridge_day_cells=len(p.BRIDGE)*len(DAYS), surface_day_cells=len(p.SURFACE)*len(DAYS),
                donor_rollouts=sum(len(p.keys(MS)+p.keys(BS)) for v in index.values() if v["donor_day"]),
                recoveries=sum(len(v["rows"]) for v in index.values() if v["extended_sha256"]))


def split(cells):
    """Forbid mixed estimands at the point of reduction, including nested summaries."""
    if not cells or len(set(cells)) != len(cells) or len({c.p == 1.4 for c in cells}) != 1:
        raise ValueError("empty, repeated or mixed nominal and overload cells")
    return cells[0].p == 1.4


def label(c):
    return f"H{c.h}_s{c.sigma:g}_r{c.rho:g}_p{c.p:g}_{c.mode}"


def groups():
    """Every item is one balanced response table, with a fixed common arm set."""
    yield "bridge", p.BRIDGE, p.REFERENCE
    yield "stressed", p.STRESS, p.REFERENCE
    yield "non_stressed", tuple(c for c in p.BRIDGE if c not in p.STRESS), p.REFERENCE
    for c in p.STRESS:
        yield f"stressed/H{c.h}", (c,), p.REFERENCE
    for name, cells in (("nominal", NOMINAL), ("overload", OVERLOAD)):
        yield name, cells, p.CORE
        for c in cells:
            yield name + "/" + label(c), (c,), p.CORE
        anchors = tuple(c for c in p.CHALLENGE if c in cells)
        yield "challenge/" + name, anchors, p.CORE + p.SELECTED
        for c in anchors:
            yield "challenge/" + label(c), (c,), p.CORE + p.SELECTED
    for pressure in (.6, 1., 1.15):
        yield f"nominal/p{pressure:g}", tuple(c for c in NOMINAL if c.p == pressure), p.CORE
    for rho in (.5, 2., 5.):
        yield f"nominal/rho{rho:g}", tuple(c for c in NOMINAL if c.rho == rho), p.CORE
    for h in p.HEADWAYS:
        yield f"nominal/H{h}", tuple(c for c in NOMINAL if c.h == h), p.CORE
    for name, cells, arms in (("noise", p.LADDER, p.NOISE_ARMS), ("fixed", p.FIXED, p.FIXED_ARMS),
                              ("timing", p.ASYNC, p.ASYNC_ARMS)):
        for c in cells:
            yield name + "/" + label(c), (c,), arms
    for h, ratio in product(p.HEADWAYS, (0., .125, .2)):
        cells = tuple(c for c in p.LADDER if c.h == h and c.sigma == h*ratio)
        yield f"noise/H{h}_{ratio:g}", cells, p.NOISE_ARMS
    for h in p.HEADWAYS:
        yield f"fixed/H{h}", tuple(c for c in p.FIXED if c.h == h), p.FIXED_ARMS
    for mode in p.MODES:
        yield f"timing/{mode}", tuple(c for c in p.ASYNC if c.mode == mode), p.ASYNC_ARMS


def pairs(arms):
    contrasts = {f"{a} - {M1}": (a, M1) for a in arms if a != M1}
    for a, b in ((B0, B1), (D0, D1), (A0, A1), (BS, B1), (B0, BS), (M0, MS),
                 (TREE, B1), (P4, B1), (P8, B1), (A1, B1), (D1, B1), (LASK, B1)):
        if a in arms and b in arms:
            contrasts[f"{a} - {b}"] = (a, b)
    return contrasts


def series(values, over):
    """Convert seed × day × cell × integer column to day-cell estimands."""
    def metrics(offset):
        a = {name: values[..., i+offset] for i, name in enumerate(FIELDS)}
        n, b = a["N_core"], a["N_bg"]
        sc, sb = (2*a["W_" + g] + a["V_" + g] for g in ("core", "bg"))
        return dict(Y_core=sc/n, Y_bg=sb/b, Y_all=(sc+sb)/(n+b), S=sc+sb, N=n+b,
                    R_core=a["completed_core"]/n, R_bg=a["completed_bg"]/b,
                    denials_core=a["denials_core"], denials_bg=a["denials_bg"],
                    bus_hours=a["bus_seconds"]/3600, queue_area_pax_s=a["W_core"]+a["W_bg"],
                    unserved_core=n-a["completed_core"], unserved_bg=b-a["completed_bg"],
                    denied_people=a["denied_people"], repeat_denied=a["repeat_denied"],
                    any_core_denial=a["denials_core"] > 0, any_repeat_denial=a["repeat_denied"] > 0,
                    berth_delay_s=a["berth_delay_s"])

    a = metrics(0)
    if over:
        r = metrics(len(FIELDS))
        a.update(accrued_Y_core=a["Y_core"], accrued_Y_all=a["Y_all"],
                 final_R_core=r["R_core"], final_R_bg=r["R_bg"],
                 recovered_Y_core=r["Y_core"], recovered_Y_bg=r["Y_bg"], recovered_Y_all=r["Y_all"],
                 recovered_S=r["S"], residual_queue=r["unserved_core"]+r["unserved_bg"],
                 extra_bus_hours=r["bus_hours"]-a["bus_hours"],
                 clearance_time_s=values[..., -1], cleared_fraction=np.isfinite(values[..., -1]))
    return a


def reduce_series(data, s):
    result = {}
    for key, v in data.items():
        if key in ("S", "N", "recovered_S"):
            continue
        # A censored episode cannot be represented by a 0-second clearance.
        mean = v[:, s].mean(axis=0).mean(axis=1).mean()
        result[key] = float(mean) if math.isfinite(mean) else None
    for prefix in ("", "recovered_"):
        if prefix+"S" in data:
            result[prefix+"passenger_pooled_Y_all"] = float(
                data[prefix+"S"][:, s].sum() / data["N"][:, s].sum())
    return result


def ci(days):
    n = len(days)
    center = float(days.mean())
    radius = CRITICAL[n]*float(days.std(ddof=1))/math.sqrt(n)
    return [center, center-radius, center+radius]


def delta(a, b):
    """Subtract aligned day-cells first. Each day has the same passenger census."""
    out = {}
    for k in COSTS + REC_COSTS:
        if k.endswith("passenger_pooled_Y_all"):
            numerator = "recovered_S" if k.startswith("recovered_") else "S"
            if numerator in a:
                out[k] = (a[numerator]-b[numerator]).sum(axis=1)/a["N"].sum(axis=1)
        elif k in a:
            out[k] = (a[k]-b[k]).mean(axis=1)
    return out


def matrix(index, cells, arm):
    over = split(cells)
    raw = np.asarray([[[index[d, c]["rows"][k] for c in cells] for d in DAYS]
                      for k in p.keys(arm)], dtype=float)
    return series(raw, over)


def seed_mean(a):
    return {k: v.mean(axis=0) for k, v in a.items()}


def estimates(index, name, cells, arms):
    split(cells)
    values, daily = {}, {}
    for arm in arms:
        data = matrix(index, cells, arm)
        values[arm] = data
        if arm in p.MULTI:
            for i, k in enumerate(p.keys(arm)):
                values[k] = {f: x[i:i+1] for f, x in data.items()}
    means = {a: seed_mean(v) for a, v in values.items()}
    for key, (a, b) in pairs(arms).items():
        daily[key] = delta(means[a], means[b])
    if name.startswith("timing/") and cells[0].mode != "baseline":
        base = tuple(c._replace(mode="baseline") for c in cells)
        for a in arms:
            daily[a + " vs baseline"] = delta(means[a], seed_mean(matrix(index, base, a)))
    if name in ("bridge", "stressed", "non_stressed"):
        for seed in p.SEEDS:
            for a, b in ((B0, B1), (BS, B1), (D0, D1)):
                daily[f"{a}@{seed} - {b}@{seed}"] = delta(means[f"{a}@{seed}"], means[f"{b}@{seed}"])
    result = dict(cells=list(map(list, cells)))
    for block, s in BLOCKS.items():
        result[block] = dict(outcomes={a: reduce_series(data, s) for a, data in values.items()},
                             paired={k: {f: ci(days[s]) for f, days in diffs.items()}
                                     for k, diffs in daily.items()})
    return result


def gate(index, block, suffix):
    """Apply the Phase 3 point-estimate criteria on the unchanged reference design."""
    columns = [p.BRIDGE.index(c) for c in p.STRESS]
    s = BLOCKS[block]
    data = {a: seed_mean(matrix(index, p.BRIDGE, a)) for a in (*SAFE, MS, B0, B1)}
    if suffix:
        for a in (B0, B1):
            data[a] = {k: v[p.SEEDS.index(suffix)] for k, v in matrix(index, p.BRIDGE, a).items()}

    def diff(a, b, stress=False):
        x = (data[a]["Y_core"]-data[b]["Y_core"])[s]
        return (x[:, columns] if stress else x).mean(axis=1)

    mpc, placebo = ci(diff(M0, M1)), ci(diff(MS, M1, True))
    target = .8*diff(M0, M1, True)
    checks = dict(gain=ci(diff(B0, B1)), loss=ci(diff(B1, M1)), p4=ci(diff(P4, B1)),
                  p8=ci(diff(P8, B1)), raw=ci(diff(B0, B1, True)-target),
                  common=ci(diff(M0, B1, True)-target))
    worst = {}
    for field, mult in (("Y_core", 1), ("Y_bg", 1), ("R_core", -100), ("R_bg", -100)):
        harms = np.array([mult*(data[B1][field]-data[ref][field])[s].mean(axis=0) for ref in SAFE])
        i, j = np.unravel_index(harms.argmax(), harms.shape)
        worst[field] = dict(harm=float(harms[i, j]), ref=SAFE[i], cell=list(p.BRIDGE[j]))
    tests = dict(positive_live_gain=checks["gain"][0] > 0, within_1s=checks["loss"][0] <= 1,
                 beats_p4=checks["p4"][0] > 0, beats_p8=checks["p8"][0] > 0,
                 raw=checks["raw"][0] >= 0, common=checks["common"][0] >= 0,
                 safeguards=all(row["harm"] <= (5 if f.startswith("Y") else .1)+1e-12
                                for f, row in worst.items()))
    return dict(mechanism=mpc[0] > 0 and placebo[0] > 0, mpc=mpc, stress_shuffle=placebo,
                bc=all(tests.values()), criteria=tests, worst=worst, **checks)


def releases(index):
    rows = {block: {str(s or "mean"): gate(index, block, s) for s in (None, *p.SEEDS)}
            for block in BLOCKS}
    both = {k: all(rows[b]["mean"][k] for b in ("Block 1", "Block 2"))
            for k in ("mechanism", "bc")}
    both["seeds"] = [s for s in p.SEEDS if all(rows[b][str(s)]["bc"] for b in ("Block 1", "Block 2"))]
    return dict(blocks=rows, both=both)


def dispersion(index):
    out = {}
    for h, ratio in product(p.HEADWAYS, (0., .125, .2)):
        totals = Counter()
        for d in DAYS:
            counts = [index[d, c]["noise"] for c in p.LADDER if c.h == h and c.sigma == h*ratio]
            if not all(x == counts[0] for x in counts):
                raise ValueError("noise draws changed across demand cells")
            totals.update(counts[0])
        n = totals["n"]
        mean = totals["sum_s"]/n
        out[f"noise/H{h}_{ratio:g}"] = dict(n=n, bias_s=mean, clip_rate=totals["clipped"]/n,
            realized_sd_over_H=math.sqrt(totals["sum_s2"]/n-mean**2)/h,
            tie_rate=totals["tied_pairs"]/totals["pairs"])
    return out


def service_bounds(index):
    """Ranges are across individual runs, distinct from the seed-averaged costs."""
    rows = [row for d, c in product(DAYS, OVERLOAD) for row in index[d, c]["rows"].values()]
    cleared = [row[-1] for row in rows if row[-1] is not None]
    n = len(FIELDS)
    common_clearance = sum(len({row[-1] for row in index[d, c]["rows"].values()}) == 1
                           for d, c in product(DAYS, OVERLOAD))
    return dict(cleared=len(cleared), censored=len(rows)-len(cleared),
                same_clearance_day_cells=common_clearance,
                min_clearance_s=min(cleared, default=None), max_clearance_s=max(cleared, default=None),
                max_residual_queue=max(row[0]+row[1]-row[n+6]-row[n+7] for row in rows))


def calculate(inputs, ledger, verified):
    if inputs != verified and p.digest(inputs) != ARCHIVED.get(p.digest(verified)):
        raise ValueError("unverified ledger generation")
    index = index_ledgers(ledger, p.digest(inputs))
    results = {k: estimates(index, k, cells, arms) for k, cells, arms in groups()}
    return dict(protocol=protocol(), inputs=inputs, verification_inputs=verified,
                coverage=coverage(index), release=releases(index),
                noise=dispersion(index), service_bounds=service_bounds(index), results=results,
                ledger_sha256=p.digest(ledger), ledger=ledger)


def show(x):
    return "censored" if x is None else f"{x:.3f}"


def interval(triple):
    m, lo, hi = map(show, triple)
    return f"{m} [{lo}, {hi}]"


def stage(c):
    return "A1" if c in p.ANCHORS else "A2" if c in p.CUBE else "A3"


def render(report):
    results, release, counts = report["results"], report["release"], report["coverage"]
    lines = []

    def write(*paragraphs):
        for paragraph in paragraphs:
            lines.extend([paragraph, ""])

    def table(cols, rows):
        def row(values):
            lines.append("| " + " | ".join(map(str, values)) + " |")
        row(cols)
        row(["---"]*len(cols))
        for values in rows:
            if len(values) != len(cols):
                raise ValueError("malformed report row")
            row(values)
        lines.append("")

    def y(group, arm, field="Y_core", block="Pooled"):
        return results[group][block]["outcomes"][arm][field]

    def effect(group, a, b, field="Y_core", block="Pooled"):
        return results[group][block]["paired"][f"{a} - {b}"][field]

    def surface(c):
        return ("overload/" if c.p == 1.4 else "nominal/") + label(c)

    def verdict(ok):
        return "PASS" if ok else "FAIL"

    def welfare(group, arms):
        fields = (*COSTS, "denials_core", "denials_bg", "R_core", "R_bg", "bus_hours")
        table(["Controller", "Core", "Bg", "All", "Pax all", "Den C", "Den B", "R C", "R B", "Bus h"],
              [[a, *(f"{y(group, a, k):.5f}" if k.startswith("R_") else show(y(group, a, k))
                     for k in fields)] for a in arms])

    def tally(cells, a, b, field):
        values = [effect(surface(c), a, b, field)[0] for c in cells]
        return " / ".join(map(str, (sum(x > 0 for x in values), sum(x == 0 for x in values),
                                    sum(x < 0 for x in values))))

    both = release["both"]
    write("# Panel 4A · Fresh development evidence",
          f"**Bridge mechanism {verdict(both['mechanism'])} · BC seed mean {verdict(both['bc'])} · "
          f"{len(both['seeds'])}/3 BC seeds pass both blocks.** On the 27 nominal cells, live MPC saves "
          f"{interval(effect('nominal', M0, M1))} core seconds per passenger and the corresponding "
          f"BC gain is {interval(effect('nominal', B0, B1))}. "
          "Overload has a separate original horizon and fixed recovery comparison.",
          f"Days 14001–14008 and 14009–14016 form two equal blocks. The {counts['requested']:,} requested "
          f"evaluations used {counts['scored']:,} distinct manifest and controller pairs on "
          f"{counts['manifests']:,} recipient manifests. This reused {counts['reused']:,} evaluations. "
          f"Another {counts['donor_rollouts']:,} matched-origin donor runs on 14901–14916 supplied "
          "same-policy, same-seed rival histories strictly before each decision. "
          "All runs use inline B=1, parking off, flexible share 0.7, κ=1 and link_one. "
          "P2-3E-01 and the 12 published RL hashes were verified before deployment.",
          "Core and background costs are (2 × waiting + riding seconds) per entering passenger. "
          "**All** averages the combined cost per passenger within each day-cell with equal weights. "
          "**Pax all** divides total cost by total passengers. Denials count boarding events, R is "
          "the fraction completing and bus hours measure active service. Seeds 42, 43 and 44 are "
          "averaged inside each day-cell. Positive live gains mean restricted minus live cost. "
          "Other differences use the displayed order. Brackets give exploratory two-sided 95% "
          "Student-t intervals on paired whole-day differences, with 7 or 15 degrees of freedom.",
          "[JSON with integer ledgers](panel4a_report.json) includes every block, seed, cell, controller "
          "and paired cost interval. Each ledger row follows protocol.fields. Overload appends the same "
          "columns at the extended horizon and the time to last boarding. W and V are total waiting "
          "and riding seconds. No sealed or retired traffic is used for evaluation.",
          "## Benchmark bridge",
          "The recurring reference uses H360 with σ45/75 and H600 with σ75/120 at ρ0.5/2 and p0.6/1. "
          "Stressed comprises H360/75 and H600/120 at ρ0.5 and p1. The other 14 cells are reported "
          "separately. Every broad comparison uses the same 256 day-cells.")

    slices = [("bridge", b) for b in BLOCKS] + [("stressed", "Pooled"), ("non_stressed", "Pooled")]
    table(["Slice", "Controller", "Core", "Bg", "All", "Pax all"],
          [[b if g == "bridge" else g, arm, *(show(y(g, arm, k, b)) for k in COSTS)]
           for g, b in slices for arm in (M0, M1, B0, B1)])
    table(["Slice", "Live pair", "Core gain", "All gain", "Pax all gain"],
          [[b if g == "bridge" else g, arm,
            *(interval(effect(g, a, arm, k, b)) for k in ("Y_core", "Y_all", COSTS[-1]))]
           for g, b in slices for a, arm in ((M0, M1), (B0, B1), (D0, D1))])
    write("### Release checks",
          "The mechanism requires positive broad MPC gain and a positive stressed shuffled minus live "
          "gap. BC requires positive broad gain, at most 1 s loss to live MPC, and improvement over "
          "both one-move arms. On the two stress cells the BC gain and the restricted MPC minus BC "
          "gain must each cover 80% of the MPC gain. Each cell must limit harm to 5 s and 0.10 "
          "completion percentage points in each cohort against restricted and live MPC, both one-move "
          "arms and own_skip6. These are point-estimate tests applied to each block.")
    table(["Days", "MPC shuffled − live, stress", "Mechanism", "BC − MPC", "BC mean", "Seeds passing"],
          [[b, interval(v["mean"]["stress_shuffle"]), verdict(v["mean"]["mechanism"]),
            interval(v["mean"]["loss"]), verdict(v["mean"]["bc"]),
            f"{sum(v[str(s)]['bc'] for s in p.SEEDS)}/3"] for b, v in release["blocks"].items()])
    table(["Days / seed", "BC gain", "Raw margin", "Common margin", "Failed BC criteria"],
          [[b + " / " + seed, interval(r["gain"]), interval(r["raw"]), interval(r["common"]),
            ", ".join(k for k, ok in r["criteria"].items() if not ok) or "none"]
           for b, rows in release["blocks"].items() for seed, r in rows.items()])
    write("### Bridge continuity and comparator gaps",
          f"Across the two stressed cells ArchB minus live BC is {show(effect('stressed', A1, B1)[0])} "
          f"for core riders, {show(effect('stressed', A1, B1, 'Y_bg')[0])} for background riders and "
          f"{show(effect('stressed', A1, B1, 'Y_all')[0])} for all riders with equal cell weights. "
          "The two headways below show whether this reversal holds against live MPC.")
    table(["Slice", "Difference", "Core", "All", "Pax all"],
          [[g, f"{a} − {b}", *(interval(effect(g, a, b, k)) for k in ("Y_core", "Y_all", COSTS[-1]))]
           for g in ("bridge", "stressed", "non_stressed", "stressed/H360", "stressed/H600")
           for a, b in ((A1, M1), (A1, B1), (TREE, M1), (TREE, B1), (FIX, M1), (MS, M1), (BS, B1))])
    welfare("bridge", p.REFERENCE)

    write("## Nominal applicability · 27 cells",
          "The registered sequence starts with eight corners and the H360, ρ2, p1 center (A1). "
          "A2 adds the 18 remaining cube cells. A3 adds nine p1.15 cells. All use σ/H = 0.20. "
          "The four A1 and five A2 overload cells appear only in the overload section.",
          "### Pooled nominal outcomes")
    welfare("nominal", p.CORE)
    write("### Live gains by pressure",
          "Each row compares identical day-cells. The third pair uses the two masks of the "
          "replicated Phase 4 dropout student.")
    table(["p", "Live arm", "Core gain", "All gain", "Pax all gain"],
          [[pressure, b, *(interval(effect(g, a, b, field)) for field in ("Y_core", "Y_all", COSTS[-1]))]
           for pressure, g in (("0.6", "nominal/p0.6"), ("1", "nominal/p1"),
                               ("1.15", "nominal/p1.15"), ("Nominal", "nominal"))
           for a, b in ((M0, M1), (B0, B1), (D0, D1))])
    write("### Headway and demand composition",
          "Each marginal averages nine nominal cells. ρ is the through-to-local demand ratio. "
          "The last column compares live BC with live MPC on the primary all-passenger measure.")
    table(["Slice", "MPC gain C", "MPC gain All", "BC gain C", "BC gain All", "BC − MPC All"],
          [[tag, *(interval(effect("nominal/"+tag, a, b, f)) for a, b in ((M0, M1), (B0, B1))
                   for f in ("Y_core", "Y_all")), interval(effect("nominal/"+tag, B1, M1, "Y_all"))]
           for tag in ("H180", "H360", "H600", "rho0.5", "rho2", "rho5")])
    write("### Sign counts by pressure",
          "Each entry counts positive / zero / negative paired point estimates over nine cells. "
          "A negative BC − MPC difference favors BC.")
    table(["p", "MPC gain C", "MPC gain All", "BC gain C", "BC gain All", "BC − MPC C", "BC − MPC All"],
          [[pressure, *(tally([c for c in NOMINAL if c.p == pressure], a, b, field)
                        for a, b in ((M0, M1), (B0, B1), (B1, M1))
                        for field in ("Y_core", "Y_all"))]
           for pressure in (.6, 1., 1.15)])
    write("### Cell map",
          "The first two costs are live MPC. Core gains include paired intervals. All gains and "
          "the final three columns are point estimates. The one-move and merge gaps use core cost.")
    for pressure in (.6, 1., 1.15):
        write(f"#### p = {pressure:g}")
        table(["Stage", "H", "ρ", "Core", "All", "MPC gain C", "All", "BC gain C", "All",
               "BC − MPC C", "p8 − MPC", "Merge − MPC"],
              [[stage(c), c.h, c.rho, show(y(g, M1)), show(y(g, M1, "Y_all")),
                *(v for a, b in ((M0, M1), (B0, B1)) for v in
                  (interval(effect(g, a, b)), show(effect(g, a, b, "Y_all")[0]))),
                *(show(effect(g, a, M1)[0]) for a in (B1, P8, LASK))]
               for c in NOMINAL if c.p == pressure for g in [surface(c)]])
    worst = max(p.SHOULDER, key=lambda c: y(surface(c), M1, "denials_core"))
    shoulder = "nominal/p1.15"
    write("### Shoulder service at 46 riders per bus",
          f"Live MPC sees at least one core denial on {100*y(shoulder, M1, 'any_core_denial'):.1f}% "
          f"of the 144 shoulder day-cells. The largest mean is {show(y(surface(worst), M1, 'denials_core'))} "
          f"events at H{worst.h}, ρ{worst.rho:g}. At least one rider experiences repeated denials in "
          f"{100*y(shoulder, M1, 'any_repeat_denial'):.1f}% of these day-cells. Mean unfinished core demand is "
          f"{show(y(shoulder, M1, 'unserved_core'))} riders.",
          "The table separates denial events, riders denied at least twice, unfinished passengers "
          "and simulated bus approach delay. Repeated denials indicate queues persisting across "
          "eligible departures. Approach delay includes berth clearance and merge yielding. "
          "It cannot by itself establish physical spillback to an upstream junction.")
    table(["H", "ρ", "Arm", "Den C", "Den B", "Repeat riders", "Unserved C", "Unserved B", "Delay bus s"],
          [[c.h, c.rho, a, *(show(y(surface(c), a, k)) for k in ("denials_core", "denials_bg",
            "repeat_denied", "unserved_core", "unserved_bg", "berth_delay_s"))]
           for c in p.SHOULDER for a in (M1, B1)])

    write("## Structural overload · p = 1.4 only",
          "### Original horizon at 14,400 s",
          "Demand is 56 riders per 50-seat bus. The following accrued costs include waiting through "
          "the horizon. Queue area is the integral of the waiting population in passenger-seconds.")
    welfare("overload", p.CORE)
    table(["Controller", "Unserved C", "Unserved B", "Queue area", "Repeat riders"],
          [[a, *(show(y("overload", a, k)) for k in ("unserved_core", "unserved_bg",
                                                      "queue_area_pax_s", "repeat_denied"))] for a in p.CORE])
    bounds = report["service_bounds"]
    write("### Common no-demand recovery",
          f"All {counts['recoveries']:,} overload evaluations, including challenges, continue from the "
          "drained original state. Each of four lines adds 20 zero-hold departures at H180. The "
          "second carrier starts 90 s later. The common endpoint is 19,800 s. Clearance measures "
          "seconds after 14,400 until the last boarding. Any remaining queue censors this time.",
          f"Across individual evaluations, {bounds['cleared']:,} cleared and {bounds['censored']:,} "
          f"were censored. The largest final queue was {bounds['max_residual_queue']} riders. "
          f"Observed clearances ranged from {bounds['min_clearance_s']} to {bounds['max_clearance_s']} s. "
          f"All tested controllers had the same clearance time in "
          f"{bounds['same_clearance_day_cells']} of 144 overload day-cells.")
    table(["Arm", "Clear s", "Extra bus h", "Final R C", "Final R B", "Queue", "Core", "Bg", "All", "Pax all"],
          [[a, *(show(y("overload", a, k)) for k in ("clearance_time_s", "extra_bus_hours", "final_R_core",
            "final_R_bg", "residual_queue", *REC_COSTS))] for a in p.CORE])
    write("Recovery costs include further waiting and riding after the original cutoff. "
          "Compare controllers within the same horizon. The paired gains below use restricted "
          "minus live cost.")
    table(["Live arm", "Accrued core", "Recovered core", "Accrued all", "Recovered all"],
          [[b, *(interval(effect("overload", a, b, f))
                 for f in ("Y_core", "recovered_Y_core", "Y_all", "recovered_Y_all"))]
           for a, b in ((M0, M1), (B0, B1), (D0, D1))])
    table(["Stage", "H", "ρ", "MPC unserved C", "B", "Clear s", "Final queue", "MPC gain C",
           "Recovered gain C", "BC gain C", "Recovered gain C"],
          [[stage(c), c.h, c.rho, *(show(y(g, M1, k)) for k in ("unserved_core", "unserved_bg",
            "clearance_time_s", "residual_queue")), *(show(effect(g, a, b, k)[0])
            for a, b in ((M0, M1), (B0, B1)) for k in ("Y_core", "recovered_Y_core"))]
           for c in OVERLOAD for g in [surface(c)]])

    write("## Selected challenges · frozen out-of-support generalization",
          "The 14 cells are A1, all three ρ0.5 shoulders and the H360/72 and H600/120 stress anchors "
          "at ρ0.5, p1. These are frozen generalization checks. H180, ρ5, σ72 and pressure above 1 "
          "extend beyond the recurring reference support. ‘Ref’ marks exact reference cells and "
          "‘Out’ marks all other triples with their registered noise. There is no retuning. Shuffled MPC and BC "
          "use their own live counterparts as references. Other rows use live MPC.")
    for tag, title in (("nominal", "Ten nominal anchors"), ("overload", "Four overload anchors")):
        g = "challenge/" + tag
        write("### " + title)
        table(["Controller", "Core", "All", "Pax all", "Δ core", "Δ All"],
              [[a, *(show(y(g, a, k)) for k in ("Y_core", "Y_all", COSTS[-1])),
                *(interval(effect(g, a, ref, k)) for k in ("Y_core", "Y_all"))]
               for a in (B1, A1, *p.SELECTED) for ref in [B1 if a == BS else M1]])
        write("Core differences by anchor use live MPC as reference except for the final two "
              "columns, which show the ArchB live gain and the BC shuffle penalty.")
        table(["H", "ρ", "p", "Support", "Tree", "s5fix", "WSRL", "IQL", "WangSun", "Li",
               "MPC shuffle", "ArchB gain", "BC shuffle"],
              [[c.h, c.rho, c.p, "Ref" if c in p.BRIDGE else "Out",
                *(show(effect(group, a, M1)[0]) for a in (TREE, FIX, *p.RL, MS)),
                show(effect(group, A0, A1)[0]), show(effect(group, BS, B1)[0])]
               for c in p.CHALLENGE if (c.p == 1.4) == (tag == "overload")
               for group in ["challenge/" + label(c)]])
        if tag == "overload":
            table(["Controller", "Clear s", "Extra bus h", "Final queue", "Recovered core", "Recovered all"],
                  [[a, *(show(y(g, a, k)) for k in ("clearance_time_s", "extra_bus_hours",
                    "residual_queue", "recovered_Y_core", "recovered_Y_all"))] for a in p.SELECTED])

    write("## Dimensionless noise ladder",
          "Each row averages the four ρ × p cells at that headway. Dispersion is the population SD "
          "of the realized two-link delay divided by H. Bias is mean signed delay. Clipping counts "
          "rounded draws changed by a bound. Tie rate is the fraction of unordered core-launch pairs "
          "on the same day with equal realized residuals. Shared traffic draws count once.")
    table(["H", "σ", "SD/H", "Clip %", "Bias s", "Tie %", "MPC C", "All", "Gain C", "BC C", "All", "Gain C"],
          [[h, h*r, f"{n['realized_sd_over_H']:.5f}", show(100*n["clip_rate"]), show(n["bias_s"]),
            show(100*n["tie_rate"]), *(v for a, b in ((M0, M1), (B0, B1)) for v in
                (show(y(g, b)), show(y(g, b, "Y_all")), interval(effect(g, a, b))))]
           for h, r in product(p.HEADWAYS, (0., .125, .2)) for g in [f"noise/H{h}_{r:g}"]
           for n in [report["noise"][g]]])
    write("## Fixed 480 riders per hour per direction",
          "The two lines share the hourly volume. It overrides pressure at 12, 24 and 40 riders per bus. "
          "The published prior remains 40 riders per bus for every controller. σ/H = 0.20.")
    table(["H", "ρ", "Riders/bus", "MPC C", "All", "Gain C", "BC C", "All", "Gain C", "ArchB All"],
          [[c.h, c.rho, c.h//15, *(v for a, b in ((M0, M1), (B0, B1)) for v in
            (show(y(g, b)), show(y(g, b, "Y_all")), interval(effect(g, a, b)))), show(y(g, A1, "Y_all"))]
           for c in p.FIXED for g in ["fixed/" + label(c)]])
    write("## Asynchronous signals and feeder jitter",
          "All timing cells use p1. The signal offsets are 17, 34 and 51 s. Each feeder batch shifts "
          "by a uniform integer in [−30, 30] s. Δ baseline is the paired change in core cost for "
          "the same live arm against its unperturbed day. The gain columns compare information sets.")
    table(["H/σ", "ρ", "Mode", "MPC C", "All", "Gain C", "Δ baseline", "BC C", "All", "Gain C", "Δ baseline"],
          [[f"{c.h}/{c.sigma:g}", c.rho, c.mode, *(v for a, b in ((M0, M1), (B0, B1)) for v in
            (show(y(g, b)), show(y(g, b, "Y_all")), show(effect(g, a, b)[0]),
             "—" if c.mode == "baseline" else interval(results[g]["Pooled"]["paired"][b+" vs baseline"]["Y_core"])))]
           for c in p.ASYNC for g in ["timing/" + label(c)]])
    return "\n".join(lines)


def main():
    p.worker_init()
    _, verified = p.frozen_inputs()
    inputs = cache_inputs(p.CACHE, verified)
    report = calculate(inputs, read_ledgers(inputs), verified)
    markdown = render(report)
    DEST.with_suffix(".json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False)+"\n")
    DEST.with_suffix(".md").write_text(markdown)
    print(report["coverage"])


if __name__ == "__main__":
    main()
