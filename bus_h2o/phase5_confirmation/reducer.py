"""Paired traffic-day analysis. All safety decisions use unrounded integer totals."""

from math import sqrt
from statistics import median

import numpy as np
from scipy.stats import t

from .contract_gate import B0, B1, M0, M1, O4, REFS, SEEDS, STRESS
from .provenance import require

ENDPOINTS = ("Y_core", "Y_bg", "Y_all", "pooled_Y_all")
COUNTS = ("entrants", "W", "V", "completed", "waiting", "onboard", "denials")
TESTS = ("A(M0−M1)", "A(B0−B1)", "1+A(M1−B1)", "A(O4−B1)", "S(M0−M1)",
         "S(B0−B1−0.8M)", "S(M0−B1−0.8M)")


def interval(x, detail=False):
    x = np.asarray(x, dtype=float)
    require(x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all(), "invalid day vector")
    n = len(x)
    constant = bool(np.all(x == x[0]))
    avg = float(x[0] if constant else x.mean())
    sd = 0. if constant else float(x.std(ddof=1))
    half = float(t.ppf(.975, n-1)) * sd / sqrt(n)
    out = dict(mean=avg, lower=avg-half, upper=avg+half)
    if detail:
        out.update(days=x.tolist(), sd=sd, constant=constant,
                   quantiles=np.quantile(x, [0, .25, .5, .75, 1]).tolist(),
                   leave_one_out=((avg*n - x)/(n-1)).tolist())
    return out


def decision(bounds):
    prefix, adjusted = True, 0.
    for row in bounds:
        p = None if row["constant"] else float(t.sf(10 * row["mean"] / row["sd"], 99))
        adjusted = None if p is None or adjusted is None else max(adjusted, p)
        passed = row["lower"] > 0
        row.update(p=p, adjusted_p=adjusted, formal=prefix and passed, exploratory=not prefix)
        prefix = prefix and passed
    return bounds


def sequence(vectors):
    require(np.shape(vectors) == (7, 100), "primary census")
    return decision([interval(v, True) for v in vectors])


def limits(seconds, loss, n):
    require(all(type(x) is int for x in (seconds, loss, n)) and n > 0, "integer denominators")
    return seconds > 5*n, 1000*loss > n


def safety(accounts, cells):
    results = {}
    for label in ("portfolio", *map(str, SEEDS)):
        seeds = SEEDS if label == "portfolio" else (int(label),)
        rows = []
        for ref in REFS:
            for i, cell in enumerate(cells):
                for cohort in ("core", "bg"):
                    candidates = [accounts[f"{B1}@{s}"][cohort][:, i] for s in seeds]
                    a = np.sum(candidates, axis=(0, 1))
                    b = accounts[ref][cohort][:, i].sum(0) * len(seeds)
                    require(a[0] == b[0], "safety pairing")
                    n, gap, loss = int(a[0]), int(2*(a[1]-b[1]) + a[2]-b[2]), int(b[3]-a[3])
                    harm, completion = limits(gap, loss, n)
                    rows.append(dict(cell=list(cell), reference=ref, cohort=cohort, N_tot=n,
                                     S_gap=gap, comp_gap=loss, harm_s=gap/n, comp_loss_pp=100*loss/n,
                                     harm_veto=harm, completion_veto=completion,
                                     zero_core_loss=gap <= 0 if cohort == "core" else None))
        results[label] = dict(rows=rows, veto=any(x["harm_veto"] or x["completion_veto"] for x in rows),
                              strict_core=all(x["zero_core_loss"] is not False for x in rows),
                              worst_harm=max(rows, key=lambda x: x["harm_s"]),
                              worst_loss=max(rows, key=lambda x: x["comp_loss_pp"]))
    require(sum(len(r["rows"]) for r in results.values()) * 2 == 4928, "safety census")
    return results


def label(arm, fit=None, shuffle=False):
    return arm + (f"@{fit}" if fit is not None else "") + ("_shuffled" if shuffle else "")


def matrices(rows, days, cells):
    accounts, welfare, operations = {}, {}, {}
    keys = {(k[3], k[4], k[0] == "shuffle") for k in rows if k[0] != "donor" and k[5] == "fast"}
    for arm, fit, shuffle in sorted(keys):
        name = label(arm, fit, shuffle)
        table = [[rows["shuffle" if shuffle else "genuine", d, c, arm, fit, "fast",
                       d+900 if shuffle else None] for c in cells] for d in days]
        accounts[name], operations[name] = {}, {}
        ys, totals = [], []
        for cohort in ("core", "bg"):
            mat = np.array([[[r[cohort][v] for v in COUNTS] for r in day] for day in table], dtype=np.int64)
            accounts[name][cohort] = mat
            total = dict(zip(COUNTS, mat.sum((0, 1)).tolist()))
            total.update(R=total["completed"]/total["entrants"],
                         unserved=total["waiting"] + total["onboard"])
            operations[name][cohort] = total
            seconds = 2*mat[:, :, 1] + mat[:, :, 2]
            ys.append(seconds / mat[:, :, 0])
            totals.append(seconds)
        n = sum(mat[:, :, 0] for mat in accounts[name].values())
        combined = sum(totals) / n
        require(np.allclose(7*combined, 4*ys[0]+3*ys[1], rtol=0., atol=1e-9), "welfare identity")
        welfare[name] = np.stack([*ys, combined, combined])
        flat = [r for day in table for r in day]
        seconds = sum(r["bus_seconds"] for r in flat)
        operations[name].update(bus_seconds=seconds, bus_hours=seconds/3600,
                                peak_fleet=max(r["peak_fleet"] for r in flat),
                                service_failures=sum(sum(r["failures"].values()) for r in flat))
    return accounts, welfare, operations, n


def exact_contrasts(accounts, fit, stress, endpoint):
    """Keep daily numerators integral through fit and cell averaging, including the 4/5 margin."""
    cohorts = ("core", "bg") if endpoint.endswith("all") else (endpoint[2:],)
    seeds = SEEDS if fit is None else (fit,)
    n = sum(accounts[M0][tag][:, :, 0] for tag in cohorts)

    def seconds(arm):
        tables = [accounts[label(arm, s) if arm in (B0, B1) else arm][tag]
                  for tag in cohorts for s in seeds]
        return sum(2*table[:, :, 1] + table[:, :, 2] for table in tables)

    m0, m1, o4, b0, b1 = map(seconds, (M0, M1, O4, B0, B1))
    m = m0-m1
    vectors, means = [], []
    contrasts = (5*m, 5*(b0-b1), 5*(n*len(seeds)+m1-b1), 5*(o4-b1),
                 5*m, 5*(b0-b1)-4*m, 5*(m0-b1)-4*m)
    for index, x in enumerate(contrasts):
        cells = stress if index >= 4 else list(range(n.shape[1]))
        counts = n[:, cells]
        if endpoint == "pooled_Y_all":
            weights = 1
        else:
            weights = np.lcm.reduce(counts[0]) // counts
        denom = 5*len(seeds)*(counts*weights).sum(axis=1)
        nums = (x[:, cells]*weights).sum(axis=1)
        require(np.all(denom == denom[0]), "changing day denominator")
        vectors.append(nums/denom)
        means.append(int(nums.sum())/int(denom.sum()))
    return np.array(vectors), means


def retention_stats(accounts, fit, indices):
    seeds = SEEDS if fit is None else (fit,)
    counts = accounts[M0]["core"][0, indices, 0]
    scale = np.lcm.reduce(counts)

    def numerator(arm):
        total = 0
        for seed in seeds:
            block = accounts[label(arm, seed) if arm in (B0, B1) else arm]["core"][:, indices, :]
            total += int(((2*block[:, :, 1]+block[:, :, 2])*(scale//counts)).sum())
        return total

    a, b, x, y = map(numerator, (M0, M1, B0, B1))
    gap = a-b
    divisor = int(scale)*len(indices)*len(seeds)*100
    return dict(denominator=gap/divisor, sign=(gap > 0)-(gap < 0),
                raw_margin=(5*(x-y)-4*gap)/(5*divisor), common_margin=(5*(a-y)-4*gap)/(5*divisor),
                raw_ratio=(x-y)/gap if gap > 0 else None, common_ratio=(a-y)/gap if gap > 0 else None)


@np.errstate(divide="raise", invalid="raise", over="raise")
def analyze(rows, days, cells, mini=False):
    """Propagate numerical failures to the coordinator before any report can be published."""
    accounts, y, operations, n = matrices(rows, days, cells)
    stress = [cells.index(c) for c in STRESS]
    groups = dict(Broad=list(range(len(cells))), Stressed=stress, H360=stress[:1], H600=stress[1:])
    if not mini:
        groups["Other"] = [i for i, c in enumerate(cells) if c not in STRESS]
        for arm, shuffled in ((B0, False), (B1, False), (B1, True)):
            y[label(arm, None, shuffled)] = np.mean([y[label(arm, s, shuffled)] for s in SEEDS], axis=0)

    def aggregate(x, group):
        indices = groups[group]
        a = x[:, :, indices].mean(axis=2)
        weights = n[:, indices]
        a[3] = (x[3][:, indices] * weights).sum(axis=1)/weights.sum(axis=1)
        return a

    def summary(x, group):
        return dict(zip(ENDPOINTS, map(interval, aggregate(x, group))))

    out = dict(mode="development" if mini else "confirmation", operations=operations,
               welfare={k: summary(v, "Broad") for k, v in y.items()}, contrasts={},
               native={k: sum(r[k] for key, r in rows.items() if key[5] == "native")
                       for k in ("visits", "passengers", "opportunities")})
    out["native"]["episodes"] = sum(k[5] == "native" for k in rows)
    fits = (45,) if mini else (None, *SEEDS)
    for group in groups:
        table = out["contrasts"][group] = {}
        for arm, seed in [(M1, None)] + [(B1, s) for s in fits]:
            live, shuffled = label(arm, seed), label(arm, seed, True)
            restricted = M0 if arm == M1 else label(B0, seed)
            table[shuffled + " minus live"] = summary(y[shuffled]-y[live], group)
            if restricted in y:
                table[restricted + " minus shuffled"] = summary(y[restricted]-y[shuffled], group)
                table[restricted + " minus live"] = summary(y[restricted]-y[live], group)
        for ref in ((M0, M1, O4) if mini else REFS):
            student = label(B1, 45 if mini else None)
            table[ref + " minus " + student] = summary(y[ref]-y[student], group)
    if mini:
        return out

    screens = out["safety"] = safety(accounts, cells)
    out["scalar_checks"] = 4928
    out["deployment_veto"] = (any(x["veto"] for x in screens.values())
                              or any(x["service_failures"] for x in operations.values()))
    screens["overall_veto"] = out["deployment_veto"]

    def stressed(x):
        return aggregate(x, "Stressed")

    point, retention = {}, {}
    for fit in fits:
        key = "portfolio" if fit is None else str(fit)
        b0, b1 = y[label(B0, fit)], y[label(B1, fit)]
        exact = [exact_contrasts(accounts, fit, stress, ep) for ep in ENDPOINTS]
        d = np.stack([pair[0] for pair in exact], axis=1)
        require(np.allclose(d[5]-d[6], stressed(b0-y[M0]), atol=1e-9, rtol=0)
                and np.allclose(d[6], .2*d[4]-stressed(b1-y[M1]), atol=1e-9, rtol=0), "daily margins")
        if fit is None:
            out["primary"] = sequence(d[:, 0])
            out["companions"] = {name: [interval(v, True) for v in d[:, j]]
                                 for j, name in enumerate(ENDPOINTS) if j}
        else:
            values = exact[0][1]
            point[key] = dict(means=values, point_pass=min(values) > 0 and not screens[key]["veto"])
        retention[key] = {}
        for group in ("Stressed", "H360", "H600"):
            retention[key][group] = retention_stats(accounts, fit, groups[group])
    out.update(retention=retention, fits=point, point_passes=sum(x["point_pass"] for x in point.values()),
               failures=[k for k, v in point.items() if not v["point_pass"]], fit_summary=[])
    for values in zip(*(x["means"] for x in point.values())):
        out["fit_summary"].append(dict(median=median(values), minimum=min(values), maximum=max(values),
                                       worst=[str(s) for s, x in zip(SEEDS, values) if x == min(values)]))
    return out
