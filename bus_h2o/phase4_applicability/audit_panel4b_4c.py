"""Audit Stage 4.3 from the shipped evidence, optionally checking local raw caches."""

import argparse
import gc
from itertools import product
import json
import math
from statistics import mean, stdev

from . import age_sensitivity as age, multi_berth as mb, verify_b2
from . import panel4a as a, panel4b as b, panel4c as c, preregister_p5 as p5
from . import report_panel4a as ra, report_panel4b_4c as r

import numpy as np
from scipy.stats import t

# Independent t quantiles, df 7 and 15.
T = {n: float(t.ppf(.975, n-1)) for n in (8, 16)}


def require(test, what):
    if not test:
        raise ValueError(what)


def close(value, expected):
    require(math.isclose(value, expected, abs_tol=1e-9, rel_tol=0.), (value, expected))


def check_ci(record, values):
    require(len(record) == 3, "expected a mean and both CI endpoints")
    center = mean(values)
    delta = T[len(values)]*stdev(values)/math.sqrt(len(values))
    for x, y in zip(record, (center, center-delta, center+delta)):
        close(x, y)


def rows_for(index, day, design, label):
    """Resolve individual execution columns without the reporting reducers."""
    rows = index[day, design][1]
    if label in rows:
        return [rows[label]]
    return [rows[label+"@"+str(seed)] for seed in (42, 43, 44)]


def reference(rows):
    """Sum integer clocks across fits and divide by the common census once."""
    values = list(map(sum, zip(*(row[:14] for row in rows))))
    n, m, wc, wb, vc, vb, cc, cb, dc, db, seconds = values[:11]
    count = len(rows)
    return [(2*wc+vc)/n, (2*wb+vb)/m, (2*(wc+wb)+vc+vb)/(n+m), dc/count, db/count,
            cc/n, cb/m, seconds/(count*3600), (n+m)/count]


def daily(index, cells, label, mech=False):
    series = []
    for day in r.DAYS:
        rows = [rows_for(index, day, cell, label) for cell in cells]
        day_values = [reference(cell) for cell in rows]
        results = [sum(x)/len(x) for x in zip(*day_values)]
        pooled = sum(x[2]*x[8] for x in day_values) / sum(x[8] for x in day_values)
        values = results[:3] + [pooled] + results[3:8]
        if mech:
            values += [mean(row[k] for cell in rows for row in cell) for k in range(14, 19)]
        series.append(values)
    return np.array(series)


def outcome(record, data):
    for j, field in enumerate(r.METRICS + (r.MECH if data.shape[1] == 14 else ())):
        close(record[field], mean(data[:, j].tolist()))


def intervals(record, values):
    for name, sl in r.BLOCKS.items():
        for j, key in enumerate(r.COSTS):
            check_ci(record[name][key], values[sl, j].tolist())


def independent_b(index, data):
    checks = 0
    for label, shuffled, design in r.b_strata():
        for key, result in data["interactions"][label].items():
            arm, sep, seed = key.partition("@")
            alt = (arm + a.SHUFFLE if shuffled else b.PAIRS[arm]) + sep + seed
            # Sum all eight signed costs directly, independently of interaction().
            total = np.zeros((16, 9))
            for (f, berth), sign in zip(((0., 1), (.7, 1), (0., 4), (.7, 4)), (-1, 1, 1, -1)):
                cells = design[f, berth]
                total += sign*daily(index, cells, alt) - sign*daily(index, cells, key)
            intervals(result, total)
            checks += 12
        if label in data["ledger"]:
            for (f, berth), cells in design.items():
                entry = data["ledger"][label][f"f{f:g}/B{berth}"]
                all_values = {}
                for key, row in entry["outcomes"].items():
                    all_values[key] = daily(index, cells, key, True)
                    outcome(row, all_values[key])
                for key, delta in entry["gain"].items():
                    arm, sep, seed = key.partition("@")
                    alt = (arm + a.SHUFFLE if shuffled else b.PAIRS[arm]) + sep + seed
                    paired = all_values[alt] - all_values[key]
                    for j, field in enumerate(r.METRICS + r.MECH):
                        check_ci(delta[field], paired[:, j].tolist())
    return checks


def independent_errors(index, cells, label, record):
    ledgers = [[row[-1] for cell in cells for row in rows_for(index, day, cell, label)] for day in r.DAYS]
    for field in ("delivered", "dropped"):
        require(record[field] == sum(e[field] for day in ledgers for e in day), "message totals")
    for j in range(2):
        scores = record[str(j+1)]
        by_day = [[] for _ in range(3)]
        total = []
        for day in ledgers:
            summary = []
            for e in day:
                v = e["lead"][j]
                n, absolute, square, pairs, errors = v
                summary.append((absolute/n, math.sqrt(square/n), errors/pairs))
                total.append(v)
            for target, col in zip(by_day, zip(*summary)):
                target.append(mean(col))
        for field, values in zip(("mae", "rmse", "order_error"), by_day):
            check_ci(scores[field], values)
        n, absolute, square, pairs, errors = map(math.fsum, zip(*total))
        close(scores["pooled_mae"], absolute/n)
        close(scores["pooled_rmse"], math.sqrt(square/n))
        close(scores["pooled_order_error"], errors/pairs)
        require((scores["forecasts"], scores["pairs"], scores["errors"]) == (n, pairs, errors),
                "forecast or competing-service totals")


def independent_c(index, data):
    n_errors = 0
    for panel, scopes in data.items():
        physical = panel == "physical"
        for scope, series in scopes.items():
            for regime, result in series.items():
                k = float(regime) if physical else 1.
                cells = [c.Design(*cell[:4], k) for cell in c.GROUPS[scope]]
                prefix = "" if physical or regime == "clean" else regime+"/"
                values = {}
                for arm, row in result["outcomes"].items():
                    values[arm] = daily(index, cells, prefix+arm)
                    outcome(row, values[arm])
                    if not physical:
                        independent_errors(index, cells, prefix+arm, result["errors"][arm])
                        n_errors += 2
                if physical:
                    n, x, y, xx, yy, xy = map(sum, zip(*(index[d, cell][0]["clocks"]
                                                       for d, cell in product(r.DAYS, cells))))
                    v = result["clocks"]
                    require(v["n"] == n, "clock samples")
                    close(v["correlation"], (xy-x*y/n)/math.sqrt((xx-x*x/n)*(yy-y*y/n)))
                    close(v["var_sum"], (xx+yy+2*xy)/n-((x+y)/n)**2)
                    close(v["var_difference"], (xx+yy-2*xy)/n-((y-x)/n)**2)
                    for arm, row in result["frozen_minus_calibrated"].items():
                        intervals(row, values[arm.replace("_cal", "")]-values[arm])
                for arm, row in result["gain"].items():
                    live = arm.replace("_cal", "")
                    baseline = live.replace(a.M1, a.M0).replace(a.B1, a.B0)
                    intervals(row, values[baseline]-values[arm])
    return n_errors


def bridge(index):
    """Reconcile every prior cost column with the released Stage 4.2 ledger."""
    prior = json.loads(ra.DEST.with_suffix(".json").read_bytes())
    published = ra.index_ledgers(prior["ledger"], a.digest(prior["inputs"]))
    count = 0
    for (d, cell), (info, rows) in index.items():
        old = published[d, cell.origin]
        if cell.kappa == 1:
            require(old["manifest_sha256"] == info["manifest_sha256"], "different clean physical tape")
        for key in info["reused"]:
            require(rows[key][:14] == old["rows"][key], "different cached welfare")
            count += 1
    return count


def qualification(index, evidence):
    """Check the paired native replays against Panel 4B and independent signed costs."""
    rows = evidence["records"]
    require(len(rows) == len(set(mb.PLAN)) == 154, "native qualification coverage")
    require(evidence == dict(records=rows, **mb.summarize(rows)), "native contrast mismatch")
    for x, (day, design, policy) in zip(rows, mb.PLAN):
        info, ledgers = index[day, design]
        n, m, wc, wb, vc, vb = ledgers[policy][:6]
        require(x["manifest_sha256"] == info["manifest_sha256"] and x["passengers"] == n+m
                and x["fast"] == dict(core=[2*wc+vc, n], all=[2*(wc+wb)+vc+vb, n+m]),
                "native pair disagrees with scored fast episode")
        require(x["version"] == "SUMO 1.25.0" and x["visits"] == 1400 and 1 <= x["peak"] <= design.b
                and set(x["safety"]) == set(mb.native.CHECKS) and not any(x["safety"].values()),
                "unqualified SUMO run")
        require(not ledgers[policy][-3] and bool(ledgers[policy][14]) == (design.b == 1)
                and ledgers[policy][-4] == x["peak"] == min(design.b, 2),
                "changed parking exposure in the direct sample")
        for tag in mb.OUTCOMES:
            total, count = x["native"][tag]
            require(type(total) is int and total >= 0 and count == x["fast"][tag][1], "native totals")
        differences = list(x["differences"].values())
        require(0 <= x["different_actions"] <= x["different_visits"] <= x["visits"]
                and 0 <= x["different_clocks"] <= x["different_visits"]
                and max(differences) <= x["different_passengers"] <= min(n+m, sum(differences))
                and (x["different_passengers"] == 0) == (x["fast_digest"] == x["native_digest"])
                and (x["different_passengers"] or x["fast"] == x["native"]), "native difference counts")

    for restricted, live in mb.PAIRS:
        for tag, engine in product(mb.OUTCOMES, mb.ENGINES):
            daily = []
            for day in mb.DAYS:
                signed = []
                for x in rows:
                    _, _, _, p, f, capacity, _ = x["cell"]
                    if (x["day"] == day and p == 1 and capacity in (1, 4)
                            and x["key"] in (restricted, live)):
                        sign = 1 if (f, capacity) in ((.7, 1), (0., 4)) else -1
                        numerator, denominator = x[engine][tag]
                        signed.append((1 if x["key"] == restricted else -1)*sign*numerator/denominator)
                require(len(signed) == 8, "missing native corner")
                daily.append(math.fsum(signed))
            actual = evidence["interactions"][live][tag]
            close(actual["interaction"][engine], mean(daily))
            for record, value in zip(actual["daily"], daily):
                close(record["interaction"][engine], value)
    return len(rows)


def audit(cache=False, native=False):
    a.worker_init()
    raw = r.DEST.with_suffix(".json").read_bytes()
    require(len(raw) < 15_000_000, "JSON size")
    report = json.loads(raw)
    require(r.canonical(report)+b"\n" == raw and report["protocol"] == r.protocol(), "schema or duplicate keys")
    require(report["contract_sha256"] == p5.verify(archives=cache), "wrong Phase 5 contract SHA256")
    inputs = report["inputs"]
    frozen = inputs["panel4a"]
    require(frozen["contract_sha256"] == p5.ENCODER and frozen["training_sha256"] == p5.TRAINING,
            "incompatible Pilot binding")
    if cache:
        require(frozen == a.frozen_inputs()[1], "unverified deployment")
    require(inputs == c.inputs(frozen), "stale runner sources or fits")
    regression = report["b2_regression"]
    training = regression["training"]
    require(training["teacher"] == 144 and training["validation"] == 1152 and training["changed"] == 0
            and training["teacher_sha256"] == verify_b2.TEACHER_SHA256
            and training["validation_sha256"] == verify_b2.VALIDATION_SHA256
            and regression["rows_sha256"] == verify_b2.ROWS_SHA256
            and training["fast_sha256"] == frozen["source_sha256"]["phase4_applicability/fast.py"]
            and regression["panel"] == dict(reference=verify_b2.REFERENCE, generation=a.digest(b.inputs(frozen)),
                                            recipients=13056, donors=768, changes=[]), "B2 regression evidence")
    if cache:
        require(regression == verify_b2.receipts(frozen), "B2 regression cache drift")
    checks = {}
    for label, module, reduce in (("B", b, r.panel_b), ("C", c, r.panel_c)):
        current = module.inputs(frozen)
        binding = report["cache_inputs"][label]
        require(binding == current or a.digest(binding) == ra.ARCHIVED.get(a.digest(current)),
                "unverified ledger generation")
        data = r.decode(report["evidence"][label])
        if cache:
            require(data == r.read_cache(module, binding), "local cache mismatch")
        index, coverage = r.index_panel(module, data, a.digest(binding))
        require(coverage == report["coverage"][label], "coverage mismatch")
        require(reduce(index) == report[label], "estimates, paired CIs or diagnostics disagree")
        checks[label+"_scores"] = coverage["scored"]
        if module is b:
            verify_b2.check_panel_reference(index)
            checks["interaction_CIs"] = independent_b(index, report[label])
            checks["B2_guards"] = coverage["guarded_B2"]
            checks["native_qualification"] = qualification(index, report["multi_berth"])
            cases = report["saturation_checks"]
            expected = list(r.saturation_cases(index))
            require(len(cases) == len(expected) == coverage["saturated_runs"], "saturation coverage")
            for actual, item in zip(cases, expected):
                require({k: actual[k] for k in item} == item, "different saturation assignment")
                if "rejected" in actual:
                    require("berth capacity exceeded" in actual["rejected"] and "comparison" not in actual,
                            "inadmissible native score")
                else:
                    x = actual["comparison"]
                    require(x["version"] == "SUMO 1.25.0" and 1 <= x["peak"] <= 2 and not any(x["safety"].values())
                            and (x["different_passengers"] == 0) == (x["fast_digest"] == x["native_digest"]),
                            "native occupancy evidence")
            if native:
                require(mb.run() == report["multi_berth"]["records"], "different native qualification replay")
                require(cases == r.saturation_checks(index), "different native saturation replay")
            checks["native_probes"] = len(cases)
        else:
            checks["lead_summaries"] = independent_c(index, report[label])
            checks["Panel4A_matches"] = bridge(index)
            checks["age_clamped_pairs"] = age.audit(report["age_sensitivity"], index, frozen, cache)
        del data, index
        gc.collect()
    require(r.render(report).encode() == r.DEST.with_suffix(".md").read_bytes(), "Markdown drift")
    return dict(checks, json_bytes=len(raw), contract_sha256=report["contract_sha256"], local_cache=cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--native", action="store_true")
    print("PASS", audit(**vars(parser.parse_args())))
