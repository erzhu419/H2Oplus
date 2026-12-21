"""Standalone reconciliation of Panel 4A. Optional raw-cache and exogenous tape checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gc
from itertools import product
import json
import math
from statistics import stdev

from . import panel4a as p
from . import report_panel4a as r
from bus_h2o.phase3_comparators import analysis as phase3
import numpy as np
from scipy.stats import t


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    require(math.isclose(a, b, rel_tol=0., abs_tol=1e-9), f"estimate mismatch {a} versus {b}")


def reconcile_gates(index, recorded):
    """Feed only the new integer ledgers to the original release tests."""
    require(tuple(map(p.recurring, phase3.CELLS)) == p.BRIDGE, "reference order changed")
    matrices = {}
    for arm in p.REFERENCE:
        for key in p.keys(arm):
            rows = []
            for d, cell in product(r.DAYS, p.BRIDGE):
                n, b, w, u, v, z, nc, nb, dc, db, sec, *_ = index[d, cell]["rows"][key]
                core, bg = 2*w+v, 2*u+z
                rows.append([core/n, bg/b, (core+bg)/(n+b), dc, db, dc+db, nc/n, nb/b, sec/3600])
            matrices[key] = np.array(rows).reshape(16, 16, 9)
        matrices[arm] = np.mean([matrices[k] for k in p.keys(arm)], axis=0)
    for block, seed in product(r.BLOCKS, ("mean", "42", "43", "44")):
        original = phase3.release(matrices, block, "" if seed == "mean" else "@" + seed)
        actual = recorded["blocks"][block][seed]
        require(actual["mechanism"] == original["mechanism"]["passed"] and
                actual["bc"] == original["bc"]["passed"] and
                actual["criteria"] == original["bc"]["criteria"], "release criteria changed")
        bc = original["bc"]
        stress = bc["margins"]["Stressed"]
        for k, source in (("mpc", original["mechanism"]["gain"]),
                          ("stress_shuffle", original["mechanism"]["stress_shuffle"]),
                          ("gain", bc["gain"]), ("loss", bc["loss"]),
                          ("p4", bc["improvement"][p.P4]), ("p8", bc["improvement"][p.P8]),
                          ("raw", stress["raw"]), ("common", stress["common_reference"])):
            for j, f in enumerate(("mean", "low", "high")):
                close(actual[k][j], source[f])
        for key, name in zip(("Y_core", "Y_bg", "R_core", "R_bg"),
                             ("core", "background", "core_pp", "background_pp")):
            close(actual["worst"][key]["harm"], bc["safeguards"]["worst"][name][name])


def independent_costs(index, results):
    """Check all cost means and paired intervals with scalar sums and daily t statistics."""
    # Two-sided .975 quantiles with 7 and 15 degrees of freedom.
    critical = {n: float(t.ppf(.975, n-1)) for n in (8, 16)}
    fields = r.COSTS + r.REC_COSTS

    @lru_cache(None)
    def components(d, c, arm, recovered):
        rows = index[d, c]["rows"]
        keys = p.keys(arm)
        offset = len(r.FIELDS) if recovered else 0
        core, bg = 0, 0
        for key in keys:
            n, b, wc, wb, vc, vb = rows[key][offset:offset+6]
            core += 2*wc+vc
            bg += 2*wb+vb
        return core, bg, n, b, len(keys)

    def daily(d, cells, arm, recovered):
        parts = [components(d, c, arm, recovered) for c in cells]
        k = len(cells)
        return (math.fsum(x/n/s for x, _, n, _, s in parts)/k,
                math.fsum(y/b/s for _, y, _, b, s in parts)/k,
                math.fsum((x+y)/(n+b)/s for x, y, n, b, s in parts)/k,
                math.fsum((x+y)/s for x, y, _, _, s in parts)/sum(n+b for _, _, n, b, _ in parts))

    checks = intervals = 0
    for name, cells, _ in r.groups():
        table = results[name]
        require(table["cells"] == list(map(list, cells)), "wrong group composition")
        over = r.split(cells)

        @lru_cache(None)
        def trajectory(arm, baseline=False):
            subset = [c._replace(mode="baseline") for c in cells] if baseline else cells
            return [daily(d, subset, arm, False) + (daily(d, subset, arm, True) if over else ())
                    for d in r.DAYS]

        for block, s in r.BLOCKS.items():
            n = len(r.DAYS[s])
            for arm, stats in table[block]["outcomes"].items():
                rows = trajectory(arm)[s]
                for j, key in enumerate(fields[:len(rows[0])]):
                    close(stats[key], math.fsum(day[j] for day in rows)/n)
                    checks += 1
            for contrast, stats in table[block]["paired"].items():
                if contrast.endswith(" vs baseline"):
                    a = contrast.split()[0]
                    left, right = trajectory(a)[s], trajectory(a, True)[s]
                else:
                    a, b = contrast.split(" - ")
                    left, right = trajectory(a)[s], trajectory(b)[s]
                for j, key in enumerate(fields[:len(left[0])]):
                    diff = [u[j]-v[j] for u, v in zip(left, right)]
                    mean = math.fsum(diff)/n
                    half = critical[n]*stdev(diff)/math.sqrt(n)
                    for v, expected in zip(stats[key], (mean, mean-half, mean+half)):
                        close(v, expected)
                    intervals += 1
        trajectory.cache_clear()
    components.cache_clear()
    return checks, intervals


def _verify_manifest(item):
    info, m, donor, extended = p.header(item["day"], p.Cell(*item["cell"]), item["generation"])
    require(info == item, "exogenous manifest or noise mismatch")
    del m, donor, extended
    gc.collect(0)


def native_overlap(index):
    """Cross-check all common Stage 4.1 SUMO sentinels without launching traffic."""
    previous = json.loads((p.DIAGNOSTICS / "stage41_physics_native_report.json").read_bytes())
    manifests = {item["manifest_sha256"]: item for item in index.values()}
    verified = 0
    for run in previous["scientific_evidence"]["native"]["records"]:
        for arm, trial in run["arms"].items():
            item = manifests.get(trial["manifest_sha256"])
            if item is None:
                continue
            key = p.keys(arm)[0]
            n, b, w, u, v, z, nc, nb, dc, db, sec, *_ = item["rows"][key]
            native = trial["native"]
            require(not trial["different_passengers"] and not trial["different_actions"]
                    and run["day"] == item["day"], "incompatible native overlap")
            for field, value in dict(accrued_Y_core=(2*w+v)/n, accrued_Y_all=(2*(w+u)+v+z)/(n+b),
                                     R_core=nc/n, R_bg=nb/b, denials_core=dc, denials_bg=db,
                                     queue_area_pax_s=w+u, active_bus_hours=sec/3600).items():
                close(native[field], value)
            verified += 1
    require(verified == 36, "incomplete Stage 4.1 overlap")
    return verified


def verify_manifests(ledger, workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected one to eight workers")
    headers = [{k: v for k, v in row.items() if k != "rows"} for row in ledger]
    with ProcessPoolExecutor(max_workers=workers, initializer=p.worker_init) as pool:
        for start in range(0, len(headers), 128):
            list(pool.map(_verify_manifest, headers[start:start+128]))
            gc.collect()


def audit(destination=r.DEST, cache=False, manifests=False, workers=8):
    p.worker_init()
    data = json.loads(destination.with_suffix(".json").read_bytes())
    inputs, ledger = data["inputs"], data["ledger"]
    if cache:
        _, frozen = p.frozen_inputs()
        require(frozen == data["verification_inputs"], "checkpoint, simulator or generation drift")
        require(ledger == r.read_ledgers(inputs), "integer rows differ from the raw JSONL files")
    require(r.protocol() == data["protocol"], "protocol mismatch")
    index = r.index_ledgers(ledger, p.digest(inputs))
    require(len(p.ANCHORS) == 9 and len(p.CUBE) == 18 and len(p.SHOULDER) == 9
            and len(p.CHALLENGE) == 14 and len(r.NOMINAL) == 27 and len(r.OVERLOAD) == 9
            and len(p.LADDER) == 36 and len(p.FIXED) == 6 and len(p.ASYNC) == 12
            and len(index) == 1264 and sum(len(v["rows"]) for v in index.values()) == 28816,
            "registered coverage mismatch")
    sentinels = native_overlap(index) if cache else None
    if manifests:
        verify_manifests(ledger, workers)
    rebuilt = r.calculate(inputs, ledger, data["verification_inputs"])
    require(rebuilt == data, "published summaries differ from integer reconstruction")
    reconcile_gates(index, rebuilt["release"])
    means, intervals = independent_costs(index, rebuilt["results"])
    markdown = r.render(rebuilt).encode("utf-8")
    require(markdown == destination.with_suffix(".md").read_bytes(), "Markdown byte mismatch")
    return dict(**rebuilt["coverage"], strata=len(rebuilt["results"]), cost_means=means,
                paired_intervals=intervals, release_checks=12, markdown_bytes=len(markdown),
                raw_cache=cache, regenerated_manifests=manifests, native_overlap=sentinels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="Also verify frozen inputs and raw JSONL")
    parser.add_argument("--manifests", action="store_true", help="Regenerate all exogenous manifests")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    print("PASS", json.dumps(audit(**vars(parser.parse_args())), sort_keys=True))
