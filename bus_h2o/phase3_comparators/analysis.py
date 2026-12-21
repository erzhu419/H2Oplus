"""Complete-panel validation and day-paired estimates for the development report."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
from scipy.stats import t
import torch

from bus_h2o.network_b_pilot1c.bind_round3e import CONTRACT_SHA256, REPORT_SHA256
from bus_h2o.network_b_pilot1c.checks import verify_training

from .d5_diagnostics import (ABLATIONS, B0, B1, FROZEN, M0, M1, PILOT, Portfolio, SEEDS,
                             SHUFFLE, SUPPORT, TREES)
from .native import _summary as native_summary
from .protocol_p3 import (ARTIFACTS, CELLS, DONOR_P3, FRESH_DEV_P3, LAYOUTS, OFFLINE_P3,
                          PARTITIONS, STRESS, VAL_P3)
from .screen import GROUPS, METRICS, jobs, signature

BLOCKS = {"Block 1": slice(0, 8), "Block 2": slice(8, 16), "Pooled": slice(None)}
STRATA = {"Broad": list(range(16)), "Stressed": [CELLS.index(c) for c in STRESS],
          **{f"H{c[0]}": [CELLS.index(c)] for c in STRESS}}
CHEAP = ("one_move_MPC_p4", "one_move_MPC_p8")
SAFE_REFERENCES = (M0, M1, *CHEAP, "own_skip6")
LEDGER = ("N_core", "N_background", "seconds_core", "seconds_background", "denials_core",
          "denials_background", "completed_core", "completed_background", "bus_seconds")
FIELDS = (*METRICS, "seconds_core", "seconds_background", "N_core", "N_background")


def packed(values):
    """Integer sufficient statistics for every outcome, in day-major, cell-minor order."""
    row = dict(zip(FIELDS, values))
    for tag in ("core", "background"):
        row["completed_" + tag] = row["R_" + tag] * row["N_" + tag]
    row["bus_seconds"] = row["bus_hours"] * 3600
    packed_row = [round(row[k]) for k in LEDGER]
    if any(abs(q - row[k]) > 1e-7 for q, k in zip(packed_row, LEDGER)):
        raise ValueError("non-integer service ledger")
    return packed_row


def read_panel(portfolio):
    """Reject duplicated, incomplete, mixed-manifest or stale group files."""
    panels, digests, headers = defaultdict(dict), {}, {}
    for group, arms in GROUPS.items():
        remaining = set(jobs(group))
        with (ARTIFACTS / (group + ".jsonl")).open() as f:
            headers[group] = json.loads(next(f))
            if headers[group] != signature(group, portfolio):
                raise ValueError(f"stale {group} source or training contract")
            for line in f:
                row = json.loads(line)
                d, c, layout, seed = row["day"], tuple(row["cell"]), row["layout"], row["seed"]
                key = group, d, c, layout, seed
                if key not in remaining or set(row["arms"]) != set(arms):
                    raise ValueError(f"unmatched day or policy in {group}")
                remaining.remove(key)
                i, j = FRESH_DEV_P3.index(d), CELLS.index(c)
                expected = DONOR_P3[i] if any(a.endswith(SHUFFLE) for a in arms) else None
                if expected != row["donor"]:
                    raise ValueError("wrong donor")
                digest = row["manifest_sha256"]
                if digest != digests.setdefault((layout, i, j), digest):
                    raise ValueError("unpaired manifest")
                for arm, metrics in row["arms"].items():
                    name = arm if seed is None else f"{arm}@{seed}"
                    if name not in panels[layout]:
                        panels[layout][name] = np.full((16, 16, len(FIELDS)), np.nan)
                    panels[layout][name][i, j] = [metrics[k] for k in FIELDS]
        if remaining:
            raise ValueError(f"missing {len(remaining)} {group} rows")
    ledger, manifests = {}, {}
    for layout, methods in panels.items():
        ledger[layout] = {}
        manifests[layout] = [digests[layout, i, j] for i in range(16) for j in range(16)]
        for arm, matrix in methods.items():
            if not np.isfinite(matrix).all():
                raise ValueError(f"missing {arm} outcomes")
            ledger[layout][arm] = [packed(v) for v in matrix.reshape(-1, len(FIELDS))]
    main = panels["coupled"]
    for arm in GROUPS["frozen"]:
        main[arm] = np.mean([main[f"{arm}@{s}"] for s in SEEDS], axis=0)
    return panels, dict(fields=LEDGER, by_layout=ledger, manifest_sha256=manifests, headers=headers)


@lru_cache(None)
def _critical(n, level):
    return float(t.ppf((1 + level) / 2, n - 1))


def ci(daily, level=.95):
    n = len(daily)
    mean = float(np.mean(daily))
    radius = float(_critical(n, level) * np.std(daily, ddof=1) / np.sqrt(n))
    return dict(mean=mean, low=mean - radius, high=mean + radius, days=n)


def cost(matrix, block, stratum):
    return matrix[BLOCKS[block]][:, STRATA[stratum], 0].mean(axis=1)


def performance(matrix, reference, block, stratum):
    selected = matrix[BLOCKS[block]][:, STRATA[stratum]]
    daily = selected.mean(axis=1)
    before = reference[BLOCKS[block]][:, STRATA[stratum]].mean(axis=1)
    # Passenger-pooled ratio is a separate estimand from the equal-cell mean of ratios.
    ratio = selected[..., -4:-2].sum() / selected[..., -2:].sum()
    return dict(outcomes={k: ci(daily[:, j]) for j, k in enumerate(METRICS)},
                paired_minus_reference={k: ci(daily[:, j] - before[:, j])
                                        for j, k in enumerate(METRICS)},
                passenger_pooled_Y_all=float(ratio))


def compare(tables, left, right, block, stratum):
    return ci(cost(tables[left], block, stratum) - cost(tables[right], block, stratum))


def placebo(tables, restricted, live, block, stratum):
    def delta(a, b):
        return cost(tables[a], block, stratum) - cost(tables[b], block, stratum)

    name, _, suffix = live.partition("@")
    shuffled = name + SHUFFLE + ("@" + suffix if suffix else "")
    differences = dict(live_gain=delta(restricted, live), shuffled_minus_live=delta(shuffled, live),
                       restricted_minus_shuffled=delta(restricted, shuffled))
    result = {}
    for key, values in differences.items():
        estimate = ci(values, .9)
        result[key] = dict(ci95=ci(values), ci90=estimate,
                           equivalent=estimate["low"] >= -1 and estimate["high"] <= 1)
    return result


def safety(tables, live, block):
    pairs = []
    for ref in SAFE_REFERENCES:
        harm = (tables[live] - tables[ref])[BLOCKS[block]].mean(axis=0)
        for cell, row in zip(CELLS, harm):
            pairs.append(dict(cell=cell, reference=ref, core=float(row[0]), background=float(row[1]),
                              core_pp=-100 * float(row[METRICS.index("R_core")]),
                              background_pp=-100 * float(row[METRICS.index("R_background")])))
    worst = {key: max(pairs, key=lambda r: r[key])
             for key in ("core", "background", "core_pp", "background_pp")}
    ok = all(r[k] <= (.1 if k.endswith("_pp") else 5) + 1e-12 for k, r in worst.items())
    return dict(passed=ok, worst=worst, by_cell=pairs)


def release(tables, block, suffix=""):
    def y(name, stratum="Broad"):
        return cost(tables[name], block, stratum)

    bc0, bc1 = B0 + suffix, B1 + suffix
    mpc_gain = ci(y(M0) - y(M1))
    placebo_cost = ci(y(M1 + SHUFFLE, "Stressed") - y(M1, "Stressed"))
    mechanism = dict(gain=mpc_gain, stress_shuffle=placebo_cost,
                     passed=mpc_gain["mean"] > 0 and placebo_cost["mean"] > 0)
    margins = {}
    for group in STRATA:
        gain = y(M0, group) - y(M1, group)
        raw = y(bc0, group) - y(bc1, group) - .8 * gain
        common = y(M0, group) - y(bc1, group) - .8 * gain
        margins[group] = dict(raw=ci(raw), common_reference=ci(common), mpc_gain=ci(gain))
    safeguards = safety(tables, bc1, block)
    gain, loss = ci(y(bc0) - y(bc1)), ci(y(bc1) - y(M1))
    beats = {name: ci(y(name) - y(bc1)) for name in CHEAP}
    pooled = margins["Stressed"]
    criteria = dict(positive_live_gain=gain["mean"] > 0, within_1s=loss["mean"] <= 1,
                    beats_p4=beats[CHEAP[0]]["mean"] > 0, beats_p8=beats[CHEAP[1]]["mean"] > 0,
                    raw=pooled["raw"]["mean"] >= 0, common=pooled["common_reference"]["mean"] >= 0,
                    safeguards=safeguards["passed"])
    return dict(mechanism=mechanism, bc=dict(gain=gain, loss=loss, improvement=beats, margins=margins,
                                            safeguards=safeguards, criteria=criteria,
                                            passed=all(criteria.values())))


def score(panels):
    main = panels["coupled"]
    outcome, contrasts, decisions, controls = {}, {}, {}, {}
    for block in BLOCKS:
        outcome[block], contrasts[block], controls[block] = {}, {}, {}
        decisions[block] = {str(s): release(main, block, "" if s == "mean" else f"@{s}")
                            for s in ("mean", *SEEDS)}
        for stratum in ("Broad", "Stressed"):
            outcome[block][stratum] = {arm: performance(matrix, main[M1], block, stratum)
                                       for arm, matrix in main.items()}
            pairs = [(M0, M1), (B0, B1)] + [(B0+f"@{s}", B1+f"@{s}") for s in SEEDS]
            effects = {b: placebo(main, a, b, block, stratum) for a, b in pairs}
            for a, b in (TREES, ("ArchB_L0", "ArchB_L1"), ("ArchB_drop_L0", "ArchB_drop_L1"),
                         ("RL0_hybrid", "RL1_hybrid"), ("L0_MPC_s5fix", "L_MPC_s5fix")):
                effects[b] = dict(live_gain=dict(ci95=compare(main, a, b, block, stratum)))
            effects["ablations_minus_live"] = {k: compare(main, k, B1, block, stratum)
                                               for k in ABLATIONS}
            contrasts[block][stratum] = effects
            controls[block][stratum] = {}
            for layout, methods in panels.items():
                controls[block][stratum][layout] = {
                    b: dict(placebo(methods, a, b, block, stratum),
                            arms={k: performance(methods[k], methods[b], block, stratum)
                                  for k in (a, b, b + SHUFFLE)})
                    for a, b in (SUPPORT[:2], SUPPORT[2:])}
    blocks = ("Block 1", "Block 2")
    decision = {label: all(decisions[block]["mean"][key]["passed"] for block in blocks)
                for label, key in (("mechanism", "mechanism"), ("bc_deployment", "bc"))}
    decision["bc_by_seed"] = {str(s): all(decisions[b][str(s)]["bc"]["passed"] for b in blocks)
                              for s in SEEDS}
    return dict(outcomes=outcome, contrasts=contrasts, release=decisions,
                both_blocks=decision, layouts=controls)


def build():
    torch.set_num_threads(1)
    frozen = verify_training(PILOT / "training.json")
    portfolio = Portfolio(GROUPS)
    report_digest = sha256((PILOT.parent / "pilot1c_report.json").read_bytes()).hexdigest()
    if report_digest != REPORT_SHA256 or portfolio.contract != CONTRACT_SHA256:
        raise ValueError("unexpected Round 3E report or encoder")
    original = json.loads((PILOT.parent / "pilot1c_report.json").read_text())
    weights = {r["checkpoint"]["file"]: r["checkpoint"]["sha256"]
               for run in original["training"] for key in ("offline", "online", "arch_b")
               for r in run[key]}
    if any(sha256((PILOT / k).read_bytes()).hexdigest() != v for k, v in weights.items()):
        raise ValueError("changed Round 3E weights")
    if any(r["checkpoints"] != s["checkpoints"]
           for r, s in zip(frozen["training"], original["training"])):
        raise ValueError("changed checkpoint selection")
    panels, ledger = read_panel(portfolio)
    native = json.loads((ARTIFACTS / "native.json").read_text())
    if native_summary(native["trials"]) != native["summary"] or native["contract_sha256"] != portfolio.contract:
        raise ValueError("stale native summary")
    for r in native["trials"]:
        i, j = FRESH_DEV_P3.index(r["day"]), CELLS.index(tuple(r["cell"]))
        k = r["arm"] + ("@42" if r["arm"] in FROZEN else "")
        if (r["manifest_sha256"] != ledger["manifest_sha256"]["coupled"][16*i+j] or
                packed([r["fast"][f] for f in FIELDS]) != ledger["by_layout"]["coupled"][k][16*i+j]):
            raise ValueError("native sentinels do not reproduce the fresh screen")
    latency = json.loads((ARTIFACTS / "latency.json").read_text())
    if any(row["contract_sha256"] != portfolio.contract for row in latency["processes"]):
        raise ValueError("latency contract mismatch")
    audit = dict(contract_sha256=portfolio.contract, encoder_contract=frozen["encoder_contract"],
                 training_sha256=frozen["training_sha256"], report_sha256=report_digest,
                 frozen_checkpoints=weights)
    return dict(protocol=dict(partitions=PARTITIONS, cells=CELLS, stressed=STRESS, layouts=LAYOUTS,
                              offline=OFFLINE_P3, validation=VAL_P3, forecast="link_one",
                              native_merge_priority=True, sealed_access=False),
                guard=audit, fit=portfolio.fit, native=native, latency=latency, ledger=ledger,
                **score(panels))
