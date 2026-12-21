"""Validate the frozen experiment and pool exact passenger and compute ledgers."""

import json
import re
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from bus_h2o.network_b_pilot1c import diagnostics
from . import evaluate as ev
from .audits import exact_parity
from .common import ARTIFACTS, FROZEN, Ledger, MAX_WORKERS, OFFLINE_SHA256, pilot_records
from .d3_transit_marl import CHECKS
from .protocol_rl import (
    CELLS, FRESH_DEV_BLOCK_1, FRESH_DEV_BLOCK_2, FRESH_DEV_P3, FRESH_PANEL_A,
    HIGHLIGHTS, MARL_EXTRA_TRAIN, OFFLINE, ONLINE, PARTITIONS, SEEDS, VAL_P3,
)
from .standard import BC, CAL, CQL, ENSEMBLE, IQL, PRETRAIN, QR, RLPD, UTD, WSRL
from .train import D3

SCORES = ("Y_core", "Y_background", "Y_all")
WEIGHTED = ("Y_core_weighted", "Y_background_weighted")
METRICS = (*SCORES, "denials_core", "denials_background", "R_core", "R_background", "bus_hours")
SLICES = {
    "pooled": (FRESH_DEV_P3, CELLS),
    "block1": (FRESH_DEV_BLOCK_1, CELLS),
    "block2": (FRESH_DEV_BLOCK_2, CELLS),
    "stressed": (FRESH_DEV_P3, HIGHLIGHTS),
    "block1_stressed": (FRESH_DEV_BLOCK_1, HIGHLIGHTS),
    "block2_stressed": (FRESH_DEV_BLOCK_2, HIGHLIGHTS),
    "H360_sigma75": (FRESH_DEV_P3, HIGHLIGHTS[:1]),
    "H600_sigma120": (FRESH_DEV_P3, HIGHLIGHTS[1:]),
    "H360_sigma75_all_loads": (FRESH_DEV_P3, tuple(c for c in CELLS if c[:2] == HIGHLIGHTS[0][:2])),
    "H600_sigma120_all_loads": (FRESH_DEV_P3, tuple(c for c in CELLS if c[:2] == HIGHLIGHTS[1][:2])),
}
AUDIT_FIELDS = ("critic_mape", "balanced_accuracy", "stationary_balanced_accuracy",
                "paired_mae", "stationary_paired_mae")
COMPARATORS = (*ev.PLANNERS, *FROZEN)


def pytest_result(log):
    """Only publish the test count from a single all-green pytest -q run."""
    result = re.fullmatch(
        r"(\d+) passed(?:, \d+ warnings?)? in ([\d.]+)s(?: \([\d:]+\))?",
        log.strip().split("\n")[-1].strip())
    if result is None or int(result[1]) <= 0:
        raise ValueError("Expected a passing Track 2 suite in diagnostics/artifacts/pytest.log")
    return dict(passed=int(result[1]), failed=0, wall_s=float(result[2]),
                log_sha256=sha256(log.encode()).hexdigest(),
                command="PYTHONPATH=. python -m pytest -q bus_h2o/phase3_rl/")


def totals(rows):
    return {k: sum(r[k] for r in rows) for k in ("vehicle_seconds", "decisions", "wall_s")}


def pool(rows):
    """Average core and background scores across paired cells as in Pilot 1C."""
    counts = {key: sum(r[key] for r in rows)
              for key in ("N_core", "N_background", "seconds_core", "seconds_background",
                          "completed_core", "completed_background", "denials_core", "denials_background")}
    result = {k: mean(r[k] for r in rows) for k in METRICS}
    result["Y_all_equal_cells"] = result["Y_all"]
    counts["seconds_all"] = counts["seconds_core"] + counts["seconds_background"]
    counts["N_all"] = counts["N_core"] + counts["N_background"]
    result["Y_all"] = counts["seconds_all"] / counts["N_all"]
    for group in ("core", "background"):
        result[f"Y_{group}_weighted"] = counts[f"seconds_{group}"] / counts[f"N_{group}"]
        result[f"R_{group}"] = counts[f"completed_{group}"] / counts[f"N_{group}"]
    return dict(result, cells=len(rows), totals=counts)


def _check_trial(row):
    for cohort in ("core", "background"):
        n, seconds, done, denied = (row[f"{k}_{cohort}"]
                                    for k in ("N", "seconds", "completed", "denials"))
        if (any(type(x) is not int or x < 0 for x in (n, seconds, done, denied))
                or not n or done > n or row["Y_" + cohort] != seconds / n
                or row["R_" + cohort] != done / n):
            raise ValueError(f"Incorrect {cohort} passenger ledger")
    if (row["Y_all"] != ((row["seconds_core"] + row["seconds_background"])
                         / (row["N_core"] + row["N_background"]))
            or row["bus_hours"] != row["vehicle_seconds"] / 3600):
        raise ValueError("Inconsistent all-passenger cost or bus-hours")


def read(func, *args):
    return json.loads(ev.path_for(func, args).read_text())


def summary(values):
    values = list(values)
    return dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else 0.)


def _fork_audit(arm, seed):
    raw, charges = {}, []
    for group, days in (("panel_a", FRESH_PANEL_A), ("block1", FRESH_DEV_BLOCK_1)):
        starts, forks = [], []
        for day, cell in product(days, HIGHLIGHTS):
            first, rows, resources = read(ev.audit_day, arm, seed, day, cell)
            if (len(first) != 2 or len(rows) != diagnostics.FORKS_PER_CELL
                    or any((r["day"], tuple(r["cell"])) != (day, cell) for r in first + rows)):
                raise ValueError("Incomplete audit")
            starts.extend(first)
            forks.extend(rows)
            charges.append(resources)
        raw[group] = diagnostics._summarize(starts, forks)
        if group == "panel_a" and arm == "RL1_hybrid":
            from bus_h2o.network_b_pilot1c.trainer import ARTIFACTS as pilot_dir
            reference = json.loads((pilot_dir / f"evaluation_{seed}.json").read_text())["audit"]
            for field in ("critic_rows", "fork_rows"):
                if raw[group][field] != reference[field]:
                    raise ValueError("Pilot fork audit mismatch")
    combined = diagnostics._summarize(
        [r for part in raw.values() for r in part["critic_rows"]],
        [r for part in raw.values() for r in part["fork_rows"]])
    raw["pooled"] = {k: v for k, v in combined.items() if not k.endswith("_rows")}
    return raw, dict(totals(charges), episodes=len(charges), prefix_replays=len(charges),
                     suffixes=combined["suffixes"], by_day_cell=charges)


def _check_training(record):
    arm = record["arm"]
    resources = record["resources"]
    stages = resources["stages"]
    details = record["details"]
    history = details["history"]
    selected = min(history, key=lambda step: step["validation"])
    if arm in D3:
        cap = int(arm.rsplit("_", 1)[1])
        end = details["episodes"]
        budget = (0, end)
        # Patience starts at the first validation checkpoint after the 72 prefix.
        stale, best = 0, float("inf")
        for row in history:
            if stale >= 2:
                raise ValueError("Continued past the D3 stopping point")
            if row["validation"] < best:
                stale, best = 0, row["validation"]
            elif row["episodes"] > 72:
                stale += 1
        if (not 72 <= end <= cap or cap != details["cap"] or history[-1]["episodes"] != end
                or [row["episodes"] for row in history] != [n for n in CHECKS if n <= end]
                or details["best_episode"] != selected["episodes"]
                or details["stopped_early"] != (end < cap) or end < cap and stale < 2):
            raise ValueError("D3 episode cap mismatch")
        updates = 4 * (stages["online"]["decisions"] // 256)
    elif arm.startswith("ArchA_"):
        budget = (48, 24)
        updates = 20900
        offline = min(details["offline"], key=lambda step: step["validation"])
        if (details["selected_alpha"] != offline["alpha"]
                or history[0]["validation"] != offline["validation"]
                or details["best_batch"] != selected["batch"]):
            raise ValueError("Intercept selection drift")
    else:
        if arm.startswith("SAC_"):
            budget = (0, 24 if arm.endswith("24") else 72)
        else:
            budget = (48, 0 if arm in (BC, IQL, CQL, CAL) else 24)
        online = stages["online"]["decisions"]
        pretraining = 2 if arm in (IQL, CQL, CAL, WSRL) else int(arm in (BC, ENSEMBLE, QR))
        updates = pretraining * PRETRAIN + (UTD * online if arm == RLPD else online // 4)
        if details["selected"] != selected or history[-1]["updates"] != updates:
            raise ValueError(f"Invalid standard RL checkpoint for {arm}")
    checks = len(details["history"]) + len(details.get("offline", []))
    if (tuple(stages[s]["episodes"] for s in ("offline", "online")) != budget
            or stages["validation"]["episodes"] != checks * len(VAL_P3)
            or selected["validation"] != details["validation"]
            or resources["gradient_updates"] != updates):
        raise ValueError(f"Invalid allocation or selection for {arm}")


def _aggregate(by_arm):
    aggregates = {}
    for arm, fits in by_arm.items():
        stats = {g: {m: summary(f["scores"][g][m] for f in fits) for m in METRICS + WEIGHTED}
                 for g in SLICES}
        # All fits see the same passengers. Divide the integer sums once to
        # avoid a second rounding of the already pooled per-seed costs.
        for group, metrics in stats.items():
            totals = [fit["scores"][group]["totals"] for fit in fits]
            for cohort in ("core", "background", "all"):
                sizes = [t[f"N_{cohort}"] for t in totals]
                if len(set(sizes)) != 1:
                    raise ValueError(f"Mismatched populations for {arm} on {group}")
                key = "Y_all" if cohort == "all" else f"Y_{cohort}_weighted"
                metrics[key]["mean"] = sum(t[f"seconds_{cohort}"] for t in totals) / sum(sizes)
        deltas = {}
        for ref in COMPARATORS:
            # Match stochastic fits by seed. The planners have a single fixed
            # realization per day-cell, shared across all three comparisons.
            pairs = [(f, by_arm[ref][i if ref in FROZEN else 0])
                     for i, f in enumerate(fits)] if arm not in ev.PLANNERS else [
                         (fits[0], b) for b in by_arm[ref]]
            deltas[ref] = {
                g: {m: summary(a["scores"][g][m] - b["scores"][g][m] for a, b in pairs)
                    for m in SCORES} for g in SLICES}
        aggregates[arm] = dict(scores=stats, difference_vs=deltas)
        if arm in ev.AUDIT_ARMS:
            aggregates[arm]["audit"] = {
                g: {m: summary(f["audit"][g][m] for f in fits) for m in AUDIT_FIELDS}
                for g in ("panel_a", "block1", "pooled")}
    return aggregates


def _native(winners):
    rows = []
    for job in product(winners, FRESH_DEV_BLOCK_1[:2], HIGHLIGHTS):
        row = read(ev.parity, *job)
        if ((row["arm"], row["day"], tuple(row["cell"])) != job
                or not row["exact"] or not exact_parity(row)):
            raise ValueError(f"Native parity failed for {job}")
        rows.append(row)
    if len(rows) != 12 or len(set(winners)) != 3:
        raise ValueError("Incomplete native comparison")
    return dict(arms=winners, selection="Minimum seed-42 VAL_P3 Y_core within each family, "
                                       "breaking ties by the listed candidate order",
                d4_candidates=ev.NATIVE_D4, d3_candidates=D3, trials=rows,
                episodes=len(rows), exact=sum(r["exact"] for r in rows),
                visit_differences=sum(r["different_visits"] for r in rows),
                passenger_differences=sum(r["different_passengers"] for r in rows),
                max_abs_delta_Y_core=max(abs(r["delta_Y_core"]) for r in rows))


def _check_latency(record):
    samples = np.asarray(record["samples_ns"])
    if (record["n"] != 1000 or samples.shape != (1000,) or samples.min() <= 0
            or record["unit"] != "ms" or record["batch_size"] != 1 or record["threads"] != 1
            or any(record[f"p{k}"] != np.percentile(samples / 1e6, k) for k in (50, 95, 99))):
        raise ValueError("Invalid single-thread CPU latency evidence")


def _record(arm, seed, training, native, hashes):
    fit = dict(arm=arm, seed=seed)
    if (arm, seed) in training:
        trained = training[arm, seed]
        _check_training(trained)
        if arm in D3 and arm.endswith("_240"):
            prefix = training[arm[:-4] + "_72", seed]
            details = trained["details"]
            if details["history"][:3] != prefix["details"]["history"]:
                raise ValueError("Mismatched 72-episode validation history")
            recovery = details.get("reconstruction")
            if recovery and (not recovery["verified"] or recovery["sha256"] != prefix["sha256"]):
                raise ValueError("Invalid D3 prefix reconstruction")
        fit["training"] = trained
        resources = trained["resources"]
    else:
        resources = Ledger().record()
        resources["wall_s"] = 0.
        if arm in FROZEN:
            past = next(t for t in pilot_records()["training"] if t["seed"] == seed)
            fit["pilot_checkpoint"] = past["checkpoints"][FROZEN[arm]]
    rows = [r for day in FRESH_DEV_P3 for r in read(ev.trial, arm, seed, day)]
    if [(r["day"], tuple(r["cell"])) for r in rows] != list(product(FRESH_DEV_P3, CELLS)):
        raise ValueError(f"Incomplete panel for {arm}")
    for r in rows:
        _check_trial(r)
        key = (r["day"], tuple(r["cell"]))
        if hashes.setdefault(key, r["manifest_sha256"]) != r["manifest_sha256"]:
            raise ValueError("Unpaired manifest hash")
    fit["scores"] = {
        g: pool([r for r in rows if r["day"] in days and tuple(r["cell"]) in cells])
        for g, (days, cells) in SLICES.items()}
    fit["trials"] = rows
    fit["latency_ms"] = read(ev.latency, arm, seed)
    _check_latency(fit["latency_ms"])
    evaluation = dict(totals(rows), episodes=len(rows),
                      reused_episodes=sum(bool(row.get("reused_from")) for row in rows))
    stages = dict(resources["stages"], evaluation=evaluation)
    if arm in ev.AUDIT_ARMS:
        fit["audit"], stages["fork_audit"] = _fork_audit(arm, seed)
    parity = [r for r in native["trials"] if (r["arm"], r["seed"]) == (arm, seed)]
    if parity:
        for run in parity:
            fast = next(r for r in rows if r["day"] == run["day"] and r["cell"] == run["cell"])
            if (fast["manifest_sha256"] != run["manifest_sha256"]
                    or any(fast[k] != v for k, v in ev.metrics(run["fast"]).items())
                    or fast["decisions"] != run["fast_decisions"]):
                raise ValueError("Native fast replay differs from frozen panel")
        stages["native"] = dict(totals(parity), episodes=len(parity))
        stages["native_fast_replay"] = dict(episodes=len(parity),
                                           **{k: sum(r["fast_" + k] for r in parity)
                                              for k in ("vehicle_seconds", "decisions")})
    fit["resources"] = dict(
        stages=stages, gradient_updates=resources["gradient_updates"],
        fit_and_selection_wall_s=resources["wall_s"],
        total_vehicle_seconds=sum(r["vehicle_seconds"] for r in stages.values()),
        total_decisions=sum(r["decisions"] for r in stages.values()),
        wall_s=resources["wall_s"] + sum(r.get("wall_s", 0.) for r in stages.values())
        + fit["latency_ms"]["wall_s"])
    return fit


def collect():
    tests = pytest_result((ARTIFACTS / "pytest.log").read_text())
    training = ev.frozen_records()
    ev.verify_panel(training)
    native = _native(ev.native_arms(training))
    hashes = {}
    fits = {arm: [] for arm in ev.ARMS}
    for arm, seed in ev.POLICIES:
        fits[arm].append(_record(arm, seed, training, native, hashes))
    if len(hashes) != 256 or len(set(hashes.values())) != 256:
        raise ValueError("Incomplete or duplicate fresh day-cell manifests")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(protocol=dict(
        workers=MAX_WORKERS, cpu=cpu, torch=torch.__version__, threads_per_worker=1,
        forecast="link_one", control_stops=ev.CONTROL_STOPS, native_merge_priority=True,
        training_seeds=SEEDS, cells=CELLS, highlights=HIGHLIGHTS, offline_sha256=OFFLINE_SHA256,
        prices=pilot_records()["prices"], allocation=dict(offline=OFFLINE, online=ONLINE,
                                                           extra=MARL_EXTRA_TRAIN, validation=VAL_P3),
        partitions={k: dict(n=len(v), first=v[0], last=v[-1]) for k, v in PARTITIONS.items()},
        source_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                       for p in sorted(Path(__file__).parent.glob("*.py"))}),
        paired_day_cells=len(hashes), fits=fits, aggregate=_aggregate(fits), native=native,
        pytest=tests)
