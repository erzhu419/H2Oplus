"""Recompute published paired scores from integer ledgers, without weights or traffic."""

from hashlib import sha256
import json
from math import isclose
from statistics import mean, median, stdev

from scipy.stats import t

from .analysis import FIELDS, LEDGER, score
from .d5_diagnostics import SEEDS
from .latency import BASE, IDLE_LIMITS, METHODS, STARTS, WARM, quiet
from .native import _summary as native_summary
from .protocol_p3 import CELLS, FRESH_DEV_P3, LAYOUTS, PARTITIONS, STRESS
from .report import DESTINATION, render
from .screen import GROUPS

import numpy as np


def unpack(row):
    """Reconstruct an episode with no dependence on the original evaluator."""
    if len(row) != len(LEDGER) or any(type(x) is not int or x < 0 for x in row):
        raise ValueError("invalid service ledger")
    core, bg, c_seconds, b_seconds, c_denied, b_denied, c_done, b_done, bus_seconds = row
    if not (core and bg and core >= c_done and bg >= b_done):
        raise ValueError("invalid passenger counts")
    return (c_seconds / core, b_seconds / bg, (c_seconds + b_seconds) / (core + bg),
            c_denied, b_denied, c_denied + b_denied, c_done / core, b_done / bg,
            bus_seconds / 3600, c_seconds, b_seconds, core, bg)


def reconstruct(ledger):
    if tuple(ledger["fields"]) != LEDGER or set(ledger["by_layout"]) != set(LAYOUTS):
        raise ValueError("invalid layout coverage")
    matrices = {}
    for layout in LAYOUTS:
        required = set(GROUPS["support"])
        if layout == "coupled":
            for group in ("d0", "d1", "d2", "trees"):
                required.update(GROUPS[group])
            required.update(f"{arm}@{s}" for s in SEEDS for arm in GROUPS["frozen"])
        sha = ledger["manifest_sha256"][layout]
        if len(set(sha)) != len(sha) or len(sha) != 256:
            raise ValueError("missing or duplicated day-cell manifest")
        data = ledger["by_layout"][layout]
        if set(data) != required:
            raise ValueError("missing or unexpected arm")
        matrices[layout] = {}
        counts = None
        for arm, rows in data.items():
            if len(rows) != 256:
                raise ValueError("missing day-cells")
            if counts is None:
                counts = [r[:2] for r in rows]
            if counts != [r[:2] for r in rows]:
                raise ValueError("unpaired passenger census")
            x = np.array([unpack(r) for r in rows])
            matrices[layout][arm] = x.reshape(len(FRESH_DEV_P3), len(CELLS), len(FIELDS))
    main = matrices["coupled"]
    for arm in GROUPS["frozen"]:
        main[arm] = np.mean([main[f"{arm}@{s}"] for s in SEEDS], axis=0)
    return matrices


def audit_latency(bench, contract):
    samples = bench["processes"]
    if (bench["unit"] != "ms" or bench["starts"] != STARTS or bench["warm_per_start"] != WARM
            or set(bench["methods"]) != set(METHODS)
            or len(samples) != STARTS or [r["start"] for r in samples] != list(range(STARTS))
            or len({r["cpu"] for r in samples}) != 1):
        raise ValueError("incomplete pinned starts")
    quota, remainder = divmod(WARM, len(CELLS))
    counts = [quota] * (len(CELLS) - remainder) + [quota + 1] * remainder
    if "idle_check" in bench:
        idle = bench["idle_check"]
        if (idle["limits"] != IDLE_LIMITS or len(idle["preflight"]) != STARTS
                or not all(quiet(row, before_start=True) for row in idle["preflight"])
                or not all(quiet(row["sampling"], before_start=False) for row in samples)
                or any(r["start"] not in range(STARTS) or quiet(r["sampling"], before_start=False)
                       for r in idle["rejected"])):
            raise ValueError("inconsistent idle CPU evidence")
    for index, sample in enumerate(samples):
        usage = sample["sampling"]
        if (sample["threads"] != 1 or sample["contract_sha256"] != contract
                or sample["day"] != FRESH_DEV_P3[index % len(FRESH_DEV_P3)]
                or set(sample["methods"]) != set(METHODS)
                or set(sample["cells"]) != set(map(str, CELLS))
                or sorted(sample["cells"].values()) != counts
                or min(usage["cpu_ns"], usage["wall_ns"]) <= 0
                or not 0 <= usage["sibling_busy_ticks"] <= usage["sibling_total_ticks"]
                or usage["sibling_total_ticks"] > usage["other_total_ticks"]
                or not usage["sibling_busy_ticks"] <= usage["other_busy_ticks"] <= usage["other_total_ticks"]):
            raise ValueError("incomplete latency sampling")
    for arm in METHODS:
        entry = bench["methods"][arm]
        rows = [s["methods"][arm] for s in samples]
        if (any(r["n"] != WARM for r in rows) or entry["n"] != STARTS * WARM
                or entry["cold"] != median(r["cold"] for r in rows)
                or entry["cold_max"] != max(r["cold"] for r in rows)
                or entry["missed"] != sum(r["missed"] for r in rows)
                or entry["max"] != max(r["max"] for r in rows)):
            raise ValueError("invalid request counts or extrema")
        ratios = [s["methods"][arm]["p99"] / s["methods"][BASE]["p99"] for s in samples]
        margin = stdev(ratios) * t.ppf(.975, STARTS - 1) / STARTS**.5
        point = mean(ratios)
        if (not isclose(point, entry["ratio"]) or not isclose(point - margin, entry["ci95"][0])
                or not isclose(point + margin, entry["ci95"][1])
                or entry["faster"] != (point + margin < 1)):
            raise ValueError("invalid paired p99 limits")


def audit(report):
    protocol = report["protocol"]
    if (protocol["partitions"] != json.loads(json.dumps(PARTITIONS))
            or protocol["cells"] != list(map(list, CELLS)) or protocol["stressed"] != list(map(list, STRESS))
            or protocol["sealed_access"] or protocol["forecast"] != "link_one"
            or not protocol["native_merge_priority"]):
        raise ValueError("unexpected protocol")
    guard = report["guard"]
    contract = json.dumps(guard["encoder_contract"], sort_keys=True, separators=(",", ":")).encode()
    if sha256(contract).hexdigest() != guard["contract_sha256"]:
        raise ValueError("encoder contract mismatch")
    matrices = reconstruct(report["ledger"])
    for name, value in score(matrices).items():
        if report[name] != json.loads(json.dumps(value, allow_nan=False)):
            raise ValueError(f"summary mismatch in {name}")
    audit_latency(report["latency"], guard["contract_sha256"])
    native = report["native"]
    if (native["contract_sha256"] != guard["contract_sha256"]
            or native_summary(native["trials"]) != native["summary"] or not native["summary"]["passed"]):
        raise ValueError("native reconciliation failed")
    for row in native["trials"]:
        k = row["arm"] + ("@42" if row["training_seed"] else "")
        i, j = FRESH_DEV_P3.index(row["day"]), CELLS.index(tuple(row["cell"]))
        if (list(matrices["coupled"][k][i, j]) != [row["fast"][f] for f in FIELDS] or
                report["ledger"]["manifest_sha256"]["coupled"][16*i+j] != row["manifest_sha256"]):
            raise ValueError("sentinel differs from integer ledger")
    return sum(len(by_arm) * 256 for by_arm in report["ledger"]["by_layout"].values())


def audit_files(destination=DESTINATION):
    report = json.loads(destination.with_suffix(".json").read_bytes())
    count = audit(report)
    if destination.with_suffix(".md").read_bytes() != render(report).encode("utf-8"):
        raise ValueError("Markdown differs from the published JSON")
    return count


if __name__ == "__main__":
    count = audit_files()
    print(f"Verified {count:,} scored episodes, 32 SUMO sentinels, {STARTS} paired starts "
          "and byte-exact Markdown.")
