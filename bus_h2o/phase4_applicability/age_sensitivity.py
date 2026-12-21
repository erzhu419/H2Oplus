"""Reconcile noisy BC token ages and paired, closed-loop age-floor replays."""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
from statistics import mean

from . import age_replay as replay, panel4a as a, report_panel4a as ra

STRESS = tuple(c for c in replay.PLAN if c.origin in a.STRESS)
SCOPES = {"Broad": tuple(replay.PLAN), "Stressed": STRESS, **{f"H{c.h}": (c,) for c in STRESS}}


def _read(index, bindings):
    generation = a.digest(bindings)
    folder = replay.CACHE / generation
    if json.loads((folder / "inputs.json").read_bytes()) != bindings:
        raise ValueError("age replay inputs changed")
    evidence = []
    for cell, day in product(replay.PLAN, a.FRESH_DEV_P4):
        info = dict(day=day, cell=list(cell), generation=generation,
                    manifest_sha256=index[day, cell][0]["manifest_sha256"])
        path = folder / (a.digest([day, cell]) + ".jsonl")
        rows = a.read_cache(path, info, replay.PLAN[cell])
        evidence.append([info, rows])
    return evidence


def _check(row, baseline, cell, policy):
    if row["baseline"] != baseline[:len(ra.FIELDS)]:
        raise ValueError("age replay disagrees with Panel 4C welfare")
    n = 4 * (4 * 12600 // cell.h)  # four control stops per departure
    x = row["incidence"]
    if policy == a.M1:
        if x is not None:
            raise ValueError("MPC does not encode age tokens")
    elif (any(type(v) is not int or v < 0 for v in x.values()) or x["decisions"] != n
          or not x["negative_rival"] <= x["rival_tokens"] <= 4*n
          or not 0 <= x["negative"]-x["negative_rival"] <= x["tokens"]-x["rival_tokens"] <= 4*n
          or x["affected_decisions"] > n
          or not x["affected_decisions"] <= x["negative"] <= 8*x["affected_decisions"]
          or policy.startswith(a.B0) and x["negative_rival"]):
        raise ValueError("invalid age incidence")
    paired = cell in STRESS and policy in replay.LIVE
    if ("clamped" in row) != paired or ("changed_holds" in row) != paired:
        raise ValueError("unpaired age sensitivity")
    if paired:
        ra.validate_row(row["clamped"], cell.origin)
        if (type(row["changed_holds"]) is not int or not 0 <= row["changed_holds"] <= n
                or policy == a.M1 and row["changed_holds"]
                or not row["changed_holds"] and row["baseline"] != row["clamped"]):
            raise ValueError("inconsistent age control")


def _paired(rows):
    """Each row has equal weight within a balanced day × cell × fit grid."""
    differences = []
    for row in rows:
        n, b, wc, wb, vc, vb = (x-y for x, y in zip(row["clamped"][:6], row["baseline"][:6]))
        if n or b:
            raise ValueError("age replay passenger counts changed")
        n, b = row["baseline"][:2]
        core, bg = 2*wc + vc, 2*wb + vb
        differences.append((Fraction(core, n), Fraction(bg, b), Fraction(core+bg, n+b)))
    delta = {k: mean(col) for k, col in zip(("Y_core", "Y_bg", "Y_all"), zip(*differences))}
    return dict(pairs=len(rows), changed_holds=sum(r["changed_holds"] for r in rows),
                delta={k: float(v) for k, v in delta.items()}, exact={k: str(v) for k, v in delta.items()})


def _summary(index, evidence, generation):
    assigned = list(product(replay.PLAN, a.FRESH_DEV_P4))
    if len(evidence) != len(assigned):
        raise ValueError("missing age replay tape")
    records = {}
    for (cell, day), (info, rows) in zip(assigned, evidence):
        original, baseline = index[day, cell]
        expected = dict(cell=list(cell), day=day, generation=generation,
                        manifest_sha256=original["manifest_sha256"])
        if info != expected or set(rows) != set(replay.PLAN[cell]):
            raise ValueError("age replay coverage or physical tape mismatch")
        for key, row in rows.items():
            regime, policy = key.split("/")
            _check(row, baseline[key], cell, policy)
            records[day, cell, regime, policy] = row

    incidence, paired = {}, {}
    for name, cells in SCOPES.items():
        incidence[name] = {}
        if name != "Broad":
            paired[name] = {}
        for q in replay.REGIMES:
            counts = incidence[name][q] = {}
            for policy in (*replay.STUDENTS, a.B0, a.B1, "Both masks"):
                total = Counter()
                fits = replay.STUDENTS if policy == "Both masks" else a.keys(policy)
                for d, c, fit in product(a.FRESH_DEV_P4, cells, fits):
                    total.update(records[d, c, q, fit]["incidence"])
                counts[policy] = dict(total)
            if name != "Broad":
                paired[name][q] = {}
                for policy in (*replay.LIVE, a.B1):
                    grid = product(a.FRESH_DEV_P4, cells, a.keys(policy))
                    paired[name][q][policy] = _paired([records[d, c, q, fit] for d, c, fit in grid])
    return dict(incidence=incidence, paired=paired, baseline_replays=len(records),
                clamped_pairs=sum("clamped" in row for row in records.values()),
                contrast="clamped minus unclamped, seconds per entrant",
                ledger_fields=list(ra.FIELDS),
                q_semantics="Noisy event-clock and extrapolation intervention. Even at q=0, a realized "
                            "stop-1 arrival triggers delivery, so event occurrence remains informative.",
                observation="BC nonpadding vehicle token at stops 2–5, update age < 0 before clipping")


def build(index, frozen):
    from .report_panel4b_4c import encode
    bindings = replay.inputs(frozen)
    generation = a.digest(bindings)
    evidence = _read(index, bindings)
    return dict(generation=generation, evidence=encode(evidence), **_summary(index, evidence, generation))


def audit(data, index, frozen, cache=False):
    from .report_panel4b_4c import decode
    evidence = decode(data["evidence"])
    bindings = replay.inputs(frozen)
    generation = a.digest(bindings)
    if data["generation"] != generation or cache and _read(index, bindings) != evidence:
        raise ValueError("age replay source or cache mismatch")
    summary = _summary(index, evidence, generation)
    if any(data[k] != v for k, v in summary.items()) or summary["clamped_pairs"] != 256:
        raise ValueError("age sensitivity summary mismatch")
    for q, expected in zip(replay.REGIMES, ((679, 370), (881, 487))):
        x = summary["incidence"]["H360"][q][a.B1 + "@42"]
        if (x["negative"], x["negative_rival"]) != expected:
            raise ValueError("H360 age sentinel changed")
    return summary["clamped_pairs"]


def render(lines, data, table):
    def delta(row, field):
        x = row["delta"][field]
        return f"{x:+.9f} ({row['exact'][field]})" if x else "0"

    lines += ["### Negative update ages and the age floor", "",
              "q is a **noisy event-clock and extrapolation intervention**. A realized stop-1 arrival "
              "still triggers delivery at q=0, so the occurrence of the event remains informative. "
              "Age is decision time minus the last update timestamp. Noise can place a synthetic "
              "timestamp ahead of the decision clock and make the apparent age negative. The simulator "
              "does not send future realized arrivals.", "",
              "Only the BC policies encode update age. Incidence counts every selected, nonpadding "
              "BC vehicle token at stops 2–5 before clipping. "
              "L0 includes the zero-age rival timetable slots. L1 uses live rival messages. Affected "
              "decisions have at least one negative age. Broad covers all 16 recurring cells and three "
              "fits per mask. H360 singles out the audited stressed cell and fit."]
    table(lines, ["Scope", "q", "Policy", "Negative / valid tokens", "Negative / rival tokens",
                  "Affected / decisions"],
          ([scope, q, policy, f"{x['negative']:,} / {x['tokens']:,}",
            f"{x['negative_rival']:,} / {x['rival_tokens']:,}", f"{x['affected_decisions']:,} / {x['decisions']:,}"]
           for scope, policy in (("Broad", "Both masks"), ("Broad", a.B0), ("Broad", a.B1), ("H360", a.B1+"@42"))
           for q in replay.REGIMES for x in [data["incidence"][scope][q][policy]]))
    lines += [f"All {data['baseline_replays']:,} unclamped replays reproduce their Panel 4C integer ledgers. "
              f"The {data['clamped_pairs']} paired replays cover live BC and MPC. BC uses age = max(0, age) "
              "on selected tokens. The MPC control caps public update timestamps at decision time. "
              "Both preserve the noisy ETA rule and event delivery. Subsequent actions and service evolve "
              "in closed loop. Changed holds match bus and stop within each paired episode.", "",
              "Δ is clamped minus unclamped cost in seconds per entrant. Both anchors use ρ=0.5 and p=1 "
              "on days 14001–14016. The student mean weights fits equally within each day and cell. "
              "Stressed averages both anchors equally. Parentheses give exact fractions."]
    table(lines, ["Anchor", "q", "Policy", "Pairs", "Changed holds", "ΔCore", "ΔAll"],
          ([name, q, policy, x["pairs"], x["changed_holds"], delta(x, "Y_core"), delta(x, "Y_all")]
           for name in ("H360", "H600", "Stressed") for q in replay.REGIMES
           for policy in (a.M1, *a.keys(a.B1), a.B1) for x in [data["paired"][name][q][policy]]))
