"""Day-paired estimands and prospective roadmap gates. All comparisons use frozen arms."""

import hashlib
import json
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t as student_t

from . import protocol as p
from .checks import invariants
from .trainer import load_policies

M0, M1 = "L0_MPC_matched", "L_MPC_matched"
R0, R1 = "RL0_hybrid", "RL1_hybrid"
CHEAP = ("one_move_MPC", "BC_MPC_student", "own_skip6")
RIVALS = (M0, M1, *CHEAP)
CONTRASTS = {
    "MPC live": (M0, M1), "RL live": (R0, R1),
    "Tuned MPC live": ("L0_MPC_tuned", "L_MPC_tuned"),
    "Dropout live": ("RL_drop_L0", "RL_drop_L1"),
    "Prior gain": ("RL1_hybrid_plain", R1),
    "Online gain": ("RL1_offline_only", R1),
    "Warm vs 24": ("RL1_online24", R1), "Warm vs 72": ("RL1_scratch72", R1),
    **{f"{a} minus RL1": (a, R1) for a in (M1, *CHEAP)},
}


def estimate(rows, metric):
    """Equal-weight cells within day, then independent whole-day t interval."""
    days = defaultdict(list)
    for row in rows:
        days[row["day"]].append(metric(row["arms"]))
    values = [mean(v) for _, v in sorted(days.items())]
    average = mean(values)
    n = len(values)
    radius = float(student_t.ppf(.975, n-1)) * stdev(values) / sqrt(n)
    return dict(mean=average, days=values, ci95=[average-radius, average+radius])


def summarize(rows):
    arms = {}
    for arm, example in rows[0]["arms"].items():
        arms[arm] = {k: mean(r["arms"][arm][k] for r in rows) for k in example}
        arms[arm]["CI"] = estimate(rows, lambda a: a[arm]["Y_core"])["ci95"]
    contrasts = {}
    for label, (before, after) in CONTRASTS.items():
        if before in arms and after in arms:
            contrasts[label] = estimate(rows, lambda a: a[before]["Y_core"]-a[after]["Y_core"])
    if "MPC live" in contrasts:
        for name, (before, after) in (("MPC", (M0, M1)), ("RL", (R0, R1))):
            contrasts[name+" live W + V"] = estimate(
                rows, lambda a: a[before]["equal_weight"] - a[after]["equal_weight"])
        contrasts["Retention margin"] = estimate(rows, lambda a: (
            a[R0]["Y_core"] - a[R1]["Y_core"] - .8*(a[M0]["Y_core"] - a[M1]["Y_core"])))
    return dict(cells=len(rows), arms=arms, contrasts=contrasts)


def _safeguards(rows):
    losses = []
    for cell in p.CELLS:
        subset = [r["arms"] for r in rows if tuple(r["cell"]) == cell]
        for arm in RIVALS:
            def harm(key):
                return mean(a[R1][key] - a[arm][key] for a in subset)
            losses.append(dict(cell=cell, versus=arm, core=harm("Y_core"), bg=harm("Y_background"),
                               completion_pp=-100*harm("R_core") or 0.,
                               bg_completion_pp=-100*harm("R_background") or 0.))
    worst = {k: max(losses, key=lambda x: x[k]) for k in ("core", "bg", "completion_pp", "bg_completion_pp")}
    return dict(worst=worst, comparisons=losses)


def _summary(run, fit, replicated):
    primary = [r for r in run["fast"] if r["condition"] == "primary"]
    days = p.FRESH_PANEL_A + p.FRESH_PANEL_B
    if (len(primary) != 128 or {(r["day"], tuple(r["cell"])) for r in primary}
            != {(day, cell) for day in days for cell in p.CELLS}):
        raise ValueError("Incomplete or duplicated primary day-cell panel")
    highlights = [r for r in primary if tuple(r["cell"]) in p.HIGHLIGHTS]
    groups = {"Broad": primary, "Panel A": [r for r in primary if r["day"] in p.FRESH_PANEL_A],
              "Panel B": [r for r in primary if r["day"] in p.FRESH_PANEL_B], "Stressed": highlights}
    for h in (360, 600):
        groups[f"H{h}"] = [r for r in highlights if r["cell"][0] == h]
    for condition in ("signals", "launch", "fixed", "split", "shuffle"):
        group = [r for r in run["fast"] if r["condition"] == condition]
        if (len(group) != 16 or {(r["day"], tuple(r["cell"])) for r in group}
                != {(d, c) for d in days for c in p.HIGHLIGHTS}):
            raise ValueError("Missing companion day-cell")
        groups[condition] = group
        for h in (360, 600):
            groups[f"{condition} H{h}"] = [r for r in group if r["cell"][0] == h]
    summaries = {key: summarize(rows) for key, rows in groups.items()}
    by_key = {(r["day"], tuple(r["cell"])): r for r in highlights}
    shuffles = []
    for r in groups["shuffle"]:
        original = by_key[r["day"], tuple(r["cell"])]
        if r["manifest_sha256"] != original["manifest_sha256"]:
            raise ValueError("Physical tape changed in rival-channel shuffle")
        shuffles.append(dict(day=r["day"], arms={a: scores["Y_core"]-original["arms"][a]["Y_core"]
                                                 for a, scores in r["arms"].items()}))
    placebo = {a: estimate(shuffles, lambda x: x[a]) for a in shuffles[0]["arms"]}
    audit = run["audit"]
    physical = run["native"]["summary"]
    checks = invariants(load_policies(fit)[R1][0])
    errors = sum(m["premature"] + m["teleports"] + m["missed_alightings"]
                 for r in run["fast"] for m in r["arms"].values())
    safety = _safeguards(primary)
    scores = summaries["Broad"]["arms"]
    worst = safety["worst"]
    cheap = min(CHEAP, key=lambda a: scores[a]["Y_core"])
    times = run["latency"]["arms"]
    gl = scores[M1]["Y_core"] - scores[R1]["Y_core"]
    gain = scores[cheap]["Y_core"] - scores[R1]["Y_core"]
    panels = ("Panel A", "Panel B")

    def contrasts(label, keys):
        return [summaries[g]["contrasts"][label]["mean"] for g in keys]

    mpc, rl = [contrasts(label, panels) for label in ("MPC live", "RL live")]
    retention = contrasts("Retention margin", ("Stressed", "H360", "H600"))
    gates = {}

    def gate(key, passed, evidence):
        gates[key] = dict(status="PASS" if passed else "FAIL", evidence=evidence)

    gate("Physical integrity", physical["passed"] and not errors and all(checks.values()),
         f"{physical['exact_episodes']}/{physical['episodes']} exact, {errors} fast violations, "
         f"{sum(checks.values())}/{len(checks)} information and trace checks")
    gate("Matched MPC information", min(mpc) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in mpc))
    gate("Learned live gain", min(rl) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in rl))
    gate("Numerical 80% retention", min(retention) >= 0,
         "Pooled, H360, H600 margins " + ", ".join(f"{v:+.6f}" for v in retention))
    residual = (summaries["Stressed"]["arms"][R0]["Y_core"]
                - summaries["shuffle"]["arms"][R1]["Y_core"])
    gate("Day-shuffle falsification", residual <= 0 and summaries["Stressed"]["contrasts"]["RL live"]["mean"] > 0,
         f"Restricted minus shuffled RL1 {residual:+.6f} s/pax")
    gate("Point superiority", gl >= 0, f"Full MPC minus RL1 {gl:+.6f}")
    gate("Best low-compute rival", gain >= 0, f"{cheap} minus RL1 {gain:+.6f}")
    gate("Engineering margin", gl >= -1 and times[R1]["p99"] < times[M1]["p99"],
         f"RL1 loss {-gl:+.6f}, p99 {times[R1]['p99']:.6f} vs {times[M1]['p99']:.6f} ms")
    gate("1 s/pax vs low-compute rivals", gain >= -1,
         f"Worst RL1 loss {-gain:+.6f} vs {cheap}")
    gate("CPU measurement", all(x["n"] == 1000 for x in times.values()),
         f"{len(times)} arms, 1,000 warm requests each, one thread")
    for label, key, threshold, unit in (("Core completion", "completion_pp", .1, "pp"),
                                        ("Strict core completion", "completion_pp", 0, "pp"),
                                        ("Background completion", "bg_completion_pp", .1, "pp"),
                                        ("Core harm", "core", 5, "s/pax"),
                                        ("Background harm", "bg", 5, "s/pax")):
        r = worst[key]
        gate(label, r[key] <= threshold,
             f"{r[key]:.6f} {unit} vs {r['versus']} at {tuple(r['cell'])}, limit {threshold:g}")
    gate("Start value", audit["critic_mape"] < .10, f"MAPE {audit['critic_mape']:.4%} over {audit['critic_n']} starts")
    accuracy = audit["balanced_accuracy"]
    gate("Action sign", accuracy is not None and accuracy >= .7,
         (f"Balanced accuracy {accuracy:.4%}" if accuracy is not None else "One class missing")
         + f", {audit['informative']}/{audit['forks']} outside band")
    gate("Three training seeds", replicated, "42, 43, 44" if replicated else "Only seed 42 completed")
    gate("Independent review for expansion", False, "Tier-L and Tier-W milestone 3 sign-off outstanding")
    return dict(groups=summaries, gates=gates, safeguards=safety, placebo_minus_live=placebo,
                checks=checks, fast_violations=errors, best_cheap=cheap)


def render(report):
    from .scorecard import render_markdown
    report["seed_hashes"] = {k: hashlib.sha256(json.dumps(getattr(p, k)).encode()).hexdigest()
                             for k in ("CLOSED_DEV_SEEDS", "OFFLINE_TRAIN_SEEDS", "ONLINE_TRAIN_SEEDS",
                                       "VAL_SEEDS", "FRESH_PANEL_A", "FRESH_PANEL_B", "PLACEBO_DONOR_SEEDS",
                                       "SEALED_CONFIRM_SEEDS")}
    report["allocation"] = dict(offline=p.OFFLINE, online=p.ONLINE, validation=p.VALIDATION)
    replicated = [t["seed"] for t in report["trials"]] == [42, 43, 44]
    for result, fit in zip(report["trials"], report["training"]):
        result["summary"] = _summary(result, fit, replicated)
    report["decision"] = ("PASS" if all(g["status"] == "PASS" for r in report["trials"]
                                         for g in r["summary"]["gates"].values()) else "HOLD")
    return render_markdown(report)
