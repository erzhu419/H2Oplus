"""Day-paired estimands and prospective roadmap gates. All comparisons use frozen arms."""

import hashlib
import json
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t as student_t

from . import protocol as p
from .checks import invariants
from .diagnostics import offline_residuals
from .trainer import load_policies

M0, M1 = "L0_MPC_matched", "L_MPC_matched"
R0, R1 = "RL0_hybrid", "RL1_hybrid"
B0, B1 = "BC_MPC_student_L0", "BC_MPC_student"
TWINS = {"RL": (R0, R1), "BC": (B0, B1)}
CHEAP = ("one_move_MPC", B1, "own_skip6")
STRATA = ("Stressed", "H360", "H600")
MARGINS = {"RL": "Retention margin", "BC": "BC retention margin"}
CONTRASTS = {
    "MPC live": (M0, M1), "RL live": (R0, R1), "BC live": (B0, B1),
    "Tuned MPC live": ("L0_MPC_tuned", "L_MPC_tuned"),
    "Dropout live": ("RL_drop_L0", "RL_drop_L1"),
    "Prior gain": ("RL1_hybrid_plain", R1),
    "Online gain": ("RL1_offline_only", R1),
    "Warm vs 24": ("RL1_online24", R1), "Warm vs 72": ("RL1_scratch72", R1),
    **{f"{a} minus RL1": (a, R1) for a in (M0, M1, *CHEAP)},
    **{f"{a} minus BC1": (a, B1) for a in (M0, M1, *CHEAP) if a != B1},
    "Restricted MPC minus RL0": (M0, R0),
    "Restricted MPC minus BC0": (M0, B0),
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
        for name, (before, after) in {"MPC": (M0, M1), **TWINS}.items():
            contrasts[name+" live W + V"] = estimate(
                rows, lambda a: a[before]["equal_weight"] - a[after]["equal_weight"])
            if name in TWINS:
                contrasts[MARGINS[name]] = estimate(rows, lambda a: (
                    a[before]["Y_core"] - a[after]["Y_core"] - .8*(a[M0]["Y_core"] - a[M1]["Y_core"])))
    return dict(cells=len(rows), arms=arms, contrasts=contrasts)


def _safeguards(rows, live):
    losses = []
    for cell in p.CELLS:
        subset = [r["arms"] for r in rows if tuple(r["cell"]) == cell]
        for arm in (M0, M1, *CHEAP):
            if arm == live:
                continue
            def harm(key):
                return mean(a[live][key] - a[arm][key] for a in subset)
            losses.append(dict(cell=cell, versus=arm, core=harm("Y_core"), bg=harm("Y_background"),
                               completion_pp=-100*harm("R_core") or 0.,
                               bg_completion_pp=-100*harm("R_background") or 0.))
    worst = {k: max(losses, key=lambda x: x[k]) for k in ("core", "bg", "completion_pp", "bg_completion_pp")}
    return dict(worst=worst, comparisons=losses)


def _summary(run, fit, replicated, archive_sha256):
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
        shuffles.append(dict(day=r["day"], arms=(original["arms"], r["arms"])))
    placebo, residual = {}, {}
    for restricted, live in ((M0, M1), *TWINS.values()):
        placebo[live] = estimate(shuffles, lambda a: a[1][live]["Y_core"] - a[0][live]["Y_core"])
        residual[live] = estimate(shuffles, lambda a: a[0][restricted]["Y_core"] - a[1][live]["Y_core"])
    errors = sum(m["premature"] + m["teleports"] + m["missed_alightings"]
                 for r in run["fast"] for m in r["arms"].values())
    result = dict(groups=summaries, placebo_minus_live=placebo, residual_gain=residual,
                  fast_violations=errors, retention={})
    models = load_policies(fit)
    result["offline_residuals"] = offline_residuals(models["RL1_offline_only"][0], archive_sha256)
    for name, (restricted, live) in TWINS.items():
        prefix = "bc_" if name == "BC" else ""
        ratios = {}
        for group in STRATA:
            contrasts = summaries[group]["contrasts"]
            denominator = contrasts["MPC live"]["mean"]
            ratios[group] = contrasts[name+" live"]["mean"] / denominator if denominator > 0 else None
        result["retention"][name] = ratios
        checks = invariants(models[live][0])
        checks["restricted_permutation"] = invariants(models[restricted][0])["permutation"]
        checks["twin_masks"] = models[live][1] is True and models[restricted][1] is False
        safety = _safeguards(primary, live)
        # Leave out the candidate itself when applying the low-compute benchmarks to BC.
        scores = summaries["Broad"]["arms"]
        cheap = min((a for a in CHEAP if a != live), key=lambda a: scores[a]["Y_core"])
        result[prefix+"checks"] = checks
        result[prefix+"safeguards"] = safety
        result[prefix+"best_cheap"] = cheap
        result[prefix+"gates"] = _gates(name, run, summaries, replicated, errors, checks, cheap,
                                        safety["worst"], residual[live]["mean"])
    return result


def _gates(name, run, summaries, replicated, errors, checks, cheap, worst, residual):
    live = TWINS[name][1]
    scores = summaries["Broad"]["arms"]
    times = run["latency"]["arms"]
    gl = scores[M1]["Y_core"] - scores[live]["Y_core"]
    gain = scores[cheap]["Y_core"] - scores[live]["Y_core"]
    panels = ("Panel A", "Panel B")

    def contrasts(label, keys):
        return [summaries[g]["contrasts"][label]["mean"] for g in keys]

    mpc = contrasts("MPC live", panels)
    learned = contrasts(name+" live", panels)
    retention = contrasts(MARGINS[name], STRATA)
    gates = {}

    def gate(key, passed, evidence):
        gates[key] = dict(status="PASS" if passed else "FAIL", evidence=evidence)

    native = [run["native"]["summary"]]
    if name == "BC":
        native.append(run["native_l0"]["summary"])
    parity = " + ".join(f"{s['exact_episodes']}/{s['episodes']}" for s in native)
    gate("Physical integrity", all(s["passed"] for s in native) and not errors and all(checks.values()),
         f"{parity} exact, {errors} fast violations, "
         f"{sum(checks.values())}/{len(checks)} information and trace checks")
    gate("Matched MPC information", min(mpc) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in mpc))
    gate("Learned live gain", min(learned) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in learned))
    gate("Numerical 80% retention", min(retention) >= 0,
         "Pooled, H360, H600 margins " + ", ".join(f"{v:+.6f}" for v in retention))
    gate("Day-shuffle falsification", residual <= 0 and contrasts(name+" live", ["Stressed"])[0] > 0,
         f"Restricted minus shuffled {name}1 {residual:+.6f} s/pax")
    gate("Point superiority", gl >= 0, f"Full MPC minus {name}1 {gl:+.6f}")
    gate("Best low-compute rival", gain >= 0, f"{cheap} minus {name}1 {gain:+.6f}")
    gate("Engineering margin", gl >= -1 and times[live]["p99"] < times[M1]["p99"],
         f"{name}1 loss {-gl:+.6f}, p99 {times[live]['p99']:.6f} vs {times[M1]['p99']:.6f} ms")
    gate("1 s/pax vs low-compute rivals", gain >= -1,
         f"Worst {name}1 loss {-gain:+.6f} vs {cheap}")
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
    if name == "RL":
        audit = run["audit"]
        gate("Start value", audit["critic_mape"] < .10,
             f"MAPE {audit['critic_mape']:.4%} over {audit['critic_n']} starts")
        accuracy = audit["balanced_accuracy"]
        gate("Action sign", accuracy is not None and accuracy >= .7,
             (f"Balanced accuracy {accuracy:.4%}" if accuracy is not None else "One class missing")
             + f", {audit['informative']}/{audit['forks']} outside band")
    gate("Three training seeds", replicated, "42, 43, 44" if replicated else "Only seed 42 completed")
    gate("Independent review for expansion", False, "Tier-L and Tier-W milestone 3 sign-off outstanding")
    return gates


def _spread(values):
    """Training-seed dispersion only. A single training seed has no sample SD."""
    if None in values:
        return dict(mean=None, sd=None)
    return dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)


def aggregate(trials):
    summaries = [trial["summary"] for trial in trials]
    groups = {}
    for group, sample in summaries[0]["groups"].items():
        members = [s["groups"][group] for s in summaries]
        arms = {arm: {k: _spread([m["arms"][arm][k] for m in members])
                      for k in example if k != "CI"} for arm, example in sample["arms"].items()}
        contrasts = {key: _spread([m["contrasts"][key]["mean"] for m in members])
                     for key in sample["contrasts"]}
        groups[group] = dict(arms=arms, contrasts=contrasts)
    result = dict(groups=groups, seeds=[t["seed"] for t in trials])
    for key in ("placebo_minus_live", "residual_gain"):
        result[key] = {arm: _spread([s[key][arm]["mean"] for s in summaries])
                       for arm in summaries[0][key]}
    result["retention"] = {name: {g: _spread([s["retention"][name][g] for s in summaries])
                                  for g in STRATA} for name in TWINS}
    result["audit"] = {key: _spread([t["audit"][key] for t in trials])
                       for key in ("critic_mape", "critic_bias", "balanced_accuracy", "mean_regret")}
    result["offline_residuals"] = {key: _spread([s["offline_residuals"][key] for s in summaries])
                                   for key in ("mean", "sd", "reference_mean", "other_mean",
                                               "negative_fraction")}
    for key in ("gates", "bc_gates"):
        by_gate = {}
        for gate in summaries[0][key]:
            statuses = [s[key][gate]["status"] for s in summaries]
            by_gate[gate] = dict(per_seed=statuses, status="PASS" if all(x == "PASS" for x in statuses) else "FAIL")
        result[key] = by_gate
    return result


def render(report):
    from .scorecard import render_markdown
    report["seed_hashes"] = {k: hashlib.sha256(json.dumps(getattr(p, k)).encode()).hexdigest()
                             for k in ("CLOSED_DEV_SEEDS", "OFFLINE_TRAIN_SEEDS", "ONLINE_TRAIN_SEEDS",
                                       "VAL_SEEDS", "FRESH_PANEL_A", "FRESH_PANEL_B", "PLACEBO_DONOR_SEEDS",
                                       "SEALED_CONFIRM_SEEDS")}
    report["allocation"] = dict(offline=p.OFFLINE, online=p.ONLINE, validation=p.VALIDATION)
    seeds = [t["seed"] for t in report["trials"]]
    if seeds not in ([42], [42, 43, 44]) or seeds != [t["seed"] for t in report["training"]]:
        raise ValueError("Training and evaluation seeds must agree in the locked order")
    for result, fit in zip(report["trials"], report["training"]):
        result["summary"] = _summary(result, fit, len(seeds) == 3, report["archives"]["offline"]["sha256"])
    report["aggregate"] = aggregate(report["trials"])
    report["decisions"] = {
        name: "PASS" if all(g["status"] == "PASS" for g in report["aggregate"][key].values()) else "HOLD"
        for name, key in (("RL", "gates"), ("BC", "bc_gates"))}
    report["decision"] = "HOLD" if "HOLD" in report["decisions"].values() else "PASS"
    return render_markdown(report)
