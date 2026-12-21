"""Day-paired estimands and prospective roadmap gates. All comparisons use frozen arms."""

import hashlib
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student_t

from . import protocol as p
from .checks import invariants
from .diagnostics import offline_residuals
from .trainer import load_policies

M0, M1 = "L0_MPC_matched", "L_MPC_matched"
R0, R1 = "RL0_hybrid", "RL1_hybrid"
B0, B1 = "BC_MPC_student_L0", "BC_MPC_student"
A0, A1 = "ArchB_L0", "ArchB_L1"
TWINS = {"RL": (R0, R1), "BC": (B0, B1), "ArchB": (A0, A1)}
PREFIX = {"RL": "", "BC": "bc_", "ArchB": "arch_b_"}
AUDITS = {"RL": "audit", "ArchB": "audit_b"}
METHODS = {"RL": "Architecture A, unbranched trajectory-only RL",
           "BC": "Supervised search distillation from matched MPC",
           "ArchB": "Architecture B, paired-branch simulator RL without an MPC teacher"}
CHEAP = ("one_move_MPC", B1, "own_skip6")
STRATA = ("Stressed", "H360", "H600")
RETENTION_TARGET = .80
MARGINS = {"RL": "Retention margin", "BC": "BC retention margin", "ArchB": "ArchB retention margin"}
CONTRASTS = {
    "MPC live": (M0, M1), **{name+" live": pair for name, pair in TWINS.items()},
    "Tuned MPC live": ("L0_MPC_tuned", "L_MPC_tuned"),
    "Dropout live": ("RL_drop_L0", "RL_drop_L1"),
    "ArchB dropout live": ("ArchB_drop_L0", "ArchB_drop_L1"),
    "ArchB prior gain": ("ArchB_plain", A1),
    "Prior gain": ("RL1_hybrid_plain", R1),
    "Online gain": ("RL1_offline_only", R1),
    "Warm vs 24": ("RL1_online24", R1), "Warm vs 72": ("RL1_scratch72", R1),
    **{f"{a} minus {name}1": (a, live) for name, (_, live) in TWINS.items()
       for a in (M0, M1, *CHEAP) if a != live},
    **{f"Restricted MPC minus {name}0": (M0, restricted)
       for name, (restricted, _) in TWINS.items()},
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
                    a[before]["Y_core"] - a[after]["Y_core"]
                    - RETENTION_TARGET * (a[M0]["Y_core"] - a[M1]["Y_core"])))
    return dict(cells=len(rows), arms=arms, contrasts=contrasts)


def _retention_gains(name, contrasts):
    """Apply the restricted-cost cap to stratum means, after day pairing."""
    mpc = contrasts["MPC live"]["mean"]
    raw = contrasts[name+" live"]["mean"]
    # Both contrasts subtract the same live learner's cost.
    anchored = min(raw, contrasts[f"{M0} minus {name}1"]["mean"])
    return mpc, raw, anchored


def _retention_gate(name, summaries):
    gains = [_retention_gains(name, summaries[group]["contrasts"]) for group in STRATA]
    raw = [gain - RETENTION_TARGET * mpc for mpc, gain, _ in gains]
    anchored = [gain - RETENTION_TARGET * mpc for mpc, _, gain in gains]
    passed = (all(mpc > 0 for mpc, _, _ in gains)
              and all(margin >= 0 for margin in raw + anchored))
    evidence = ("Margins in s/pax (pooled / H360 / H600), raw "
                + " / ".join(f"{v:+.6f}" for v in raw)
                + ", anchored " + " / ".join(f"{v:+.6f}" for v in anchored))
    return dict(status="PASS" if passed else "FAIL", evidence=evidence)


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
                  fast_violations=errors, retention={}, anchored_retention={})
    models = load_policies(fit)
    result["offline_residuals"] = offline_residuals(models["RL1_offline_only"][0], archive_sha256)
    for name, (restricted, live) in TWINS.items():
        prefix = PREFIX[name]
        ratios, anchored = {}, {}
        for group in STRATA:
            denominator, gain, anchor = _retention_gains(name, summaries[group]["contrasts"])
            ratios[group] = gain / denominator if denominator > 0 else None
            anchored[group] = anchor / denominator if denominator > 0 else None
        result["retention"][name] = ratios
        result["anchored_retention"][name] = anchored
        checks = invariants(models[live][0])
        restricted_checks = invariants(models[restricted][0])
        checks["restricted_permutation"] = restricted_checks["permutation"]
        checks["restricted_donor_guard"] &= restricted_checks["restricted_donor_guard"]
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
    gates = {}

    def gate(key, passed, evidence):
        gates[key] = dict(status="PASS" if passed else "FAIL", evidence=evidence)

    native = run["native"]["summary"]
    parity = f"{native['exact_episodes']}/{native['episodes']}"
    gate("Physical integrity", native["passed"] and not errors and all(checks.values()),
         f"{parity} exact, {errors} fast violations, "
         f"{sum(checks.values())}/{len(checks)} information and trace checks")
    gate("Matched MPC information", min(mpc) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in mpc))
    gate("Learned live gain", min(learned) > 0, "A, B " + ", ".join(f"{v:+.6f}" for v in learned))
    gates["Numerical 80% retention"] = _retention_gate(name, summaries)
    gate("Day-shuffle falsification", residual <= 0 and contrasts(name+" live", ["Stressed"])[0] > 0,
         f"Restricted minus shuffled {name}1 {residual:+.6f} s/pax")
    gate("Point superiority", gl >= 0, f"Full MPC minus {name}1 {gl:+.6f}")
    gate("Best low-compute rival", gain >= 0, f"{cheap} minus {name}1 {gain:+.6f}")
    gate("Engineering margin", gl >= -1 and times[live]["p99"] < times[M1]["p99"],
         f"{name}1 loss {-gl:+.6f}, p99 {times[live]['p99']:.6f} vs {times[M1]['p99']:.6f} ms")
    gate("1 s/pax vs low-compute rivals", gain >= -1,
         f"Worst {name}1 loss {-gain:+.6f} vs {cheap}")
    gate("CPU measurement", run["latency"]["threads"] == 1 and all(x["n"] == 1000 for x in times.values()),
         f"{len(times)} arms, 1,000 warm requests each, one thread")
    for label, key, threshold, unit in (("Core completion", "completion_pp", .1, "pp"),
                                        ("Strict core completion", "completion_pp", 0, "pp"),
                                        ("Background completion", "bg_completion_pp", .1, "pp"),
                                        ("Core harm", "core", 5, "s/pax"),
                                        ("Background harm", "bg", 5, "s/pax")):
        r = worst[key]
        gate(label, r[key] <= threshold,
             f"{r[key]:.6f} {unit} vs {r['versus']} at {tuple(r['cell'])}, limit {threshold:g}")
    if name in AUDITS:
        audit = run[AUDITS[name]]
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


def _native_totals(trials):
    records = [t["native"]["summary"] for t in trials]
    totals = {key: sum(s[key] for s in records) for key in (
        "episodes", "exact_episodes", "different_visits", "stop_visits",
        "different_passengers", "passengers", "premature_departures", "fast_premature_departures",
        "missed_alightings", "teleports", "warnings", "different_metrics")}
    return dict(totals, passed=all(s["passed"] for s in records),
                max_abs_delta_Y_core=max(s["max_abs_delta_Y_core"] for s in records))


def _branch_budgets(fit):
    """Check the training ledger before reducing counts. Keep validation costs separate."""
    totals = {}
    for record in fit["arch_b"]:
        arm = record["arm"]
        rounds = record["iterations"]
        days = [day for r in rounds for day in r["days"]]
        if (tuple(days) != p.ONLINE_TRAIN_SEEDS
                or [r["iteration"] for r in rounds] != [1, 2, 3]):
            raise ValueError("Invalid ArchB online day allocation")
        for r in rounds:
            states = r["fork_states"]
            history = r["validation_history"]
            if (len(r["days"]) != r["base_episodes"] or r["base_episodes"] != 8
                    or states != 64 * 8 or not 5*states <= r["suffixes"] <= 7*states
                    or r["buffer_states"] != states * r["iteration"]
                    or [v["step"] for v in history] != [1000, 2000, 3000]
                    or min((v["validation"], v["step"]) for v in history) != (r["validation"], r["best_step"])
                    or r["steps"] != 3000 or r["reference_abs_max"] != 0
                    or r["validation_episodes"] != 3 * len(p.VALIDATION) * (2 if arm == "ArchB_drop" else 1)):
                raise ValueError(f"Inconsistent paired-branch ledger for {arm}")
        winner = min(rounds, key=lambda r: r["validation"])
        if (winner["iteration"], winner["best_step"], winner["validation"]) != (
                record["best_iteration"], record["best_step"], record["validation"]):
            raise ValueError(f"Unexpected validation checkpoint for {arm}")
        counts = {key: sum(r[key] for r in rounds) for key in (
            "base_episodes", "fork_states", "suffixes", "decision_steps", "vehicle_seconds",
            "equivalent_episodes", "validation_episodes", "validation_decision_steps",
            "validation_vehicle_seconds", "steps")}
        totals[arm] = dict(counts, wall_s=record["wall_s"])
    if len(fit["arch_b"]) != 4 or set(totals) != {A0, A1, "ArchB_plain", "ArchB_drop"}:
        raise ValueError("Expected all four independent ArchB fits")
    return totals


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
    result = dict(groups=groups, seeds=[t["seed"] for t in trials], native=_native_totals(trials))
    for key in ("placebo_minus_live", "residual_gain"):
        result[key] = {arm: _spread([s[key][arm]["mean"] for s in summaries])
                       for arm in summaries[0][key]}
    for field in ("retention", "anchored_retention"):
        result[field] = {name: {g: _spread([s[field][name][g] for s in summaries])
                                for g in STRATA} for name in TWINS}
    for field in AUDITS.values():
        result[field] = {key: _spread([t[field][key] for t in trials]) for key in (
            "critic_mape", "critic_bias", "balanced_accuracy", "paired_mae", "mean_regret",
            "stationary_balanced_accuracy", "stationary_paired_mae")}
    result["latency"] = {arm: {key: _spread([t["latency"]["arms"][arm][key] for t in trials])
                                for key in ("cold", "p50", "p95", "p99", "max", "missed_one_second")}
                         for arm in trials[0]["latency"]["arms"]}
    result["offline_residuals"] = {key: _spread([s["offline_residuals"][key] for s in summaries])
                                   for key in ("mean", "sd", "reference_mean", "other_mean",
                                               "negative_fraction", "reference_mismatched_mean",
                                               "reference_expectile_minus_mean")}
    for prefix in PREFIX.values():
        key = prefix+"gates"
        by_gate = {}
        for gate in summaries[0][key]:
            statuses = [s[key][gate]["status"] for s in summaries]
            by_gate[gate] = dict(per_seed=statuses, status="PASS" if all(x == "PASS" for x in statuses) else "FAIL")
        result[key] = by_gate
    return result


def comparable_metrics(report):
    """Reduce either completed round to the same three-seed descriptive measures."""
    overall = report["aggregate"]
    groups = overall["groups"]
    broad = groups["Broad"]
    result = {}
    for name, (restricted, live) in TWINS.items():
        fits = {"RL": "online", "BC": "offline", "ArchB": "arch_b"}[name]

        def validation(arm):
            return _spread([row["validation"] for seed in report["training"]
                            for row in seed[fits] if row["arm"] == arm])

        metrics = dict(
            restricted_validation=validation(restricted),
            live_validation=validation(live),
            restricted_Y=broad["arms"][restricted]["Y_core"],
            live_Y=broad["arms"][live]["Y_core"],
            background_Y=broad["arms"][live]["Y_background"],
            G_learn=broad["contrasts"][f"{M1} minus {name}1"],
            vs_one_move=broad["contrasts"][f"one_move_MPC minus {name}1"],
            panel_A=groups["Panel A"]["contrasts"][name+" live"],
            panel_B=groups["Panel B"]["contrasts"][name+" live"],
            retention=overall["retention"][name]["Stressed"],
            anchored_retention=overall["anchored_retention"][name]["Stressed"],
            p99=overall["latency"][live]["p99"],
        )
        if name in AUDITS:
            audit = overall[AUDITS[name]]
            metrics.update({key: audit[key] for key in ("critic_mape", "balanced_accuracy", "paired_mae")})
        result[name] = metrics
    return result


def render(report):
    from .scorecard import render_markdown
    report["seed_hashes"] = {k: hashlib.sha256(json.dumps(getattr(p, k)).encode()).hexdigest()
                             for k in ("CLOSED_DEV_SEEDS", "OFFLINE_TRAIN_SEEDS", "ONLINE_TRAIN_SEEDS",
                                       "VAL_SEEDS", "FRESH_PANEL_A", "FRESH_PANEL_B", "PLACEBO_DONOR_SEEDS",
                                       "SEALED_CONFIRM_SEEDS")}
    report["allocation"] = dict(offline=p.OFFLINE, online=p.ONLINE, validation=p.VALIDATION)
    report["methods"] = METHODS
    seeds = [t["seed"] for t in report["trials"]]
    if seeds not in ([42], [42, 43, 44]) or seeds != [t["seed"] for t in report["training"]]:
        raise ValueError("Training and evaluation seeds must agree in the locked order")
    for result, fit in zip(report["trials"], report["training"]):
        fit["branch_budgets"] = _branch_budgets(fit)
        result["summary"] = _summary(result, fit, len(seeds) == 3, report["archives"]["offline"]["sha256"])
    report["aggregate"] = aggregate(report["trials"])
    budgets = [costs for fit in report["training"] for costs in fit["branch_budgets"].values()]
    report["aggregate"]["branch_budget"] = {k: sum(r[k] for r in budgets) for k in budgets[0]}
    report["decisions"] = {
        name: "PASS" if all(g["status"] == "PASS" for g in report["aggregate"][prefix+"gates"].values()) else "HOLD"
        for name, prefix in PREFIX.items()}
    report["decision"] = "HOLD" if "HOLD" in report["decisions"].values() else "PASS"
    if len(seeds) == 3:
        # Historical outcomes are read only after all selection and scoring are complete.
        baseline = Path(__file__).with_name("diagnostics") / "round3c_baseline.json"
        previous = json.loads(baseline.read_text(encoding="utf-8"))
        if previous["seeds"] != seeds or previous["seed_hashes"] != report["seed_hashes"]:
            raise ValueError("Round 3C and 3E partitions differ")
        report["round_comparison"] = dict(round3c=previous, round3e=comparable_metrics(report))
    return render_markdown(report)
