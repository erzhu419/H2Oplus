"""English rendering of the machine-readable paired study."""

import re
from statistics import mean

from .report import A1, AUDITS, B1, M0, M1, PREFIX, R1, STRATA, TWINS


def _display(value):
    """Keep the established live student key in JSON and make its mask explicit in tables."""
    return re.sub(r"\bBC_MPC_student\b", "BC_MPC_student_L1", str(value))


def _table(lines, columns, rows):
    if "ArchB" in str(columns) or any("ArchB" in str(row) for row in rows):
        columns = [columns[0] + " (ArchB = paired-branch simulator RL)", *columns[1:]]
    lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)])
    for row in rows:
        lines.append("| " + " | ".join(_display(x) for x in row) + " |")
    lines.append("")


def _ci(record):
    lo, hi = record["ci95"]
    return f"{record['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def _outcomes(lines, title, arm_stats):
    lines.append("#### " + title)
    rows = []
    for arm, metrics in arm_stats.items():
        lo, hi = metrics["CI"]
        rows.append([arm, f"{metrics['Y_core']:.4f} [{lo:.4f}, {hi:.4f}]",
                     *(f"{metrics[k]:.4f}" for k in ("W_core", "V_core", "equal_weight", "Y_background",
                                                     "denials_core", "denials_background")),
                     f"{metrics['R_core']:.4%}", f"{metrics['R_background']:.4%}",
                     f"{metrics['bus_hours']:.4f}"])
    _table(lines, ["Arm", "Y [95% CI]", "W", "V", "W + V", "Background Y", "Denials",
                   "Background denials", "Core R", "Background R", "Bus h"], rows)


def _spread(record, percent=False):
    if record["mean"] is None:
        return "undefined"
    fmt = ".3%" if percent else ".4f"
    result = format(record["mean"], fmt)
    if record["sd"] is not None:
        result += " ± " + format(record["sd"], fmt)
    return result


def _percent(value):
    return "undefined" if value is None else f"{value:.3%}"


def _headline(lines, report):
    aggregate = report["aggregate"]
    broad = aggregate["groups"]["Broad"]
    lines += ["## Live policies on the 16-cell mixture", "",
              "Each row shows core cost, the gain against full matched MPC and the gain "
              "against one_move_MPC in s/pax. A positive gain favors the learner. "
              "The CPU p99 uses batch size one. The final scorecard gives every gate by seed."]
    _table(lines, ["Policy", "Y", "G_learn vs full MPC", "Gain vs one move", "CPU p99 ms", "Decision"],
           [[live, _spread(broad["arms"][live]["Y_core"]),
             _spread(broad["contrasts"][f"{M1} minus {name}1"]),
             _spread(broad["contrasts"][f"one_move_MPC minus {name}1"]),
             _spread(aggregate["latency"][live]["p99"]), report["decisions"][name]]
            for name, (_, live) in TWINS.items()])


def _branch_costs(lines, budgets):
    _table(lines, ["Arm", "Base episodes", "States", "Suffixes", "Vehicle s", "Decisions",
                   "Equivalent episodes", "Val episodes", "Val vehicle s", "Val decisions", "Updates", "Wall s"],
           [[arm, b["base_episodes"], f"{b['fork_states']:,}", f"{b['suffixes']:,}",
             f"{b['vehicle_seconds']:,.0f}", f"{b['decision_steps']:,}", f"{b['equivalent_episodes']:,.2f}",
             b["validation_episodes"], f"{b['validation_vehicle_seconds']:,.0f}",
             f"{b['validation_decision_steps']:,}", f"{b['steps']:,}", f"{b['wall_s']:,.2f}"]
            for arm, b in budgets.items()])


def _training_diagnostics(lines, fit):
    lines += ["### Student checkpoint selection and paired-branch training", "",
              "Each student completed all five blocks. Bold scores mark the retained checkpoint "
              "on the eight validation days."]
    _table(lines, ["Student", "2,000", "4,000", "6,000", "8,000", "10,000", "Selected update"],
           [[r["arm"]] + [(f"**{v['validation']:.5f}**" if v["step"] == r["best_step"]
                           else f"{v['validation']:.5f}") for v in r["validation_history"]] + [r["best_step"]]
            for r in fit["offline"] if r["arm"] in ("BC_MPC_student_L0", B1)])
    lines += ["The final training scores and predicted hold counts use every teacher decision "
              "at update 10,000, before restoring the selected checkpoint. Other holds include "
              "off-grid reference and feeder commands."]
    grid = ("0", "15", "30", "45", "60")
    _table(lines, ["Student", "Final CE", "Train accuracy", *[v+" s" for v in grid], "Other"],
           [[r["arm"], f"{r['ce']:.6f}", _percent(r["train_acc"]), *[counts[k] for k in grid],
             sum(n for k, n in counts.items() if k not in grid)]
            for r in fit["offline"] if r["arm"] in ("BC_MPC_student_L0", B1)
            for counts in [r["train_command_counts"]]])
    lines += ["For paired-branch simulator RL the three validation columns show core Y at each "
              "candidate update. The SD uses all feasible stationary differences in the cumulative "
              "buffer. The reference check covers all four physical cost components."]
    _table(lines, ["Arm", "Iteration", "Days", "New states", "Buffer", "Suffixes", "Stationary SD",
                   "Max abs ΔF(r)", "1,000", "2,000", "3,000", "Best step", "Kept", "Rollout s", "Fit s", "Val s"],
           [[b["arm"], r["iteration"], ", ".join(map(str, r["days"])), r["fork_states"],
             r["buffer_states"], r["suffixes"], f"{r['sd_delta'][0]:.7f}", r["reference_abs_max"],
             *[f"{v['validation']:.5f}" for v in r["validation_history"]], r["best_step"],
             "yes" if r["iteration"] == b["best_iteration"] else "—",
             f"{r['rollout_s']:.2f}", f"{r['fit_s']:.2f}", f"{r['validation_s']:.2f}"]
            for b in fit["arch_b"] for r in b["iterations"]])
    lines += ["Vehicle-seconds and decisions cover the base episodes and all fork suffixes. "
              "Each base day counts once, plus that day's suffix vehicle-seconds divided by its "
              "base vehicle-seconds. Validation rollouts are counted separately. Wall times include "
              "all three iterations and validation."]
    _branch_costs(lines, fit["branch_budgets"])
    rounds, = [b["iterations"] for b in fit["arch_b"] if b["arm"] == A1]
    lines += ["The ArchB_L1 paired-branch simulator RL training audit compares the two objectives "
              "on identical feasible holds. Affected means at least one action changes background cost. "
              "The last columns give mean minimizing holds in seconds, taking the shorter hold for ties "
              "within 1e−9 s/pax. These are realized branch optima under the frozen continuations."]
    _table(lines, ["Core slot", "States", "Affected", "Changed optimum", "Core hold", "Stationary hold"],
           [[slot, sum(x["states"] for x in rows), sum(x["background_affected"] for x in rows),
             sum(x["different_hold"] for x in rows), f"{mean(x['core_hold_s'] for x in rows):.3f}",
             f"{mean(x['stationary_hold_s'] for x in rows):.3f}"]
            for slot, rows in enumerate(zip(*(r["welfare_by_slot"] for r in rounds)))])


def _audits(lines, trial):
    residuals = trial["summary"]["offline_residuals"]
    lines += ["### Independent action and value diagnostics", "",
              "At the selected RL1 offline weights we recomputed the core target on the behavior archive. "
              f"It averaged {residuals['mean']:+.5f} s/pax with SD {residuals['sd']:.5f}. "
              f"It was negative on {residuals['negative_fraction']:.3%} of decisions. "
              f"The {residuals['n_reference']:,} reference actions had a mean residual of "
              f"**{residuals['reference_mean']!r} s/pax** and the remaining actions "
              f"{residuals['other_mean']:+.5f} s/pax. The reference prediction is identically zero. "
              "Holding these weights, rows and traces fixed, subtracting the mean would have given "
              f"{residuals['reference_mismatched_mean']:+.6f} s/pax on reference actions. "
              f"The measured expectile minus mean was {residuals['reference_expectile_minus_mean']:+.6f} s/pax.", "",
              "Both frozen policies use their own Panel A stressed trajectories. Start estimates "
              "sum the first-decision mean value and measured initial costs. For each day-cell, "
              "16 evenly spaced core decisions pair a uniform alternative with the reference from "
              "the same restored prefix, exogenous tape and policy continuation. MAE compares "
              "predicted and realized differences on all pairs. Balanced sign accuracy averages "
              "the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select "
              "the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses "
              "the same predictions and the same 128 pairs, adding background passenger seconds "
              "per core passenger. It has its own informative subset under the same tie band."]
    _table(lines, ["Policy", "Starts", "MAPE", "Bias", "Pairs", "Beneficial", "Harmful", "Predicted cheaper",
                   "Coverage", "Balanced sign", "Paired MAE", "Mean regret"],
           [[TWINS[name][1], a["critic_n"], _percent(a["critic_mape"]), f"{a['critic_bias']:+.5f}",
             a["forks"], a["beneficial"], a["harmful"], sum(r["predicted"] < 0 for r in a["fork_rows"]),
             _percent(a["coverage"]), _percent(a["balanced_accuracy"]),
             f"{a['paired_mae']:.6f}", f"{a['mean_regret']:.6f}"]
            for name, field in AUDITS.items() for a in [trial[field]]])
    _table(lines, ["Policy", "Stationary pairs", "Outside band", "Stationary balanced sign", "Stationary paired MAE"],
           [[TWINS[name][1], a["forks"], a["stationary_informative"], _percent(a["stationary_balanced_accuracy"]),
             f"{a['stationary_paired_mae']:.6f}"] for name, field in AUDITS.items() for a in [trial[field]]])
    _table(lines, ["Held-out audit", "Full episodes", "Prefix replays", "Suffixes", "Wall s"],
           [[TWINS[name][1], a["episodes"], a["prefix_replays"], a["suffixes"], f"{a['wall_s']:.2f}"]
            for name, field in AUDITS.items() for a in [trial[field]]])


def _native(lines, native):
    lines += ["### Independent native SUMO 1.25.0 reconciliation", "",
              "Each engine recomputed its own decisions on both highlighted cells on each of the "
              "four Panel A days under link_one. The checks compare minimum dwell, release times, "
              "final exchanges, all visit fields, passenger carriers, boarding and exit clocks, "
              "and denials. Native stop and trip outputs are reconciled independently."]
    rows = []
    for arm in dict.fromkeys(t["arm"] for t in native["trials"]):
        trials = [t for t in native["trials"] if t["arm"] == arm]
        keys = ("different_visits", "different_passengers", "premature_departures",
                "missed_alightings", "teleports", "warnings")
        rows.append([arm, len(trials), *(sum(t[k] for t in trials) for k in keys),
                     sum(len(t["different_metrics"]) for t in trials),
                     f"{max(abs(t['delta_Y_core']) for t in trials):.9f}"])
    _table(lines, ["Arm", "Episodes", "Visit diffs", "Passenger diffs", "Premature", "Missed",
                   "Teleports", "Warnings", "Metric diffs", "Max abs ΔY"], rows)
    s = native["summary"]
    lines += [f"Exact parity on {s['exact_episodes']}/{s['episodes']} episodes across "
              f"{s['stop_visits']:,} stop visits and {s['passengers']:,} passengers. "
              f"Wall time was {native['wall_s']:.2f} s."]


def _aggregate_scorecard(lines, report):
    result = report["aggregate"]
    groups = result["groups"]
    seeds = result["seeds"]
    decisions = ", ".join(f"**{name} {status}**" for name, status in report["decisions"].items())
    lines += [f"## {len(seeds)}-seed scorecard for ROADMAP §4", "",
              f"Expansion decisions are {decisions}. Each gate requires a pass for every training seed.", "",
              ("Entries show the mean ± sample SD over training seeds. Each seed has the same eight "
               "evaluation days. The day-paired intervals above capture a separate source of variation."
               if len(seeds) > 1 else "One training seed provides no estimate of training-seed SD."), "",
              "### Core cost in seconds per passenger"]
    keys = ("Broad", "Panel A", "Panel B", *STRATA)
    _table(lines, ["Arm", *keys],
           [[arm] + [_spread(groups[k]["arms"][arm]["Y_core"]) for k in keys]
            for arm in groups["Broad"]["arms"]])
    lines += ["### Paired differences in seconds per passenger"]
    _table(lines, ["Contrast", *keys],
           [[label] + [_spread(groups[k]["contrasts"][label]) for k in keys]
            for label in groups["Broad"]["contrasts"]])
    lines += ["### Retention and negative controls", "",
              "Retention divides the paired live gain by the matched MPC gain within each seed. "
              "A nonpositive denominator leaves the ratio undefined. Fixed and split are restricted "
              "minus live costs. Shuffle loss is shuffled minus live. Residual is restricted minus "
              "shuffled. All four control columns use seconds per passenger."]
    _table(lines, ["Pair", *STRATA, "Fixed", "Split", "Shuffle loss", "Residual"],
           [[name] + [_spread(result["retention"][name][k], True) for k in STRATA]
            + [_spread(groups[k]["contrasts"][name+" live"]) for k in ("fixed", "split")]
            + [_spread(result[k][live]) for k in ("placebo_minus_live", "residual_gain")]
            for name, (_, live) in TWINS.items()])
    lines += [f"Matched MPC shuffle loss was {_spread(result['placebo_minus_live'][M1])} s/pax. "
              f"Residual gain was {_spread(result['residual_gain'][M1])} s/pax.", "",
              "Anchored retention below caps the restricted learner’s mean cost at the matched "
              "restricted MPC mean in each stratum. This prevents a weak restricted twin from "
              "inflating the gain. Both raw and anchored retention must reach 80% in the pooled "
              "stressed sample, H360 and H600. A nonpositive matched MPC gain fails the gate."]
    _table(lines, ["Pair", *STRATA],
           [[name] + [_spread(result["anchored_retention"][name][k], True) for k in STRATA]
            for name in TWINS])
    lines += ["### Held-out Panel A diagnostics and CPU latency"]
    _table(lines, ["Policy", "Start MAPE", "Start bias", "Core balanced sign", "Core paired MAE", "Mean regret",
                   "Stationary balanced sign", "Stationary paired MAE"],
           [[TWINS[name][1]] + [_spread(result[field][k], k == "critic_mape" or k.endswith("accuracy"))
                                for k in ("critic_mape", "critic_bias", "balanced_accuracy",
                                          "paired_mae", "mean_regret", "stationary_balanced_accuracy",
                                          "stationary_paired_mae")] for name, field in AUDITS.items()])
    residuals = result["offline_residuals"]
    lines += ["Round 3B reported −27.74 s/pax on reference actions. "
              "The selected offline RL1 checkpoints now have a mean post-fit residual of "
              f"{_spread(residuals['reference_mean'])} s/pax on reference actions and "
              f"{_spread(residuals['other_mean'])} on other actions. At the same Round 3E weights, "
              f"the previous subtraction gives {_spread(residuals['reference_mismatched_mean'])} "
              "s/pax on reference actions. Matching the continuation "
              "and subtraction removes the algebraic expectile–mean shift. Finite samples, "
              "value error and the behavior mixture can still give a nonzero reference mean. "
              "Only the paired forks compare actions at the same state.", "",
              "CPU measurements are in milliseconds with 1,000 warm requests per controller per seed."]
    _table(lines, ["Controller", "Cold", "p50", "p95", "p99", "Max", "Missed"],
           [[arm] + [_spread(r[k]) for k in ("cold", "p50", "p95", "p99", "max", "missed_one_second")]
            for arm, r in result["latency"].items()])
    s = result["native"]
    lines += ["### Native parity and paired-branch training costs", "",
              f"SUMO 1.25.0 matched {s['exact_episodes']}/{s['episodes']} episodes. "
              f"The visit difference count was {s['different_visits']}/{s['stop_visits']:,} and the "
              f"passenger difference count was {s['different_passengers']}/{s['passengers']:,}. "
              f"Maximum absolute ΔY was {s['max_abs_delta_Y_core']:.9f} s/pax. The native checks found "
              f"{s['premature_departures']} premature departures, {s['missed_alightings']} missed "
              f"alightings, {s['teleports']} teleports and {s['warnings']} warnings.", "",
              "Training costs sum all four independent paired-branch fits for every seed. "
              "The base and validation counts include repeated use of the same authorized days "
              "across fits. Wall seconds are summed over parallel jobs. "
              f"This invocation took {report['wall_s']:,.2f} s before rendering."]
    _branch_costs(lines, {"ArchB total": result["branch_budget"]})
    lines += ["### Side-by-side gate decisions", "",
              "RL uses unbranched trajectories, BC uses supervised MPC labels, and ArchB uses "
              "paired-branch simulator RL. BC has no value or counterfactual difference target. "
              "N/A marks those two inapplicable gates. Each cell lists seed results in order "
              + ", ".join(map(str, seeds)) + ", followed by the all-seed decision. "
              "The engineering comparison, strict zero completion loss and shuffle test are "
              "reported separately from point superiority and the 0.10 pp completion bound. "
              "Independent review remains outstanding."]
    thresholds = {
        "Matched MPC information": "Matched MPC gain > 0 in both panels",
        "Learned live gain": "Learned live gain > 0 in both panels",
        "Numerical 80% retention": "Raw and anchored retention ≥ 80% pooled, H360 and H600",
        "Point superiority": "G_learn ≥ 0 vs full MPC",
        "Best low-compute rival": "Gain ≥ 0 vs best low-compute rival",
        "Engineering margin": "Loss ≤ 1 s/pax and lower p99 vs full MPC",
        "Core completion": "Core completion loss ≤ 0.10 pp",
        "Strict core completion": "Core completion loss ≤ 0.00 pp",
        "Background completion": "Background completion loss ≤ 0.10 pp",
        "Core harm": "Core harm ≤ 5 s/pax per cell",
        "Background harm": "Background harm ≤ 5 s/pax per cell",
        "Start value": "Start-value MAPE < 10%",
        "Action sign": "Balanced action-sign accuracy ≥ 70%",
    }
    rows = []
    for label in result["gates"]:
        row = [thresholds.get(label, label)]
        for prefix in PREFIX.values():
            g = result[prefix+"gates"].get(label)
            row.append("N/A" if g is None else " / ".join(g["per_seed"]) + f" → **{g['status']}**")
        rows.append(row)
    _table(lines, ["Roadmap gate or diagnostic", "RL", "BC", "ArchB"], rows)

    checked = sum(row["own_token_checks"][live] for trial in report["trials"]
                  for row in trial["fast"] if row["condition"] == "shuffle"
                  for _, live in TWINS.values())
    pairs = [trial["summary"][prefix+"checks"] for trial in report["trials"] for prefix in PREFIX.values()]
    guarded = sum(check["restricted_donor_guard"] for check in pairs)
    lines += ["### Round 3E verification", "",
              f"- **P0-01** All {checked:,} learned placebo decisions preserved the recipient's "
              "local vector, four own-line slots and their validity bits byte for byte across "
              "live, shuffled and restricted views.",
              f"- **P1-01** Each of the {len(pairs)} retention decisions requires positive matched "
              "MPC gains and six nonnegative margins. Each seed's scorecard shows the raw and "
              "anchored margins for the pooled stressed cells, H360 and H600.",
              f"- **P2-02** In {guarded}/{len(pairs)} learned pairs, both checkpoints ran with "
              "the restricted mask and a trap donor on 32 training observations without calling it.", ""]


def _compare_rounds(lines, comparison):
    previous, current = comparison["round3c"], comparison["round3e"]
    lines += ["### Round 3C → Round 3E", "",
              "Each entry compares three-seed means on the same eight evaluation days. "
              "Lower costs, errors and latencies are better. Higher gains, retention and sign accuracy "
              "are better. Changes combine the effects of all revisions. The same panels were used "
              "in both rounds, so this comparison is developmental.", "",
              f"The archived Round 3C report has SHA-256 `{previous['source_sha256']}`. "
              "Its extracted means and sample SDs are in `round3c_baseline.json`."]
    labels = {"restricted_validation": "Restricted validation Y (s/pax)",
              "live_validation": "Live validation Y (s/pax)",
              "restricted_Y": "Restricted evaluation Y (s/pax)", "live_Y": "Live evaluation Y (s/pax)",
              "background_Y": "Live background Y (s/pax)", "G_learn": "G_learn (s/pax)",
              "vs_one_move": "Gain vs one move (s/pax)", "panel_A": "Panel A live gain (s/pax)",
              "panel_B": "Panel B live gain (s/pax)", "retention": "Stressed retention",
              "anchored_retention": "Anchored retention", "critic_mape": "Start MAPE",
              "balanced_accuracy": "Core balanced sign", "paired_mae": "Core paired MAE (s/pax)",
              "p99": "CPU p99 (ms)"}
    rows = []
    for key, label in labels.items():
        cells = [label]
        for name in TWINS:
            if key not in current[name]:
                cells.append("N/A")
                continue
            before = previous["metrics"][name][key]["mean"]
            after = current[name][key]["mean"]
            fmt = ".2%" if key in ("retention", "anchored_retention", "critic_mape", "balanced_accuracy") else ".4f"
            cells.append(" → ".join("undefined" if x is None else format(x, fmt) for x in (before, after)))
        rows.append(cells)
    _table(lines, ["Measure", "RL", "BC", "ArchB"], rows)


def render_markdown(report):
    lines = ["# Network B Pilot 1C falsification study, Round 3E", "",
             f"**Expansion decision — {report['decision']}**", "",
             *[f"- **{name}** — {description}" for name, description in report["methods"].items()], "",
             f"Base commit `{report['commit']}` with working-tree source hashes in the JSON. "
             f"Torch {report['torch']} on CPU. SUMO 1.25.0. "
             "The primary link_one forecast extrapolates the measured first approach link only. "
             "All choices used training and validation days. Panel A (12001–12004) "
             "and Panel B (12101–12104) entered the evaluation only after freezing the policies. "
             "No closed development or sealed confirmation days entered this pilot.", "",
             "Round 3E reserves the first four vehicle slots for the own line and the last four "
             "for the rival line (P0-01). Each line selects its nearest tokens independently. "
             "At a fixed recipient state, masking or shuffling rival events preserves every "
             "own-line token and validity bit. Restricted actors never call placebo donors "
             "(P2-02). The numerical retention gate now requires both raw and anchored margins "
             "to be nonnegative in all three strata (P1-01).", "",
             "The primary cost is 2W + V in seconds per core passenger. Positive differences favor "
             "the second policy. Each of the 16 recurring cells has weight 1/16 within a day. "
             "Intervals use two-sided Student t limits on whole-day paired means, with eight days "
             "overall and four days in each panel. Intervals describe traffic-day variation for "
             "each fixed training seed. All outcomes are developmental.", ""]
    _headline(lines, report)
    lines += ["## Training choices", "",
             "The behavior mixture and each matched teacher use the same 48 traffic tapes. "
             "The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic "
             "and uniform feasible commands. Each logged transition has both observation masks. "
             "All arms use the same integer menu except the historical own_line_h_H sensitivity, "
             "which retains stop 6. The merge and analytic rules use nearest feasible projection. "
             "The common MPC price minimizes mean training Y across the two planners. "
             "When an individual price equals the common price, both rows report the same "
             "rollout for that planner and observation mask.", ""]
    prices = report["prices"]
    _table(lines, ["Penalty", "Restricted Y", "Live Y", "Mean Y"],
           [[v] + [f"{prices['costs'][key][i]:.6f}" for key in ("L0", "L", "matched")]
            for i, v in enumerate(prices["grid"])])
    lines.append(f"Shared price {prices['matched']}, individual prices {prices['L0']} and {prices['L']}. "
                 f"Search used {prices['episodes']} fast episodes in {prices['wall_s']:.2f} s.")
    _table(lines, ["Archive", "Teacher", "Teacher Y", "Days", "Decisions", "Wall s", "SHA-256"],
           [[name, x.get("teacher_arm", "none"), f"{x['Y_core']:.6f}" if "teacher_arm" in x else "—",
             x["days"], x["decisions"], f"{x['rollout_wall_s']:.2f}", x["sha256"]]
            for name, x in report["archives"].items()])
    lines += ["All three archives contain 21,504 decisions with two byte-identical 19-element local "
              "vectors per decision. The published nominal rate and stop-specific captive and shared "
              "rates are scaled by headway and capacity. The tracker removes pressure and shocks "
              "before computing the priors. Both the plain and quadratic actors use all 19 inputs. "
              "Two Linear, LayerNorm and SiLU stages encode each input block. The actor combines "
              "19 local features with 64 pooled vehicle features. The separate critic combines the "
              "19 local features with two clock features. Linear layers use standard PyTorch initialization. "
              "Subtracting the reference score gives an exact zero at own_skip6 for every head.", "",
              "### BC students", "",
              "BC_MPC_student_L1 (JSON key BC_MPC_student) learns L_MPC_matched decisions. "
              "BC_MPC_student_L0 uses the restricted mask and L0_MPC_matched labels. "
              "The two students use the same architecture. The teacher cost averages daily "
              "core passenger costs. Both use 10,000 AdamW updates in batches of 256 with weight decay 0.0001 "
              "and cosine decay from 0.001 to 0.0001, retaining the lowest validation cost "
              "across evaluations every 2,000 updates.", "",
              "The scores below separate final training fit from validation-based selection. "
              "Intermediate holds count predictions at 15, 30 and 45 seconds out of 21,504 training decisions."]
    _table(lines, ["Seed", "Student", "Final CE", "Train accuracy", "Intermediate holds",
                   "Selected step", "Validation Y"],
           [[fit["seed"], r["arm"], f"{r['ce']:.6f}", _percent(r["train_acc"]),
             sum(r["train_command_counts"][str(k)] for k in (15, 30, 45)),
             r["best_step"], f"{r['validation']:.5f}"]
            for fit in report["training"] for r in fit["offline"] if r["arm"] in ("BC_MPC_student_L0", B1)])
    lines += [
              "### Architecture A, unbranched trajectory-only RL", "",
              "RL fits only logged trajectories. Its action forks are held-out diagnostics. "
              "Only the value branches receive the normalized clock and remaining core fraction. "
              "The critic uses the same local information under both masks. The actor also "
              "receives the masked vehicle set. Mean calibration under greedy deployment is "
              "an empirical check. The mean head fits complete returns and the lower cost expectile (0.25) supplies "
              "offline continuation values for physical-time λ-returns with a 600 s decay horizon. "
              "The action head subtracts the same frozen value used in continuation. Offline and "
              "older replay use the lower expectile, and fresh online rows use the mean. Each "
              "cost is standardized by its own residual SD. "
              "Greedy decisions minimize core cost. The three other costs provide auxiliary targets.", "",
              "Offline RL fitting uses 10,000 Adam updates at 0.0003 with batch size 256. "
              "RL refreshes frozen targets every 500 updates. The conservative penalty uses "
              "temperature 1 in advantage units and α in {0.01, 0.05} for offline fitting only. "
              "Online training adds four new days per batch with exploration falling from 10% to 2%. "
              "Each batch uses 150 AdamW updates at learning rate and weight decay 0.0001, "
              "with gradient norm clipped at 1 throughout RL fitting. New days use on-policy "
              "traces with frozen mean continuation and complete returns for the mean head. "
              "Earlier trajectories receive fresh one-step targets with mean continuation for "
              "the mean head and lower expectile continuation for the other heads. Warm starts carry no "
              "offline transitions into replay. Only days 11201–11208 select the regularizer "
              "and the best checkpoint, including batch zero. RL1_online24 and RL1_scratch72 "
              "use cold-initialized weights with shared offline return normalization (`mu`, `sd`) "
              "from the behavior archive (P2-01). Both arms validate own_skip6 "
              "before fitting and explore around it on the first batch. They deploy own_skip6 if "
              "no later batch improves its validation cost. Dropout validation "
              "averages both masks.", "",
              "### Architecture B, paired-branch simulator RL", "",
              "The first base and continuation policies use own_skip6. Three iterations use eight "
              "disjoint ONLINE days each, covering 11101–11124. Each iteration covers the complete "
              "headway × demand ratio × pressure factorial. Each day contributes the second visit "
              "in each of 64 strata crossing direction, control stop and 900 s core interval. "
              "A singleton contributes its only visit. Missing strata stop the run. "
              "After the full tape is drawn the simulator separates the two directions, whose "
              "routes, queues, passengers and observations are disjoint. Both interacting lines "
              "remain together. Each base episode covers both directions. Only the affected "
              "direction is simulated and charged again in each suffix. Every feasible "
              "hold, including the reference, runs to the horizon on the same traffic tape "
              "under that arm's frozen continuation. Differences from the reference use "
              "directional core and background passenger costs, unfinished core fraction and "
              "active bus-hours. No MPC teacher or fluid surrogate enters this training. "
              "The stationary ResidualQ actor uses the same masked vehicle set and menu at "
              "deployment with no simulator calls.", "",
              "ArchB_L0 uses only its own restricted continuation. ArchB_L1 uses live observations "
              "with the local quadratic feature, and ArchB_plain removes that feature. "
              "ArchB_drop shares weights across masks and randomizes the rival channel with "
              "probability 0.5, using common bus-stop mask draws for paired continuations. "
              "All training tapes are coupled. The uncoupled controls test unseen layouts.", "",
              "The first target is ΔY_stationary = ΔY_core + (N_bg / N_core) × ΔY_bg. This prices "
              "every passenger's 2W + V equally in seconds per core passenger. Whenever ΔY_bg is "
              "zero it recovers ΔY_core exactly. The three auxiliary targets remain ΔY_bg, Δu and ΔB. "
              "Training standardizes each target over all feasible actions in the cumulative buffer. "
              "Sampling weights are 1, 0.5 and 0.25 from newest to oldest. The final buffer contains "
              "1,536 states per fit. The loss adds stationary MSE, 0.1 times mean auxiliary MSE and "
              "0.1 times regret-weighted softmin cross-entropy. The temperature is 0.25 in stationary "
              "SD units and the range weight is capped at 2. A separate mean "
              "head fits normalized Monte Carlo returns from all base trajectories collected so far. "
              "Start MAPE tests how these estimates transfer to the selected greedy policy. Each iteration "
              "uses 3,000 AdamW updates in batches of 64 with cosine decay from 0.001 to "
              "0.0001, weight decay 0.001 and gradient norm clipping at 1. The eight validation "
              "days select the lowest core cost at updates 1,000, 2,000 and 3,000. Each iteration's "
              "winner supplies the next continuation. The best of all nine checkpoints is deployed. "
              "Dropout selection averages "
              "the two validation masks.", ""]
    for trial, fit in zip(report["trials"], report["training"]):
        s = trial["summary"]
        groups = s["groups"]
        lines += [f"## Training seed {trial['seed']}", "", "### Decision scorecard"]
        _table(lines, ["Pair", "Gate", "Status", "Evidence"],
               [[name, key, value["status"], value["evidence"]]
                for name, prefix in PREFIX.items() for key, value in s[prefix+"gates"].items()])
        broad = groups["Broad"]["arms"]
        lines += ["Each retention cell shows raw / anchored retention relative to the matched MPC "
                  "live gain. The anchor uses the lower of the two restricted mean costs "
                  "(learned and matched MPC) in that stratum. The restricted loss column "
                  "compares each restricted learner to restricted MPC on the broad panel. "
                  "Waiting, riding and total changes compare each live learner with full MPC "
                  "on that same panel in seconds per passenger."]
        rows = []
        for name, (restricted, live) in TWINS.items():
            ratios = s["retention"][name]
            anchored = s["anchored_retention"][name]
            rows.append([name] + [f"{_percent(ratios[k])} / {_percent(anchored[k])}" for k in STRATA]
                        + [f"{broad[restricted]['Y_core']-broad[M0]['Y_core']:+.5f}"]
                        + [f"{broad[live][m]-broad[M1][m]:+.5f}" for m in ("W_core", "V_core", "Y_core")])
        _table(lines, ["Pair", *STRATA, "Restricted loss", "ΔW", "ΔV", "ΔY"], rows)
        lines += ["The point and engineering claims are separate. The engineering check allows "
                  "1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 "
                  "aspiration is descriptive. The gate subtracts 80% of matched MPC live gain "
                  "from each of the raw and anchored gains. The paired differences table reports "
                  "raw margins. The low-compute rivals are one_move_MPC, the live student and own_skip6. "
                  "When assessing the student, we exclude self-comparisons.", "",
                  "### Validation and interaction budget", "",
                  f"The trajectory and student training pool had run for {fit['wall_s']:.2f} s "
                  "when this seed was recorded. "
                  "The following times include each candidate’s own validation overhead. "
                  f"The core Monte Carlo return SD is {fit['normalization'][1][0]:.4f} s/pax. "
                  "Advantage SD uses the final offline target refresh and the same physical units."]
        _table(lines, ["Offline arm", "Alpha", "Validation Y", "Advantage SD", "Reference n",
                       "Post-fit mean residual", "Mismatched mean", "Updates", "Wall s"],
               [[r["arm"], r["alpha"] if r["alpha"] is not None else "BC", f"{r['validation']:.5f}",
                 f"{r['sd_A'][0]:.4f}" if r["sd_A"] is not None else "—",
                 r.get("n_reference") or "—", r.get("reference_mean") if r.get("n_reference") else "—",
                 r.get("reference_mismatched_mean") if r.get("n_reference") else "—",
                 r["steps"], f"{r['wall_s']:.2f}"] for r in fit["offline"]])
        lines += ["The post-fit core target on reference actions equals its residual in s/pax. "
                  "For online models this uses replay through the selected batch, with the newest "
                  "batch centered at the mean. Batch zero has no selected replay."]
        _table(lines, ["Online arm", "Offline α", "Initial Y", "Best batch", "Validation Y", "Days",
                       "Decisions", "Unique holds", "Reference n", "Post-fit mean residual", "Mismatched mean",
                       "Updates", "Wall s"],
               [[r["arm"], fit["selected_alpha"].get(r["arm"], "none"), f"{r['initial_validation']:.5f}",
                 r["best_batch"], f"{r['validation']:.5f}", 4*len(r["batches"]), r["decisions"], r["unique_actions"],
                 r["n_reference"] or "—", r["reference_mean"] if r["n_reference"] else "—",
                 r["reference_mismatched_mean"] if r["n_reference"] else "—",
                 r["steps"], f"{r['wall_s']:.2f}"] for r in fit["online"]])
        _training_diagnostics(lines, fit)
        _table(lines, ["Frozen checkpoint", "SHA-256"],
               [[name, r["sha256"]] for name, r in fit["checkpoints"].items()])
        lines += ["### Paired differences in seconds per passenger", "",
                  "G_learn subtracts each live learner's Y from the comparator's Y. "
                  "A live gain subtracts the live twin's Y from its restricted twin's Y. "
                  "Intervals are paired by day."]
        keys = ("Broad", "Panel A", "Panel B", "Stressed", "H360", "H600")
        _table(lines, ["Contrast", *keys],
               [[metric] + [_ci(groups[k]["contrasts"][metric]) for k in keys]
                for metric in groups["Broad"]["contrasts"]])
        lines.append("H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. "
                     "Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.")
        _table(lines, ["Arm", "A mean Y", "B mean Y", "Stressed Y"],
               [[arm] + [f"{groups[k]['arms'][arm]['Y_core']:.5f}" for k in keys[1:4]]
                for arm in groups["Broad"]["arms"]])
        for key in ("Broad", "H360", "H600"):
            _outcomes(lines, key, groups[key]["arms"])

        lines.extend(["### Forecast companions and empirical negative controls", "",
                      "The fixed and split layouts have zero flexible share and four berths. "
                      "Both pass rival tokens to the live neural controllers. The table reports "
                      "actual restricted minus live costs. Signals retain link_one. Launch exposes "
                      "the speed cap at launch. These rows use the same eight days per stratum. "
                      "Nonzero paired differences in the captive layouts can reflect differences "
                      "between fitted policies. These two controls have no prespecified pass threshold."])
        conditions = ("signals", "launch", "fixed", "split")
        live_gains = ("MPC live", "RL live", "BC live", "ArchB live", "Dropout live", "ArchB dropout live")
        _table(lines, ["Condition", *live_gains, "RL1 Y", "BC1 Y", "ArchB1 Y"],
               [[key] + [_ci(groups[key]["contrasts"][m]) for m in live_gains]
                + [f"{groups[key]['arms'][a]['Y_core']:.5f}" for a in (R1, B1, A1)]
                for condition in conditions for key in (condition, condition+" H360", condition+" H600")])
        lines.append("The placebo uses an independent own_skip6 donor for each day and stratum, aligned "
                     "by the scheduled origin. Only rival event channels change. Positive shuffled "
                     "minus live cost indicates a benefit from correct alignment. The residual is the "
                     "restricted twin’s cost minus shuffled cost.")

        def shuffle_row(arm):
            original = groups["Stressed"]["arms"]
            shuffled = groups["shuffle"]["arms"][arm]["Y_core"]
            return [arm, f"{original[arm]['Y_core']:.5f}", f"{shuffled:.5f}",
                    _ci(s["placebo_minus_live"][arm]), _ci(s["residual_gain"][arm])]

        _table(lines, ["Arm", "Live Y", "Shuffled Y", "Shuffled minus live", "Residual gain"],
               [shuffle_row(a) for a in s["placebo_minus_live"]])
        for restricted, live in ((M0, M1), *TWINS.values()):
            base = groups["Stressed"]["arms"][restricted]["Y_core"]
            observed = base - groups["Stressed"]["arms"][live]["Y_core"]
            placebo = s["residual_gain"][live]["mean"]
            interpretation = ("had no positive gain to remove" if observed <= 0 else
                              "lost its positive gain after shuffling" if placebo <= 0 else
                              "retained a positive gain after shuffling")
            lines.extend([f"{_display(live)} {interpretation} ({observed:+.5f} to {placebo:+.5f} s/pax).", ""])
        lines += ["### Safeguards by operating cell", "",
                  "Each entry is the worst mean loss across the matched planners and applicable "
                  "low-compute rivals over eight days. Completion losses are percentage points. "
                  "The JSON lists all comparator-level losses."]
        rows = []
        for name, prefix in PREFIX.items():
            comparisons = s[prefix+"safeguards"]["comparisons"]
            for cell in dict.fromkeys(tuple(r["cell"]) for r in comparisons):
                subset = [r for r in comparisons if tuple(r["cell"]) == cell]
                rows.append([name, str(cell)] + [f"{max(r[k] for r in subset):.5f}"
                                                 for k in ("core", "bg", "completion_pp", "bg_completion_pp")])
        _table(lines, ["Pair", "Cell", "Core harm", "Background harm", "Core loss pp", "Background loss pp"], rows)

        _audits(lines, trial)
        lines += ["### CPU batch-one latency in milliseconds", "",
                  f"{trial['latency']['cpu']}. One thread. Cold is the first controller request "
                  "with weights resident. Each subsequent request includes queue and load extraction, "
                  "ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. "
                  "The missed column counts requests exceeding one simulation second."]
        _table(lines, ["Controller", "Cold", "p50", "p95", "p99", "Max", "Missed"],
               [[arm] + [f"{t[k]:.6f}" for k in ("cold", "p50", "p95", "p99", "max")]
                + [t["missed_one_second"]] for arm, t in trial["latency"]["arms"].items()])
        _native(lines, trial["native"])
        lines += ["", f"The {sum(len(r['arms']) for r in trial['fast']):,} fast results include "
                  "per-direction passenger cost and fleet time checks through the full tail. "
                  "The absolute passenger-cost tolerance was 1e-9 s/pax.", ""]
        if trial.get("shared_comparators"):
            lines += ["The fixed nonlearned comparisons share the seed-42 runs from this replication "
                      "after checking the manifest, forecast, layout and donor. Every learned policy, "
                      "native comparison and CPU benchmark ran separately for this seed.", ""]
    if "merge_audit" in report:
        lines += ["### Merge correction audit", "",
                  "The initial seed-42 verification matched 47 of 48 episodes. On day 12001 at H360, "
                  "a westbound bus leaving premerge one second later had priority in SUMO. FIFO admission "
                  "in the original fast simulator changed 71 visits and 257 passenger records. The "
                  "absolute welfare difference was 2.946250 s/pax. Two-bus fixtures with offsets "
                  "from −6 to +6 s in each direction established the right-of-way rule. "
                  "The pilot applies the rule to all single-berth runs, independently of forecast "
                  "and policy. Legacy configurations retain their original admission order.", "",
                  "Replaying the original frozen checkpoints with corrected physics matched 48/48 "
                  "episodes. The current study retains that physical correction and applies the "
                  "revised learning and selection protocol above. Panel A was used to diagnose simulator "
                  "parity and remains development evidence. The separate merge_audit.json retains "
                  "the discrepancy, the matched replay and the original checkpoint digests.", ""]
    lines.extend(["", "### Reproduction", "",
                  "Run in the pinned LSTM-RL environment from the repository worktree.", "",
                  "```bash", "python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds "
                  + " ".join(str(t["seed"]) for t in report["training"]),
                  "python -m bus_h2o.network_b_pilot1c.verify_ledgers", "```", "",
                  "Generated archives and checkpoints are under `diagnostics/artifacts/`. "
                  "The JSON includes seed partition hashes, source hashes, training schedules, "
                  "checkpoint digests, per-day results, comparisons, forks and gate decisions.", ""])
    if "round_comparison" in report:
        _compare_rounds(lines, report["round_comparison"])
    _aggregate_scorecard(lines, report)
    return "\n".join(lines)
