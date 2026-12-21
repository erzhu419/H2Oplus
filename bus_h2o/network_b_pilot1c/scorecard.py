"""English rendering of the machine-readable paired study."""

from .report import M0, M1, R0, R1


def _table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)])
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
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


def render_markdown(report):
    lines = ["# Network B Pilot 1C falsification study", "",
             f"**Expansion decision — {report['decision']}**", "",
             f"Base commit `{report['commit']}` with working-tree source hashes in the JSON. "
             f"Torch {report['torch']} on CPU. SUMO 1.25.0. "
             "The primary forecast extrapolates the measured first approach link only. "
             "No closed development or sealed confirmation days entered this pilot.", "",
             "The primary cost is 2W + V in seconds per core passenger. Positive differences favor "
             "the second policy. Each of the 16 recurring cells has weight 1/16 within a day. "
             "Intervals use two-sided Student t limits on whole-day paired means, with eight days "
             "overall and four days in each panel. Intervals describe traffic-day variation for "
             "each fixed training seed. All outcomes are developmental.", "",
             "### Training choices", "",
             "The 48 synthetic behavior days and separate teacher days use the same traffic tapes. "
             "The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic "
             "and uniform feasible commands. Each logged transition has both observation masks. "
             "All arms use the same integer menu except the historical own_line_h_H sensitivity, "
             "which retains stop 6. The merge and analytic rules use nearest feasible projection. "
             "The common MPC price minimizes mean training Y across the two planners.", ""]
    prices = report["prices"]
    _table(lines, ["Penalty", "Restricted Y", "Live Y", "Mean Y"],
           [[v] + [f"{prices['costs'][key][i]:.6f}" for key in ("L0", "L", "matched")]
            for i, v in enumerate(prices["grid"])])
    lines.append(f"Shared price {prices['matched']}, individual prices {prices['L0']} and {prices['L']}. "
                 f"Search used {prices['episodes']} fast episodes in {prices['wall_s']:.2f} s.")
    _table(lines, ["Archive", "Days", "Decisions", "Wall s", "SHA-256"],
           [[name, x["days"], x["decisions"], f"{x['rollout_wall_s']:.2f}", x["sha256"]]
            for name, x in report["archives"].items()])
    lines.extend(["The four heads use fixed offline return means and standard deviations, including "
                  "for the two random-initialization controls. Greedy decisions minimize core cost. "
                  "The other heads supply auxiliary training targets. The local prior divides by "
                  "60 times capacity. Conservative learning uses temperature 1, 10,000 Adam updates "
                  "at 0.0003 with batch size 256, and a frozen behavior expectation refreshed every "
                  "250 updates. The supervised student receives only teacher labels. Each online batch "
                  "uses four new days, 500 updates, 75% physical-time trace loss with 600 s decay and "
                  "25% complete return loss. Exploration falls from 10% to 2%. Only days 11201–11208 "
                  "select the regularizer and best post-batch checkpoint. Dropout validation averages "
                  "both masks. No fresh outcomes enter fitting, and forks provide diagnostics only.", ""])
    for trial, fit in zip(report["trials"], report["training"]):
        s = trial["summary"]
        groups = s["groups"]
        lines += [f"## Training seed {trial['seed']}", "", "### Decision scorecard"]
        _table(lines, ["Gate", "Status", "Evidence"],
               [[key, value["status"], value["evidence"]] for key, value in s["gates"].items()])
        stressed = groups["Stressed"]["contrasts"]
        mpc, learned = (stressed[k]["mean"] for k in ("MPC live", "RL live"))
        ratio = f"{learned/mpc:.3%}" if mpc > 0 else "undefined for a nonpositive MPC gain"
        lines.extend([f"Stressed retention is {ratio}. The matched planner gains {mpc:+.6f} s/pax "
                      f"and the learned twin gains {learned:+.6f} s/pax. "
                      f"The broad restricted learner costs "
                      f"{groups['Broad']['arms'][R0]['Y_core']-groups['Broad']['arms'][M0]['Y_core']:+.6f} "
                      "s/pax relative to the restricted planner.", ""])
        broad = groups["Broad"]["arms"]
        w = broad[R1]["W_core"] - broad[M1]["W_core"]
        v = broad[R1]["V_core"] - broad[M1]["V_core"]
        fixed, split = [groups[k]["contrasts"]["RL live"]["mean"] for k in ("fixed", "split")]
        placebo = groups["Stressed"]["arms"][R0]["Y_core"] - groups["shuffle"]["arms"][R1]["Y_core"]
        lines.extend([f"Relative to full MPC, RL1 changes waiting time by {w:+.6f} and in-vehicle "
                      f"time by {v:+.6f} s/pax. Weighting waiting twice gives a net change of "
                      f"{2*w+v:+.6f} s/pax. The student costs "
                      f"{broad['BC_MPC_student']['Y_core']-broad[M1]['Y_core']:+.6f} s/pax relative "
                      "to full MPC.", ""])
        if placebo > 0 and min(fixed, split) > learned:
            lines.extend([f"The negative controls undermine attribution to live information. "
                          f"The learned gap remains {placebo:+.6f} s/pax after donor shuffling and "
                          f"grows to {fixed:+.6f} and {split:+.6f} in the two captive layouts. "
                          "Separate training can produce a large difference between policies even "
                          "where rival timing has little physical relevance. The numerical retention "
                          "ratio therefore overstates the evidence for the learned mechanism.", ""])
        lines += ["The point and engineering claims are separate. The engineering check allows "
                  "1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 "
                  "aspiration is descriptive. The retention margin subtracts 80% of matched MPC "
                  "live gain from learned live gain. Both highlighted strata and their average "
                  "are shown. A weak restricted learner cannot establish competitiveness.", "",
                  "### Validation and interaction budget", "",
                  f"Training elapsed time was {fit['wall_s']:.2f} s with concurrent jobs. "
                  "The following times include each candidate’s own validation overhead."]
        _table(lines, ["Offline arm", "Alpha", "Validation Y", "Updates", "Wall s"],
               [[r["arm"], r["alpha"] if r["alpha"] is not None else "BC", f"{r['validation']:.5f}",
                 r["steps"], f"{r['wall_s']:.2f}"] for r in fit["offline"]])
        _table(lines, ["Online arm", "Alpha", "Best batch", "Validation Y", "Days", "Decisions",
                       "Unique holds", "Updates", "Wall s"],
               [[r["arm"], fit["selected_alpha"].get(r["arm"], "none"), r["best_batch"],
                 f"{r['validation']:.5f}", 4*len(r["batches"]), r["decisions"], r["unique_actions"],
                 r["steps"], f"{r['wall_s']:.2f}"] for r in fit["online"]])
        _table(lines, ["Frozen checkpoint", "SHA-256"],
               [[name, r["sha256"]] for name, r in fit["checkpoints"].items()])
        lines += ["### Paired differences in seconds per passenger", ""]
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
                      "the speed cap at launch. These rows use the same eight days per stratum."])
        conditions = ("signals", "launch", "fixed", "split")
        _table(lines, ["Condition", "MPC live", "RL live", "Dropout live", "BC Y", "RL1 Y"],
               [[key] + [_ci(groups[key]["contrasts"][m]) for m in ("MPC live", "RL live", "Dropout live")]
                + [f"{groups[key]['arms'][a]['Y_core']:.5f}" for a in ("BC_MPC_student", R1)]
                for condition in conditions for key in (condition, condition+" H360", condition+" H600")])
        lines.append("The placebo uses an independent own_skip6 donor for each day and stratum, aligned "
                     "by the scheduled origin. Only rival event channels change. Positive shuffled "
                     "minus live cost indicates a benefit from correct alignment. The residual is the "
                     "restricted twin’s cost minus shuffled cost when a twin exists.")
        def shuffle_row(arm):
            original = groups["Stressed"]["arms"]
            shuffled = groups["shuffle"]["arms"][arm]["Y_core"]
            restricted = {M1: M0, R1: R0}.get(arm)
            remaining = f"{original[restricted]['Y_core'] - shuffled:+.5f}" if restricted else "n/a"
            return [arm, f"{original[arm]['Y_core']:.5f}", f"{shuffled:.5f}",
                    _ci(s["placebo_minus_live"][arm]), remaining]

        _table(lines, ["Arm", "Live Y", "Shuffled Y", "Shuffled minus live", "Residual gain"],
               [shuffle_row(a) for a in s["placebo_minus_live"]])
        for live, restricted in ((R1, R0), (M1, M0)):
            base = groups["Stressed"]["arms"][restricted]["Y_core"]
            observed = base - groups["Stressed"]["arms"][live]["Y_core"]
            placebo = base - groups["shuffle"]["arms"][live]["Y_core"]
            interpretation = ("had no positive gain to remove" if observed <= 0 else
                              "lost its positive gain after shuffling" if placebo <= 0 else
                              "retained a positive gain after shuffling")
            lines.extend([f"{live} {interpretation} ({observed:+.5f} to {placebo:+.5f} s/pax).", ""])
        lines += ["### Safeguards by operating cell", "",
                  "Each entry is RL1’s worst mean loss across the matched restricted and live planners, "
                  "one-move planner, student and own_skip6 over eight days. Background completion is "
                  "shown separately. The JSON lists all comparator-level losses."]
        comparisons = s["safeguards"]["comparisons"]
        rows = []
        for cell in dict.fromkeys(tuple(r["cell"]) for r in comparisons):
            subset = [r for r in comparisons if tuple(r["cell"]) == cell]
            rows.append([str(cell)] + [f"{max(r[k] for r in subset):.5f}"
                                      for k in ("core", "bg", "completion_pp", "bg_completion_pp")])
        _table(lines, ["Cell", "Core harm", "Background harm", "Core loss pp", "Background loss pp"], rows)

        audit = trial["audit"]
        lines += ["### Independent action and value diagnostics", "",
                  f"Panel A stressed starts use first-decision values plus measured initial costs. "
                  f"Mean signed error was {audit['critic_bias']:+.5f} s/pax. "
                  f"Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference "
                  f"action and the reference share a restored prefix, traffic tape and greedy continuation. "
                  f"Among {audit['forks']} pairs, {audit['beneficial']} alternatives were beneficial and "
                  f"{audit['harmful']} harmful outside ±{audit['band']} s/pax. Coverage was "
                  f"{audit['coverage']:.3%}. Mean two-action regret was {audit['mean_regret']:.6f} s/pax. "
                  f"Audit time was {audit['wall_s']:.2f} s including {audit['episodes']} full episodes, "
                  f"{audit['prefix_replays']} prefix replays and {audit['suffixes']} suffixes.", "",
                  "### CPU batch-one latency in milliseconds", "",
                  f"{trial['latency']['cpu']}. One thread. Cold is the first controller request "
                  "with weights resident. Each subsequent request includes queue and load extraction, "
                  "ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. "
                  "The deadline column counts requests exceeding one simulation second."]
        _table(lines, ["Controller", "Cold", "p50", "p95", "p99", "Max", "Missed"],
               [[arm] + [f"{t[k]:.6f}" for k in ("cold", "p50", "p95", "p99", "max")]
                + [t["missed_one_second"]] for arm, t in trial["latency"]["arms"].items()])
        native = trial["native"]
        m = native["summary"]
        lines += ["### Independent native SUMO 1.25.0 reconciliation", "",
                  f"Each engine recomputed its own decisions. There were {m['different_visits']} "
                  f"different visits out of {m['stop_visits']} and {m['different_passengers']} "
                  f"different passenger records out of {m['passengers']}. The maximum absolute "
                  f"ΔY was {m['max_abs_delta_Y_core']:.9f}. Native execution and paired replay took "
                  f"{native['wall_s']:.2f} s. The JSON retains per-episode scores and ledger digests."]
        _table(lines, ["Premature", "Missed", "Teleports", "Warnings", "Metric differences"],
               [[m[k] for k in ("premature_departures", "missed_alightings", "teleports", "warnings",
                                 "different_metrics")]])
        lines.append("The checks compare minimum dwell, release times, final exchanges, all visit "
                     "fields, passenger carriers, boarding and exit clocks, and denial counts. "
                     "Native stop and trip outputs are also reconciled independently.")
        lines += ["", f"All {sum(len(r['arms']) for r in trial['fast']):,} fast evaluation episodes "
                  "checked per-direction passenger costs and fleet time through the full tail. "
                  "The absolute passenger-cost tolerance was 1e-9 s/pax.", ""]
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
                  "episodes. The reported study then repeated price selection, archive generation, "
                  "training and evaluation under the same corrected physics, with no changes to "
                  "the learning or selection protocol. Panel A was used to diagnose simulator "
                  "parity and remains development evidence. The separate merge_audit.json retains "
                  "the discrepancy, the matched replay and the original checkpoint digests.", ""]
    lines.extend(["", "### Reproduction", "",
                  "Run in the pinned LSTM-RL environment from the repository worktree.", "",
                  "```bash", "python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds "
                  + " ".join(str(t["seed"]) for t in report["training"]), "```", "",
                  "Generated archives and checkpoints are under `diagnostics/artifacts/`. "
                  "The JSON includes seed partition hashes, source hashes, training schedules, "
                  "checkpoint digests, per-day results, comparisons, forks and gate decisions.", ""])
    return "\n".join(lines)
