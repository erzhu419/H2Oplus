"""English rendering of the machine-readable paired study."""

from .report import B1, M0, M1, R1, STRATA, TWINS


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


def _spread(record, percent=False):
    if record["mean"] is None:
        return "undefined"
    fmt = ".3%" if percent else ".4f"
    result = format(record["mean"], fmt)
    if record["sd"] is not None:
        result += " ± " + format(record["sd"], fmt)
    return result


def _aggregate_scorecard(lines, report):
    result = report["aggregate"]
    groups = result["groups"]
    seeds = result["seeds"]
    lines += [f"## {len(seeds)}-seed scorecard", "",
              "Trajectory-only Architecture A is RL. The two search-distilled SetEncoders are BC. "
              f"Expansion decisions are **RL {report['decisions']['RL']}** and **BC {report['decisions']['BC']}**. "
              "Each gate requires a pass for every training seed.", "",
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
    audit = result["audit"]
    residuals = result["offline_residuals"]
    lines += [f"RL1 start MAPE was {_spread(audit['critic_mape'], True)} with a signed error of "
              f"{_spread(audit['critic_bias'])} s/pax. Balanced action-sign accuracy was "
              f"{_spread(audit['balanced_accuracy'], True)} and mean regret was "
              f"{_spread(audit['mean_regret'])} s/pax.", "",
              "A post-fit check on the offline mixture found a mean training target of "
              f"{_spread(residuals['reference_mean'])} s/pax on reference actions and "
              f"{_spread(residuals['other_mean'])} on other actions. The model fixes the reference "
              "score at zero. Subtracting the mean value from an expectile-bootstrapped return "
              "can leave a common offset in the targets. These two logged groups contain "
              "different states and cannot identify the effect of switching actions.", "",
              "### Gate decisions", "",
              "The critic and counterfactual action-sign gates apply only to RL. "
              "BC learns teacher actions and has no fitted value target."]
    rows = [[name, label, *gate["per_seed"], gate["status"]]
            for name, key in (("RL", "gates"), ("BC", "bc_gates"))
            for label, gate in result[key].items()]
    _table(lines, ["Pair", "Gate", *map(str, seeds), "All"], rows)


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
             "The behavior mixture and each matched teacher use the same 48 traffic tapes. "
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
    _table(lines, ["Archive", "Teacher", "Teacher Y", "Days", "Decisions", "Wall s", "SHA-256"],
           [[name, x.get("teacher_arm", "none"), f"{x['Y_core']:.6f}" if "teacher_arm" in x else "—",
             x["days"], x["decisions"], f"{x['rollout_wall_s']:.2f}", x["sha256"]]
            for name, x in report["archives"].items()])
    lines += ["BC_MPC_student is BC_MPC_student_L1, trained on L_MPC_matched decisions. "
              "BC_MPC_student_L0 uses the restricted mask and L0_MPC_matched labels. "
              "The two students use the same architecture. The teacher cost averages daily "
              "core passenger costs. RL uses only logged trajectories during fitting. "
              "All one-deviation forks occur after checkpoint selection.", "",
              "Only the value branches receive the normalized clock, remaining core fraction and "
              "a published nominal load prior alongside the local state. "
              "The critic uses the same local information under both masks. The actor also "
              "receives the masked vehicle set. Mean calibration under greedy deployment is "
              "an empirical check. The mean head fits complete returns and the lower cost expectile (0.25) supplies "
              "offline continuation values for physical-time λ-returns with a 600 s decay horizon. "
              "The action head fits the λ-return minus the frozen mean, divided by the residual "
              "standard deviation for each cost. The reference difference starts at zero. "
              "Greedy decisions minimize core cost. The three other costs provide auxiliary targets.", "",
              "Offline fitting uses 10,000 Adam updates at 0.0003 with batch size 256. "
              "RL refreshes frozen targets every 500 updates. The conservative penalty uses "
              "temperature 1 in advantage units and α in {0.01, 0.05} for offline fitting only. "
              "Online training adds four new days per batch with exploration falling from 10% to 2%. "
              "Each batch uses 150 AdamW updates at learning rate and weight decay 0.0001, "
              "with gradient norm clipped at 1 throughout RL fitting. New days use on-policy "
              "traces with frozen mean continuation and complete returns for the mean head. "
              "Earlier trajectories receive fresh one-step targets with mean continuation for "
              "the mean head and lower expectile continuation for the other heads. Warm starts carry no "
              "offline transitions into replay. Only days 11201–11208 select the regularizer "
              "and the best checkpoint, including the initial model. Dropout validation "
              "averages both masks.", ""]
    for trial, fit in zip(report["trials"], report["training"]):
        s = trial["summary"]
        groups = s["groups"]
        lines += [f"## Training seed {trial['seed']}", "", "### Decision scorecard"]
        _table(lines, ["Pair", "Gate", "Status", "Evidence"],
               [[name, key, value["status"], value["evidence"]]
                for name, field in (("RL", "gates"), ("BC", "bc_gates"))
                for key, value in s[field].items()])
        broad = groups["Broad"]["arms"]
        lines += ["Retention divides each stressed live gain by the matched MPC live gain. "
                  "A weak restricted twin can inflate retention. The restricted loss column "
                  "compares each restricted learner to restricted MPC on the broad panel. "
                  "Waiting, riding and total changes compare each live learner with full MPC "
                  "on that same panel in seconds per passenger."]
        rows = []
        for name, (restricted, live) in TWINS.items():
            ratios = s["retention"][name]
            rows.append([name] + ["undefined" if ratios[k] is None else f"{ratios[k]:.3%}" for k in STRATA]
                        + [f"{broad[restricted]['Y_core']-broad[M0]['Y_core']:+.5f}"]
                        + [f"{broad[live][m]-broad[M1][m]:+.5f}" for m in ("W_core", "V_core", "Y_core")])
        _table(lines, ["Pair", *STRATA, "Restricted loss", "ΔW", "ΔV", "ΔY"], rows)
        lines += ["The point and engineering claims are separate. The engineering check allows "
                  "1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 "
                  "aspiration is descriptive. The retention margin subtracts 80% of matched MPC "
                  "live gain from learned live gain. Both highlighted strata and their average "
                  "are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. "
                  "When assessing the student, we exclude self-comparisons.", "",
                  "### Validation and interaction budget", "",
                  f"The training pool had run for {fit['wall_s']:.2f} s when this seed was recorded. "
                  "The following times include each candidate’s own validation overhead. "
                  f"The core Monte Carlo return SD is {fit['normalization'][1][0]:.4f} s/pax. "
                  "Advantage SD uses the final offline target refresh and the same physical units."]
        _table(lines, ["Offline arm", "Alpha", "Validation Y", "Advantage SD", "Updates", "Wall s"],
               [[r["arm"], r["alpha"] if r["alpha"] is not None else "BC", f"{r['validation']:.5f}",
                 f"{r['sd_A'][0]:.4f}" if r["sd_A"] is not None else "—",
                 r["steps"], f"{r['wall_s']:.2f}"] for r in fit["offline"]])
        _table(lines, ["Online arm", "Offline α", "Initial Y", "Best batch", "Validation Y", "Days",
                       "Decisions", "Unique holds", "Updates", "Wall s"],
               [[r["arm"], fit["selected_alpha"].get(r["arm"], "none"), f"{r['initial_validation']:.5f}",
                 r["best_batch"], f"{r['validation']:.5f}", 4*len(r["batches"]), r["decisions"], r["unique_actions"],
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
                      "the speed cap at launch. These rows use the same eight days per stratum. "
                      "Nonzero paired differences in the captive layouts can reflect differences "
                      "between fitted policies. These two controls have no prespecified pass threshold."])
        conditions = ("signals", "launch", "fixed", "split")
        _table(lines, ["Condition", "MPC live", "RL live", "BC live", "Dropout live", "BC1 Y", "RL1 Y"],
               [[key] + [_ci(groups[key]["contrasts"][m]) for m in ("MPC live", "RL live", "BC live", "Dropout live")]
                + [f"{groups[key]['arms'][a]['Y_core']:.5f}" for a in (B1, R1)]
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
            lines.extend([f"{live} {interpretation} ({observed:+.5f} to {placebo:+.5f} s/pax).", ""])
        lines += ["### Safeguards by operating cell", "",
                  "Each entry is the worst mean loss across the matched planners and applicable "
                  "low-compute rivals over eight days. Completion losses are percentage points. "
                  "The JSON lists all comparator-level losses."]
        rows = []
        for name, field in (("RL", "safeguards"), ("BC", "bc_safeguards")):
            comparisons = s[field]["comparisons"]
            for cell in dict.fromkeys(tuple(r["cell"]) for r in comparisons):
                subset = [r for r in comparisons if tuple(r["cell"]) == cell]
                rows.append([name, str(cell)] + [f"{max(r[k] for r in subset):.5f}"
                                                 for k in ("core", "bg", "completion_pp", "bg_completion_pp")])
        _table(lines, ["Pair", "Cell", "Core harm", "Background harm", "Core loss pp", "Background loss pp"], rows)

        audit = trial["audit"]
        residuals = s["offline_residuals"]
        predicted_better = sum(r["predicted"] < 0 for r in audit["fork_rows"])
        lines += ["### Independent action and value diagnostics", "",
                  "As a post-fit diagnostic, we recomputed the core residual at the selected final "
                  "RL1 offline weights on the behavior archive. The residual averaged "
                  f"{residuals['mean']:+.5f} s/pax with SD {residuals['sd']:.5f}. "
                  f"It was negative on {residuals['negative_fraction']:.3%} of decisions. "
                  f"The {residuals['n_reference']:,} reference actions had a mean target of "
                  f"{residuals['reference_mean']:+.5f} and the remaining actions "
                  f"{residuals['other_mean']:+.5f} s/pax. The reference prediction is always zero.", "",
                  "RL1 Panel A stressed starts use first-decision mean values plus measured initial costs. "
                  f"Mean signed error was {audit['critic_bias']:+.5f} s/pax. "
                  f"Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference "
                  f"action and the reference share a restored prefix, traffic tape and greedy continuation. "
                  f"RL1 predicted lower costs for {predicted_better} of {audit['forks']} alternatives. "
                  f"Observed outcomes included {audit['beneficial']} beneficial alternatives and "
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
        lines += ["### Independent native SUMO 1.25.0 reconciliation", "",
                  "Each engine recomputed its own decisions. The original six-policy check and "
                  "the additional restricted student check have separate ledgers."]
        rows = []
        for label, field in (("Original six arms", "native"), ("BC restricted", "native_l0")):
            native = trial[field]
            m = native["summary"]
            rows.append([label, f"{m['exact_episodes']}/{m['episodes']}",
                         f"{m['different_visits']}/{m['stop_visits']}",
                         f"{m['different_passengers']}/{m['passengers']}",
                         f"{m['max_abs_delta_Y_core']:.9f}"] +
                        [m[k] for k in ("premature_departures", "missed_alightings", "teleports",
                                        "warnings", "different_metrics")] + [f"{native['wall_s']:.2f}"])
        _table(lines, ["Group", "Exact", "Visit differences", "Passenger differences", "Max abs ΔY",
                       "Premature", "Missed", "Teleports", "Warnings", "Metric differences", "Wall s"], rows)
        lines.append("The checks compare minimum dwell, release times, final exchanges, all visit "
                     "fields, passenger carriers, boarding and exit clocks, and denial counts. "
                     "Native stop and trip outputs are also reconciled independently.")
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
                  + " ".join(str(t["seed"]) for t in report["training"]), "```", "",
                  "Generated archives and checkpoints are under `diagnostics/artifacts/`. "
                  "The JSON includes seed partition hashes, source hashes, training schedules, "
                  "checkpoint digests, per-day results, comparisons, forks and gate decisions.", ""])
    _aggregate_scorecard(lines, report)
    return "\n".join(lines)
