"""Render the verified Phase 3 results without refitting or changing selection."""

import argparse
import json
from itertools import zip_longest

from .common import DIAGNOSTICS, write_json
from .evaluate import AUDIT_ARMS, PLANNERS
from .results import COMPARATORS, SCORES, WEIGHTED, collect
from .train import D3

OUTPUT = DIAGNOSTICS / "phase3_d3_d4_report"
GROUPS = ("block1", "block2", "pooled", "stressed")
GROUP_NAMES = ("Block 1", "Block 2", "Pooled", "Stressed")


def _table(lines, headings, values):
    lines.append("| " + " | ".join(headings) + " |")
    lines.append("|" + "---|" * len(headings))
    for row in values:
        if len(row) != len(headings):
            raise ValueError("Mismatched report row")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def _metrics(scores, keys=SCORES):
    return [f"{scores[key]:.3f}" for key in keys]


def _means(stats):
    return {key: value["mean"] for key, value in stats.items()}


def _audit(row):
    return [f"{row[k] * 100:.2f}" for k in
            ("critic_mape", "balanced_accuracy", "stationary_balanced_accuracy")] + [
                f"{row[k]:.4f}" for k in ("paired_mae", "stationary_paired_mae")]


def _performance(fit):
    s = fit["scores"]
    pooled = s["pooled"]
    return [fit["arm"], fit["seed"] or "fixed",
            *(v for k in GROUPS for v in _metrics(s[k])),
            f"{s['H360_sigma75']['Y_core']:.3f}", f"{s['H600_sigma120']['Y_core']:.3f}",
            f"{pooled['denials_core']:.3f}", f"{pooled['denials_background']:.3f}",
            f"{100*pooled['R_core']:.4f}", f"{100*pooled['R_background']:.4f}",
            f"{pooled['bus_hours']:.4f}"]


def _resources(fit):
    r, t = fit["resources"], fit["latency_ms"]
    stages = r["stages"]
    details = fit.get("training", {}).get("details", {})
    validation = details.get("validation")
    if "best_episode" in details:
        selected = f"episode {details['best_episode']}"
    elif "best_batch" in details:
        selected = f"batch {details['best_batch']}" if details["best_batch"] else "offline"
    elif "selected" in details:
        choice = details["selected"]
        selected = ("offline" if choice["stage"] == "offline"
                    else f"episode {choice['episodes']}")
    else:
        selected = "—"
    return [fit["arm"], fit["seed"] or "fixed",
            "—" if validation is None else f"{validation:.3f}",
            selected,
            *(stages[s]["episodes"] for s in ("offline", "online", "validation", "evaluation")),
            stages["evaluation"]["reused_episodes"],
            sum(stages[s]["vehicle_seconds"] for s in ("offline", "online", "validation")),
            sum(stages[s]["decisions"] for s in ("offline", "online", "validation")),
            r["gradient_updates"], f"{r['fit_and_selection_wall_s']:.1f}",
            r["total_vehicle_seconds"], r["total_decisions"], f"{r['wall_s']:.1f}",
            *(f"{t[k]:.4f}" for k in ("p50", "p95", "p99"))]


def markdown(data):
    agg, native = data["aggregate"], data["native"]
    protocol = data["protocol"]

    def y(arm, group="pooled"):
        return agg[arm]["scores"][group]["Y_core"]["mean"]

    def audit(arm, field):
        return agg[arm]["audit"]["pooled"][field]["mean"]

    def diff(arm, ref):
        return agg[arm]["difference_vs"][ref]["pooled"]["Y_core"]["mean"]

    mpc = PLANNERS[0]
    live, baseline = "ArchA_intercept_L1", "RL1_hybrid"
    lines = [
        "# Phase 3 D3 and D4 transit control",
        "",
        "## Findings on frozen fresh development days",
        "",
        f"Matched live MPC averaged **{y(mpc):.3f} s per core passenger** across "
        f"{data['paired_day_cells']} paired day-cells. All six references ran on the same fresh days.",
        "",
        f"The L1 intercept averaged **{y(live):.3f} s** on the fresh core cohort, "
        f"**{diff(live, baseline):+.3f} s** versus frozen RL1_hybrid and "
        f"**{diff(live, mpc):+.3f} s** versus matched live MPC. "
        f"On the two fork panels its balanced core sign accuracy was "
        f"{100*audit(live,'balanced_accuracy'):.2f}% versus "
        f"{100*audit(baseline,'balanced_accuracy'):.2f}% for RL1_hybrid. "
        f"Core paired MAE was {audit(live,'paired_mae'):.4f} versus "
        f"{audit(baseline,'paired_mae'):.4f} s per passenger. "
        "The intercept supplies a gradient on logged reference decisions. "
        "The pilot comparator used its original validation split, so the observed difference "
        "also reflects a change in checkpoint selection.",
        "",
    ]
    for label, names in (("D4 standard offline and hybrid RL", native["d4_candidates"]),
                         ("D3 at 72 episodes", [a for a in D3 if a.endswith("_72")]),
                         ("D3 at the 240-episode cap", [a for a in D3 if a.endswith("_240")])):
        deltas = [diff(a, mpc) for a in names]
        lowest = min(names, key=y)
        lines += [f"**{label}** had its lowest three-seed fresh core cost with "
                  f"`{lowest}` at {y(lowest):.3f} s per passenger "
                  f"({diff(lowest, mpc):+.3f} s versus matched live MPC). "
                  f"{sum(d < 0 for d in deltas)} of {len(deltas)} rows had lower mean cost "
                  "than matched live MPC.", ""]
    capped = [fit for name in D3 if name.endswith("_240") for fit in data["fits"][name]]
    early = sum(fit["training"]["details"]["stopped_early"] for fit in capped)
    recovered = [fit for fit in capped if "reconstruction" in fit["training"]["details"]]
    candidates = native["d4_candidates"]
    validation = {name: next(f["training"]["details"]["validation"]
                             for f in data["fits"][name] if f["seed"] == 42)
                  for name in candidates}
    tied = [a for a in validation if validation[a] == min(validation.values())]
    if len(tied) > 1:
        lines += [
            f"The lowest seed-42 D4 validation cost ({validation[tied[0]]:.6f} s) was shared by "
            f"{', '.join(tied[:-1])} and {tied[-1]}. The prespecified candidate order selected `{tied[0]}` for "
            "native verification.", ""]
    retained = [str(fit["seed"]) for fit in data["fits"]["WSRL_hybrid"]
                if fit["training"]["details"]["selected"]["stage"] == "offline"]
    if retained:
        lines += [
            f"WSRL retained its offline IQL checkpoint for seeds {', '.join(retained)}. "
            "All three WSRL fits used the full 24-day online budget. Only validation improvements "
            "replaced the initial checkpoint.", ""]
    lines += [
        f"Of the {len(capped)} D3 fits capped at 240 episodes, {early} stopped early. "
        "The resource table reports the actual episodes collected and the episode selected on VAL_P3.",
        "",
        "These descriptive rankings use the frozen development panel. Native verification uses "
        "separate seed-42 validation rankings established before the screen. Shared traffic days "
        "pair the controllers. Training seeds measure variation across fits on the same 16 traffic days.",
        "",
        "## Design and accounting",
        "",
        "The 12 disjoint partitions include the eight Pilot 1C partitions. The sealed range is "
        "excluded from every simulator allowlist. The two disjoint eight-day blocks form the "
        "16-day panel. Block 1 covers 13001–13008 and Block 2 covers 13009–13016. "
        "Each day crosses all 16 cells. The pilot stressed subset fixes ρ = 0.5 "
        "and pressure = 1.0 for H360/σ75 and H600/σ120. The JSON also pools each stress regime "
        "over all four load combinations.",
        "",
        "Every new checkpoint minimizes mean core cost on VAL_P3, two passes over the 16 cells. "
        "The pooled and separate fresh blocks have no role in fitting, early stopping or parity selection. "
        "All controllers use the same one-second menu, stops 2–5, mandatory service, physical "
        "merge priority and causal link_one tracker. All learned deployments share the 19 local "
        "inputs and four own plus four rival slots. L0 substitutes published rival times. "
        "The matched planners retain the pilot's shared price of 4.",
        "",
        "Track 2 calls Pilot 1C `verify_training()` before loading frozen weights. "
        "It checks the training digest and the encoder contract against the current sources "
        "and training-day fixture. The panel identity in `checkpoints.json` binds the verified "
        f"`contract_sha256` value `{protocol['contract_sha256']}` alongside checkpoint digests, "
        "planner prices and native selections.",
        "",
        f"Frozen behavior archive SHA-256 `{protocol['offline_sha256']}`. "
        "Its 48 days contain 21,504 decisions. "
        "The intercept adds one four-output linear head on the stationary actor representation. "
        "It fits b_ψ(o) + d_θ(o,a) to the pilot trace minus continuation, retaining d_θ(o,r) = 0 "
        "exactly. Only d_θ ranks the menu. Both conservative weights receive 10,000 updates, with 500-step "
        "target refreshes, followed by six online batches of 150 updates. The lower expectile "
        "centers offline and older rows. The newest online batch uses the mean.",
        "",
        "### D4 controls",
        "",
        "All ten controls reuse the ResidualQ vehicle and trunk networks. Behavior BC uses logged "
        "commands. [IQL](https://arxiv.org/abs/2110.06169) uses advantage-weighted cloning with "
        "expectiles 0.7 and 0.9. [CQL](https://arxiv.org/abs/2006.04779) and "
        "[Cal-QL](https://arxiv.org/abs/2303.05479) sweep weights 0.01 and 0.05. "
        "The calibrated penalty floors nonlogged reward estimates at the logged Monte Carlo return. "
        "Rewards are negative core cost increments divided by 100 with exp(−Δt/3600) "
        "discount and no bootstrap across the directional terminal. Each offline candidate gets "
        "2,000 updates with minibatches of 64.",
        "",
        "[Discrete SAC](https://arxiv.org/abs/1910.07207) uses an entropy target of 0.8 log|A|. "
        "[WSRL](https://arxiv.org/abs/2412.07762) starts from IQL and warms a fresh replay buffer "
        "on four online days. [RLPD](https://arxiv.org/abs/2302.02948) uses five LayerNorm critics, "
        "a random pair minimum, 16 prior plus 16 online samples, four critic updates per decision "
        "and one actor update every fourth step. The ensemble SAC control uses five critics, "
        "the full minimum and pooled replay. [QR](https://arxiv.org/abs/1710.10044) uses 51 "
        "quantile midpoints, the pairwise Huber objective and ε = 0.1 exploration. "
        "Other online controls take one update per four decisions and score three online checkpoints.",
        "",
        "### D3 literature adaptations",
        "",
        "The faithful suffix identifies the requested reward family. The categorical menu, "
        "observation budget and clipped shared-policy updates are Phase 3 adaptations. "
        "[Wang and Sun 2020](https://lijunsun.github.io/files/papers/2020-TRC-Bus.pdf) "
        "motivates a critic that tracks earlier peer actions. "
        "The regularity cost uses the absolute front–back gap divided by H plus a holding penalty. "
        "[Wang and Sun 2021](https://ijcai.org/proceedings/2021/60) motivates the "
        "asynchronous event critic. It attends to all active same-direction buses on both lines "
        "during training and uses normalized headway variance plus dwell cost. "
        "[Li et al. 2026](https://doi.org/10.1016/j.tre.2025.104603) motivates multi-line "
        "graph control. Vehicle messages pass through a shared stop using causal headway and "
        "queue features. The regularity objective adds queue pressure and interline imbalance. "
        "Privileged state and joint action history stay in the critic. Welfare rows use negative "
        "directional core increments plus background increments weighted by N_bg/N_core, "
        "with the negative sign applying to both.",
        "",
        "For all three faithful rewards, each headway term enters the directional reward "
        "stream at the latest decision among the visit and its available departure neighbors. "
        "A missing neighbor contributes a nominal gap. Single-berth service prevents a later "
        "decision from changing those departures. Holding and dwell penalties stay with the "
        "current decision, as does Li's queue pressure measured just before the next directional "
        "action (zero at the tail). This preserves the directional total and includes every "
        "affected headway term in the acting bus's forward GAE calculation.",
        "",
        "All D3 rows collect on-policy experience on the 48 + 24 assigned days. The capped row "
        "continues the same fit for up to 168 extra days, completing 15 passes over the factorial "
        "at the full cap. It stops after two consecutive validation checks without improvement "
        "after episode 72. Each row charges its full prefix. Actual episode counts appear below.",
        "",
        "### Units and scope",
        "",
        "Y = 2 × waiting + riding in seconds per passenger. Core and background use equal "
        "day-cell weights as in Pilot 1C. Y_all divides the sum of integer passenger-seconds across "
        "both cohorts and the entire slice by the corresponding passenger count. The tables also "
        "give passenger-weighted costs for each cohort. A pooled Y_all can fall outside the two "
        "equal-cell means because higher-volume cells carry more weight. It lies between the two "
        "passenger-weighted cohort costs. The JSON includes all integer numerators and denominators. "
        "Denials and bus-hours are per day-cell. Completion uses summed counts. "
        "Lower cost is better. Signed differences "
        "are row minus comparator. SD is the sample SD over three training seeds.",
        "",
        f"CPU measurements used {protocol['cpu']}, Torch {protocol['torch']}, one Torch thread "
        f"per worker and a cap of {protocol['workers']} workers on resumed runs. "
        "Batch-one times in ms include the causal observation read "
        "and action selection on 1,000 common requests after one warm-up. Host contention affects "
        "wall times and latency. Fit time includes validation. Total wall time sums completed job "
        "durations including timing requests. It excludes interrupted attempts, queueing and report "
        "generation. Vehicle-seconds and controlled decisions include charged data, "
        "validation, fresh evaluation, audit replays and both native and fast verification. "
        "Microbenchmark prefixes are timed separately. The pilot policies and fixed planners have "
        "zero new training cost. Their historical fitting is excluded. The fixed planners are "
        "evaluated once and shared across seeds. The two D3 caps share the first 72 episodes. "
        "Summing both caps counts that prefix twice.",
        "",
    ]
    if recovered:
        names = ", ".join(f"{fit['arm']} seed {fit['seed']}" for fit in recovered)
        lines += [
            f"Resuming {names} required rebuilding the optimizer state through episode 72. "
            "The original 72-episode reports and checkpoints remain intact. The longer fits "
            "include reconstruction time and reuse the validated prefix scores.",
            "",
        ]
    for title, caption, headers, rows in _tables(data):
        lines.extend((title, "", caption, ""))
        _table(lines, headers, rows)
    return "\n".join(lines)


def _intercept_rows(data):
    for arm in AUDIT_ARMS:
        stats = data["aggregate"][arm]
        yield [arm, "mean", *_audit(_means(stats["audit"]["pooled"])),
               *_metrics(_means(stats["scores"]["pooled"]))]
        for fit in data["fits"][arm]:
            yield [arm, fit["seed"], *_audit(fit["audit"]["pooled"]),
                   *_metrics(fit["scores"]["pooled"])]


def _tables(data):
    """Project the JSON records to display precision without parsing the rendered report."""
    aggregate, native, tests = data["aggregate"], data["native"], data["pytest"]
    fits = [fit for records in data["fits"].values() for fit in records]
    costs = [f"{g} {k}" for g in GROUP_NAMES for k in ("C", "B", "A")]
    audit = ["Start MAPE %", "Core sign %", "Stationary sign %", "Core MAE", "Stationary MAE"]
    yield (
        "## Paired core differences and optimization variation",
        "Each difference is the mean change in pooled core cost against the named comparator, "
        "in seconds per passenger. Fixed planners have no seed variation.",
        ["Arm", "Core ± SD", *["Δ " + ref for ref in COMPARATORS]],
        ([arm, f"{row['scores']['pooled']['Y_core']['mean']:.3f} ± "
               f"{row['scores']['pooled']['Y_core']['sd']:.3f}",
          *(f"{row['difference_vs'][ref]['pooled']['Y_core']['mean']:+.3f}" for ref in COMPARATORS)]
         for arm, row in aggregate.items()),
    )
    yield (
        "## Paired action audit by panel",
        "Each checkpoint contributes 16 alternate-versus-reference pairs per stressed day-cell, "
        "128 pairs on Pilot Panel A and 256 on Block 1. Start MAPE compares the predicted and "
        "realized core cost for each direction. Balanced sign accuracy averages the two class "
        "recalls outside the closed ±0.05 s tie band. Core compares ΔY_core. Stationary compares "
        "ΔY_core + (N_bg/N_core) × ΔY_bg. Both MAEs include all pairs, in s per core passenger.",
        ["Arm", "Seed", "Panel", "Starts", "Pairs", "Core informative", "Stationary informative", *audit],
        ([fit["arm"], fit["seed"], panel, row["critic_n"], row["forks"],
          row["informative"], row["stationary_informative"], *_audit(row)]
         for panel in ("panel_a", "block1") for fit in fits if fit["arm"] in AUDIT_ARMS
         for row in (fit["audit"][panel],)),
    )
    yield (
        "## Complete fresh comparison by seed",
        "C, B and A denote Y_core, Y_background and Y_all. H360 and H600 give separate stressed "
        "core costs. Denials, completion percentages and bus-hours cover the full panel.",
        ["Arm", "Seed", *costs, "H360", "H600", "Denied C", "Denied B", "R_core %", "R_bg %", "Bus h"],
        map(_performance, fits),
    )
    yield (
        "## Passenger-weighted costs and service by slice",
        "Each weighted cost divides total integer passenger-seconds by total passengers in "
        "its cohort and slice. Rows average seeds 42, 43 and 44 for learned controllers. "
        "Denials and bus-hours use per-day-cell means.",
        ["Arm", "Slice", "Weighted core", "Weighted bg", "Y_all",
         "Denied core", "Denied bg", "R_core %", "R_bg %", "Bus h"],
        ([arm, label, *_metrics(values, (*WEIGHTED, "Y_all")),
          f"{values['denials_core']:.3f}", f"{values['denials_background']:.3f}",
          f"{100 * values['R_core']:.4f}", f"{100 * values['R_background']:.4f}",
          f"{values['bus_hours']:.4f}"]
         for arm, record in aggregate.items() for key, label in zip(GROUPS, GROUP_NAMES)
         for values in (_means(record["scores"][key]),)),
    )
    yield (
        "## Executive tables\n\n### 1. Intercept and frozen Pilot 1C comparison",
        "Audit metrics pool both held-out panels within each fit. Fresh costs cover all "
        "16 development days. Each mean weights the three training seeds equally.",
        ["Arm", "Seed", *audit, "Y_core", "Y_bg", "Y_all"], _intercept_rows(data),
    )
    yield (
        "### 2. Three-seed D4 and D3 comparison",
        "C, B and A denote Y_core, Y_background and Y_all in seconds per passenger. "
        "Blocks 1 and 2 each have 128 day-cells. The pooled and stressed views have 256 and 32. "
        "D3 suffixes specify the episode cap.",
        ["Arm", *costs],
        ([arm, *(value for g in GROUPS for value in _metrics(_means(row["scores"][g])))]
         for arm, row in aggregate.items()),
    )
    yield (
        "### 3. Resource ledger and single-thread batch-one CPU latency",
        "Val core gives the selected VAL_P3 cost. Selected identifies the deployed checkpoint. "
        "Intercept batches span four online episodes. "
        "Offline, online, validation and evaluation count episodes. Reused counts evaluation "
        "episodes shared with an identical selected policy. These carry their full exposure and "
        "zero additional rollout time. Fit includes offline, online and validation. Total includes "
        "the additional evaluation and verification stages itemized in JSON. Latencies are in ms.",
        ["Arm", "Seed", "Val core", "Selected", "Offline", "Online", "Val", "Eval", "Reused",
         "Fit veh-s", "Fit decisions", "Updates", "Fit s", "Total veh-s", "Total decisions",
         "Total s", "p50", "p95", "p99"],
        map(_resources, fits),
    )
    yield (
        "### 4. Native SUMO parity and Track 2 tests",
        "The L1 intercept and the two seed-42 VAL_P3 winners ran on both stressed cells under "
        "`LIBSUMO_AS_TRACI=1` with `link_one`. The D4 choice covers IQL, CQL, Cal-QL, WSRL, RLPD, "
        "ensemble SAC and QR. The D3 choice covers all reward families and both caps.",
        ["Arm", "Version", "Day", "H", "σ", "Visits", "Passengers", "Visit diffs", "Passenger diffs",
         "ΔY_core", "Exact"],
        ([r["arm"], r["version"], r["day"], r["cell"][0], r["cell"][1].split("_")[1],
          r["stop_visits"], r["passenger_ids_reconciled"], r["different_visits"],
          r["different_passengers"], f"{r['delta_Y_core']:.9f}", r["exact"]]
         for r in native["trials"]),
    )
    yield (
        "#### Verification counts",
        f"Maximum |ΔY_core| = {native['max_abs_delta_Y_core']:.9f}. "
        f"The recorded test command was `{tests['command']}`.",
        ["Check", "Passed", "Total", "Failed", "Visit diffs", "Passenger diffs", "Max abs ΔY_core"],
        [["Native SUMO 1.25.0", native["exact"], native["episodes"], native["episodes"] - native["exact"],
          native["visit_differences"], native["passenger_differences"],
          f"{native['max_abs_delta_Y_core']:.9f}"],
         ["Track 2 pytest", tests["passed"], tests["passed"] + tests["failed"],
          tests["failed"], "—", "—", "—"]],
    )


def _parse_tables(text):
    rows = []
    for line in text.splitlines() + [""]:
        if line.startswith("|") and line.endswith("|"):
            rows.append([cell.strip() for cell in line[1:-1].split("|")])
        elif rows:
            yield rows
            rows = []


def verify_tables(data, text):
    """Check every header and data cell against a fresh projection from the saved JSON."""
    counts = dict(tables=0, rows=0, cells=0)
    for section, table in zip_longest(_tables(data), _parse_tables(text)):
        if section is None or table is None:
            raise ValueError("Unexpected number of Markdown tables")
        title, _, headers, expected = section
        if table[:2] != [headers, ["---"] * len(headers)]:
            raise ValueError(f"Invalid Markdown header for {title}")
        counts["tables"] += 1
        for i, (row, values) in enumerate(zip_longest(table[2:], expected), 1):
            if row is None or values is None or len(row) != len(headers):
                raise ValueError(f"Unexpected dimensions in {title} at row {i}")
            if row != list(map(str, values)):
                raise ValueError(f"Markdown differs from JSON in {title} at row {i}")
            counts["rows"] += 1
            counts["cells"] += len(row)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the two published files only")
    args = parser.parse_args()
    json_path, md_path = OUTPUT.with_suffix(".json"), OUTPUT.with_suffix(".md")
    if not args.verify:
        data = collect()
        text = markdown(data)
        data["markdown_reconciliation"] = verify_tables(data, text)
        write_json(json_path, data)
        md_path.write_text(text)
    saved = json.loads(json_path.read_text())
    text = md_path.read_text()
    counts = verify_tables(saved, text)
    if text != markdown(saved):
        raise ValueError("Markdown report differs from the saved JSON")
    if counts != saved["markdown_reconciliation"]:
        raise ValueError("Stored verification counts differ from the Markdown")
    print(f"Reconciled {counts['tables']} tables, {counts['rows']} rows, {counts['cells']} cells.")


if __name__ == "__main__":
    main()
