"""Render the complete development evidence and the compact release decision table."""

import json

from .analysis import BLOCKS, build
from .d5_diagnostics import ABLATIONS, B0, B1, FROZEN, M1, SEEDS, SHUFFLE, SUPPORT, TREES
from .protocol_p3 import ARTIFACTS
from .screen import GROUPS

DESTINATION = ARTIFACTS.parent / "phase3_d0_d1_d2_d5_report"
DISPLAY = [*GROUPS["d0"], *GROUPS["d1"], *GROUPS["d2"], *TREES, *FROZEN,
           *ABLATIONS, B1 + SHUFFLE, *GROUPS["support"]]
LABELS = {"own_line_h_H": "own_line_h_H (historical, stop 6)",
          "Heterogeneous_2025": "Heterogeneous_2025 (adapted)",
          "Heterogeneous_2025_continuous": "Heterogeneous_2025_continuous (adapted)"}


def table(lines, columns, rows):
    def emit(row):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    emit(columns)
    emit(["---"] + ["---:"] * (len(columns) - 1))
    for row in rows:
        emit(row)
    lines.append("")


def interval(x, precision=3):
    return (f"{x['mean']:.{precision}f} [{x['low']:.{precision}f}, "
            f"{x['high']:.{precision}f}]")


def verdict(value):
    return "PASS" if value else "HOLD"


def decisions(lines, report):
    lines.extend(["## Phase 3 release decisions", "",
                  "All gains use restricted minus live core cost. Shuffle effects use shuffled minus "
                  "live. Mechanism release requires positive broad gain and positive stressed shuffle "
                  "cost on each block. BC uses the three-seed mean within each day-cell. The individual "
                  "seed decisions below expose sensitivity to initialization.", ""])
    table(lines, ["Days", "MPC gain", "MPC stress shuffle", "Mechanism", "BC gain",
                  "BC − MPC", "One p4 − BC", "One p8 − BC", "BC"], [
        [block, interval(m["gain"]), interval(m["stress_shuffle"]), verdict(m["passed"]),
         interval(b["gain"]), interval(b["loss"]), *map(interval, b["improvement"].values()),
         verdict(b["passed"])]
        for block, records in report["release"].items() for r in [records["mean"]]
        for m, b in [(r["mechanism"], r["bc"])]])
    lines.extend([
        "BC requires positive broad gain, broad loss at most 1 s versus full p4 and a strictly lower "
        "broad cost than **both** one-move rivals. Let M be the stressed L0 p4 minus live p4 gain. "
        "The raw margin is BC L0 minus BC L1 minus 0.8 M. The common-reference margin substitutes "
        "L0 p4 for BC L0. Each margin must be nonnegative over the two stress cells pooled within "
        "the block. The JSON also gives broad and individual stress margins.", "",
        "For each cell the maximum acceptable harm is 5 s in either cohort and 0.10 percentage "
        "points of completion in either cohort. The comparison set follows Pilot 1C and adds the p8 "
        "one-move rival. It includes L0 and live p4, both one-move arms and own_skip6. A negative "
        "loss favors BC. These are point-estimate screens. Both blocks must pass.", ""])
    table(lines, ["Block / seed", "Stress raw", "Stress common", "Max core loss", "Max bg loss",
                  "Max core pp", "Max bg pp", "Failed checks"], [
        [block + " / " + s, interval(m["raw"]), interval(m["common_reference"]),
         *(f"{r[k]:.4f}" for k, r in b["safeguards"]["worst"].items()),
         ", ".join(k for k, v in b["criteria"].items() if not v) or "none"]
        for block, records in report["release"].items() for s, r in records.items()
        for b in [r["bc"]] for m in [b["margins"]["Stressed"]]])
    lines.extend(["### Worst safeguards for the mean BC policy score", ""])
    table(lines, ["Days", "Loss", "Worst value", "Comparator", "Cell"], [
        [block, metric, f"{row[metric]:.5f}", row["reference"], tuple(row["cell"])]
        for block, records in report["release"].items()
        for metric, row in records["mean"]["bc"]["safeguards"]["worst"].items()])


def diagnostics(lines, report):
    lines.extend(["## Matched-origin placebo and causal channel interventions", "",
                  "Each recipient day pairs with the donor in the same ordinal position. The donor "
                  "retains its independent shocks and passenger draws. Before simulation, each trip "
                  "takes the recipient's scheduled dispatch time by bus ID. The donor runs the same "
                  "live policy and, for BC, the same checkpoint. At time t only rival information "
                  "from events strictly before t replaces the recipient's rival stream. The own "
                  "history and all passenger service remain on the recipient. Both contrasts are "
                  "in seconds per core passenger with 95% intervals.", ""])
    table(lines, ["Days", "Cells", "Policy", "Shuffled − live", "Restricted − shuffled"], [
        [block, group, arm, interval(v["shuffled_minus_live"]["ci95"]),
         interval(v["restricted_minus_shuffled"]["ci95"])]
        for block, strata in report["contrasts"].items() for group, row in strata.items()
        for arm, v in row.items() if "shuffled_minus_live" in v])
    lines.extend(["Rival load is imputed as unknown (−1), update age as zero, or both for ETA-only. "
                  "The intervention applies to valid rival tokens after selection. Eligibility, "
                  "conflict and the ETA-dependent cost prior remain available. Positive cost changes "
                  "indicate harm from removing a channel.", ""])
    table(lines, ["Days", "Cells", "No load − live", "No age − live", "ETA only − live"], [
        [block, group, *map(interval, row["ablations_minus_live"].values())]
        for block, strata in report["contrasts"].items() for group, row in strata.items()])
    lines.extend(["### Additional live gains", ""])
    other = [k for k, v in report["contrasts"]["Pooled"]["Broad"].items() if set(v) == {"live_gain"}]
    table(lines, ["Days", "Cells", *other], [
        [block, group, *(interval(row[a]["live_gain"]["ci95"]) for a in other)]
        for block, strata in report["contrasts"].items() for group, row in strata.items()])
    lines.extend(["## Layout controls", "",
                  "The five layouts use the same geometry. Coupled has 70% flexible demand and one "
                  "berth. Flex four changes capacity to four berths. Captive one and captive four "
                  "have no flexible demand. Split lanes adds independent lanes to captive four. "
                  "The latter two are the uncoupled diagnostics. Captive one still has berth conflict. "
                  "Each layout uses all 256 day-cells. Separate students use the matching p4 teacher "
                  "on every layout. The shared student uses live teacher commands and samples the "
                  "timetable mask with probability 0.5 per training row. Its two evaluations share "
                  "one weight file.", "",
                  "Equivalence requires the entire paired 90% interval inside [−1, +1] s. The final "
                  "two columns test the live gain and the same-policy shuffle effect separately. "
                  "All 95% intervals and outcome summaries for each layout are in the JSON.", ""])
    ledger = report["ledger"]
    fixed, split = "captive_four", "split_lanes"
    if ledger["by_layout"][fixed] == ledger["by_layout"][split]:
        hashes = ledger["manifest_sha256"]
        distinct = sum(a != b for a, b in zip(hashes[fixed], hashes[split]))
        lines.extend([f"The two uncoupled layouts have distinct manifests in {distinct}/256 "
                      "day-cells. All six arms produced identical integer outcomes across these "
                      "layouts. The paired intervals therefore repeat and provide no additional "
                      "independent replication.", ""])
    for block, strata in report["layouts"].items():
        lines.extend([f"### {block}", ""])
        table(lines, ["Cells", "Layout", "Model", "Live gain (90%)", "Shuffle − live (90%)",
                      "Restricted − shuffle (95%)", "Gain equiv.", "Shuffle equiv."], [
            [group, layout, name, interval(v["live_gain"]["ci90"]),
             interval(v["shuffled_minus_live"]["ci90"]), interval(v["restricted_minus_shuffled"]["ci95"]),
             verdict(v["live_gain"]["equivalent"]), verdict(v["shuffled_minus_live"]["equivalent"])]
            for group, rows in strata.items() for layout, models in rows.items() for name, v in models.items()])


def engineering(lines, report):
    bench, native = report["latency"], report["native"]["summary"]
    usage = [r["sampling"] for r in bench["processes"]]
    cpu_share = sum(r["cpu_ns"] for r in usage) / sum(r["wall_ns"] for r in usage)
    ticks = sum(r["other_total_ticks"] for r in usage)
    activity = (f"The remaining logical CPUs averaged "
                f"{sum(r['other_busy_ticks'] for r in usage) / ticks:.3%} busy time."
                if ticks else "No other CPU ticks were recorded.")
    sibling_ticks = sum(r["sibling_total_ticks"] for r in usage)
    if sibling_ticks:
        sibling_busy = sum(r["sibling_busy_ticks"] for r in usage)
        activity += f" The benchmark CPU's SMT sibling averaged {sibling_busy / sibling_ticks:.3%} busy time."
    over = sum(r["cpu_ns"] > r["wall_ns"] for r in usage)
    clocks = (f" In {over} of {len(usage)} starts, reported process time exceeded wall time. "
              "Treat CPU accounting as approximate." if over else "")
    condition = bench.get("host_observation", "Whole-machine idleness was not independently verified.")
    lines.extend(["## Pinned batch-one latency", "",
                  f"CPU {bench['cpu']}, logical CPU {bench['processes'][0]['cpu']}, one Torch thread. "
                  "The analysis uses 30 independent interpreter starts collected sequentially "
                  "after all Track 1 worker pools exited. "
                  "Each timed one cold request and 3,000 warm requests per arm. "
                  "Cell order and arm order are randomized. The six arms receive "
                  "the same open-door states from own_skip6 across all 16 cells. Timing starts at "
                  "observation reconstruction and ends at scalar action selection, excluding tape "
                  "construction, model loading and simulation. Neural inference uses seed 42. "
                  f"Across the sampling loops, process CPU time was {cpu_share:.3%} of wall time. "
                  f"{activity} These Linux counters include the simulation between requests. "
                  f"Affinity does not reserve a physical core.{clocks}", "",
                  f"**Measurement conditions.** {condition}", "",
                  "Warm percentiles pool 90,000 calls per method. Cold is the median first request "
                  "across processes. A miss exceeds one second. The ratio averages 30 within-process "
                  "p99 ratios to live p4. The two-sided 95% Student t upper limit must be below 1. "
                  "All times are wall-clock milliseconds.", ""])
    table(lines, ["Method", "n", "p50", "p95", "p99", "Max", "Cold", "Missed", "p99 ratio [95%]", "Faster"], [
        [k, v["n"], *(f"{v[field]:.4f}" for field in ("p50", "p95", "p99", "max", "cold")),
         v["missed"], f"{v['ratio']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]",
         "reference" if k == M1 else verdict(v["faster"])] for k, v in bench["methods"].items()])
    lines.extend(["## Native SUMO parity", "",
                  "Each engine recomputes commands from its own tracker. The comparison includes "
                  "terminal visits and individual boarding, alighting, carrier and denial records. "
                  "The independent fast run must reproduce the screen ledger.", "",
                  f"**{verdict(native['passed'])}** on {native['exact_episodes']}/{native['episodes']} "
                  f"episodes with {native['stop_visits']:,} visits and {native['passengers']:,} "
                  f"passengers. Visit differences {native['different_visits']}, passenger differences "
                  f"{native['different_passengers']}, metric differences {native['different_metrics']}, "
                  f"max |ΔY| {native['max_abs_delta_Y_core']:.9f}. Premature departures "
                  f"{native['premature_departures']}, missed alightings {native['missed_alightings']}, "
                  f"teleports {native['teleports']}, warnings {native['warnings']}.", ""])
    table(lines, ["Day", "H", "Method", "SUMO", "Visits Δ", "Passengers Δ", "Core Y", "ΔY"], [
        [v["day"], v["cell"][0], v["arm"], v["version"], v["different_visits"],
         v["different_passengers"], f"{v['Y_core']:.5f}", f"{v['delta_Y_core']:.9f}"]
        for v in report["native"]["trials"]])


def outcomes(lines, report):
    lines.extend(["## Full coupled outcomes", "",
                  "The column Δ is the paired core cost minus L_MPC_p4. Denials count rejected "
                  "boarding attempts across both cohorts. R is the fraction completing the trip. "
                  "The JSON includes denial counts by cohort, all paired contrasts, and seed-specific "
                  "entries marked @42, @43 and @44.", ""])
    for block, strata in report["outcomes"].items():
        for group, methods in strata.items():
            lines.extend([f"### {block} · {group}", ""])
            table(lines, ["Method", "Core", "Δ vs MPC", "Background", "All", "Denials", "R core", "R bg",
                          "Bus-hours"], [
                [LABELS.get(arm, arm), interval(v["Y_core"]),
                 interval(methods[arm]["paired_minus_reference"]["Y_core"]),
                 *(interval(v[k], 5 if k.startswith("R_") else 3)
                   for k in ("Y_background", "Y_all", "denials_all", "R_core", "R_background", "bus_hours"))]
                for arm in DISPLAY for v in [methods[arm]["outcomes"]]])
    lines.extend(["### All passengers pooled across day-cells", "",
                  "These ratios sum both cohorts' passenger-seconds and counts across the indicated "
                  "panel before division. High-demand cells receive greater weight here. "
                  "The release comparisons above give each cell equal weight.", ""])
    table(lines, ["Method", "Block 1", "Block 2", "Pooled", "Stressed"], [
        [LABELS.get(arm, arm), *(f"{report['outcomes'][b][g][arm]['passenger_pooled_Y_all']:.5f}"
                                for b, g in [*((b, "Broad") for b in BLOCKS), ("Pooled", "Stressed")])]
        for arm in DISPLAY])
    lines.extend(["### Frozen replicates", ""])
    table(lines, ["Seed", "Method", "Block 1 core", "Block 2 core", "Pooled core", "Stress core", "Pooled all"], [
        [seed, arm, *(interval(report["outcomes"][block][group][f"{arm}@{seed}"]["outcomes"][metric])
                      for block, group, metric in [*((b, "Broad", "Y_core") for b in BLOCKS),
                                                   ("Pooled", "Stressed", "Y_core"),
                                                   ("Pooled", "Broad", "Y_all")])]
        for seed in SEEDS for arm in GROUPS["frozen"]])


def executive(lines, report):
    lines.extend(["## Executive results", "",
                  "The first four costs are Y_core. Block 1, Block 2 and Pooled cover all 16 cells. "
                  "Stressed pools the two highlighted cells over all 16 days. Y_bg and Y_all "
                  "average the background and all-passenger costs across all 256 day-cells. "
                  "Units are seconds per passenger.", ""])
    rows = []
    for group, names in GROUPS.items():
        for arm in names:
            if arm.endswith(SHUFFLE) or arm in ABLATIONS:
                continue
            label = group.upper() if group in ("d0", "d1", "d2") else "D5"
            rows.append([label, LABELS.get(arm, arm), *[
                f"{report['outcomes'][block][scope][arm]['outcomes'][metric]['mean']:.3f}"
                for block, scope, metric in [*((b, "Broad", "Y_core") for b in BLOCKS),
                                             ("Pooled", "Stressed", "Y_core"),
                                             ("Pooled", "Broad", "Y_background"),
                                             ("Pooled", "Broad", "Y_all")]]])
    table(lines, ["Package", "Method", "Block 1", "Block 2", "Pooled", "Stressed", "Y_bg", "Y_all"], rows)
    native = report["native"]["summary"]
    checks = [["P2-3E-01", "PASS", f"{len(report['guard']['frozen_checkpoints'])} unchanged checkpoints "
               "and unchanged Pilot report, exact encoder contract verified. Seven compatibility "
               "cases cover the valid round trip, mixed slots, field order, normalization, menu, "
               "missing fingerprint and changed digest."]]
    for name, key in (("Mechanism", "mechanism"), ("BC deployment · seed mean", "bc")):
        blocks = [report["release"][block]["mean"][key] for block in ("Block 1", "Block 2")]
        checks.append([name, verdict(all(b["passed"] for b in blocks)),
                       " / ".join(verdict(b["passed"]) for b in blocks) + " across blocks"])
    replicas = report["both_blocks"]["bc_by_seed"]
    checks.append(["BC deployment · individual seeds", f"{sum(replicas.values())}/{len(replicas)}",
                   ", ".join(f"{s} {verdict(passed)}" for s, passed in replicas.items())])
    for scope, effects in report["contrasts"]["Pooled"].items():
        effect = effects[B1]
        checks.append(["BC matched-origin · " + scope, "95% CI",
                       "Shuffled − live " + interval(effect["shuffled_minus_live"]["ci95"]) +
                       ", restricted − shuffled " + interval(effect["restricted_minus_shuffled"]["ci95"])])
        checks.append(["BC channel ablations · " + scope, "95% CI",
                       ", ".join(k + " − live " + interval(v)
                                 for k, v in effects["ablations_minus_live"].items())])
    for layout in ("captive_four", "split_lanes"):
        for arm in (SUPPORT[1], SUPPORT[3]):
            for scope in ("Broad", "Stressed"):
                value = report["layouts"]["Pooled"][scope][layout][arm]
                gain, shuffle = value["live_gain"], value["shuffled_minus_live"]
                checks.append([f"{layout} · {arm} · {scope}", f"Gain {verdict(gain['equivalent'])}, "
                               f"shuffle {verdict(shuffle['equivalent'])}",
                               "Live gain (90%) " + interval(gain["ci90"]) +
                               ", shuffle − live (90%) " + interval(shuffle["ci90"])])
    base = report["latency"]["methods"][M1]
    condition = report["latency"].get("host_observation", "Whole-machine idleness was not independently verified.")
    checks.append(["Pinned CPU latency", f"Live p4 p99 {base['p99']:.4f} ms", condition +
                   " The speed checks below test whether the ratio CI lies below one on this run."])
    for arm, s in report["latency"]["methods"].items():
        if arm == M1:
            continue
        checks.append([arm + " latency", verdict(s["faster"]),
                       f"p99 {s['p99']:.4f} ms, 30-start paired ratio vs live p4 "
                       f"{s['ratio']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] (95%)"])
    checks.append(["Native SUMO 1.25.0", verdict(native["passed"]),
                   f"{native['exact_episodes']}/{native['episodes']} exact, {native['different_visits']} visit "
                   f"and {native['different_passengers']} passenger differences, max absolute ΔY "
                   f"{native['max_abs_delta_Y_core']:.9f}"])
    table(lines, ["Check", "Result", "Evidence"], checks)


def render(report):
    results = report["release"]
    mechanism = report["both_blocks"]["mechanism"]
    deployment = report["both_blocks"]["bc_deployment"]
    pooled = results["Pooled"]["mean"]
    replicas = report["both_blocks"]["bc_by_seed"]
    exceptions = []
    for seed, passed in replicas.items():
        if not passed:
            failed = []
            for block in ("Block 1", "Block 2"):
                row = results[block][seed]["bc"]
                keys = [k for k, v in row["criteria"].items() if not v]
                if keys:
                    failed.append(block + " " + ", ".join(keys))
            if failed == ["Block 1 raw", "Block 2 raw"]:
                margins = [results[b][seed]["bc"]["margins"]["Stressed"]["raw"]["mean"]
                           for b in ("Block 1", "Block 2")]
                exceptions.append(f"Seed {seed} missed raw retention on both blocks "
                                  f"({margins[0]:.3f} and {margins[1]:.3f} s/passenger).")
            else:
                exceptions.append("Seed " + seed + " missed " + " and ".join(failed) + ".")
    fit, guard = report["fit"], report["guard"]
    lines = [
        "# Network B Phase 3 development screen · D0, D1, D2 and D5", "",
        f"**Mechanism {verdict(mechanism)} · BC seed mean {verdict(deployment)} · "
        f"{sum(replicas.values())}/{len(replicas)} BC seeds pass both blocks.** "
        f"On the 16-day screen, live p4 improves core cost by {interval(pooled['mechanism']['gain'])} "
        f"s/passenger. The corresponding BC gain is {interval(pooled['bc']['gain'])}. "
        f"BC minus full live MPC is {interval(pooled['bc']['loss'])} s/passenger. "
        + " ".join(exceptions), "",
        "These checks use point estimates. The pooled BC raw retention margin is "
        f"{interval(pooled['bc']['margins']['Stressed']['raw'])} s/passenger. The common-reference "
        f"margin is {interval(pooled['bc']['margins']['Stressed']['common_reference'])}. "
        "Intervals quantify traffic-day uncertainty conditional on the fitted models.", "",
        "This is development evidence only. No sealed tapes were generated. "
        "[Machine-readable estimates and integer ledgers](phase3_d0_d1_d2_d5_report.json) · "
        "[Reproduction](../README.md) · [D0 and D1 methods](../D01.md) · "
        "[D2 equations, sources and adaptations](../D2.md)", "",
        "## Design and accounting", "",
        "Block 1 covers days 13001–13008 and Block 2 covers 13009–13016. Each day runs all "
        "16 cells. H360 uses σ45 and σ75, H600 uses σ75 and σ120. Each crosses ρ of 0.5 or 2 "
        "and pressure of 0.6 or 1. Stressed means H360/σ75 and H600/σ120, both at ρ 0.5 and "
        "pressure 1. The two blocks give 128 paired day-cells apiece. All 55 pairs of the 11 "
        "traffic partitions are disjoint. The dedicated donor days are 13901–13916.", "",
        "The deployable link_one tracker estimates delay after the first measured link. "
        "Primary controllers act at stops 2–5 after mandatory exchanges. All use native merge "
        "priority and feasible integer commands. The historical own-line arm retains stop 6. "
        "D2 continuous sensitivities keep the unprojected real-valued commands while the simulator "
        "rounds release up to a second. The clock-only table and MLP choose among the five fixed "
        "grid points in every menu to exclude live own-gap information.", "",
        "Core and background Y use (2 × wait + ride) / passengers, including passengers unfinished "
        "at the horizon. Y_all divides the sum of exact integer passenger-second numerators by the "
        "sum of both passenger counts in each episode. We average seeds within a day-cell, then "
        "cells within each day, then days equally. JSON passenger_pooled_Y_all also pools counts "
        "across the entire stratum. All contrasts subtract costs on identical traffic days and "
        "cells before averaging. Intervals are two-sided Student t limits over 8 or 16 whole days, "
        "95% unless marked 90%. They condition on the frozen training seeds. No multiplicity "
        "adjustment is applied to these development diagnostics.", "",
        "## P2-3E-01 and training provenance", "",
        f"**PASS** · The fail-closed preflight checked the exact canonical contract "
        f"`{guard['contract_sha256']}` and bound training metadata before loading frozen weights. "
        f"The fixed day 11001 paired output digest is "
        f"`{guard['encoder_contract']['fixture']['outputs_sha256']}`. "
        f"All {len(guard['frozen_checkpoints'])} original checkpoint digests and the Pilot report "
        f"digest `{guard['report_sha256']}` remain unchanged. Token selection ranks absolute "
        "offsets independently by line. Pooling uses the minimum signed offset across valid tokens. "
        "The seven requested compatibility cases and the signed pooling fixture are in the Pilot tests.", "",
        "Frozen Pilot 1C policies retain their original training and selection histories, including "
        "the original online and validation days where applicable. New tuning and fitting use only "
        "the 48 assigned OFFLINE days and 32 VAL_P3 days, two complete validation factorials. "
        "No fresh outcomes are used for fitting. In-support fitting uses seed 42. Frozen portfolio "
        "means use 42, 43 and 44.", "",
        "### Offline pricing and classical gains", "",
        "D1 evaluates all three families at seven prices on 48 assigned days. The matched column "
        "averages restricted and live costs. The s5fix versions restore the published flexible share "
        "at the final boarding stop. The beam uses three retained prefixes and a nominal equal-load "
        "follower response. The continuation comparator propagates the own-line holding heuristic.", ""]
    table(lines, ["Price", *fit["d1"]["costs"]], [
        [price, *(f"{values[j]:.5f}" for values in fit["d1"]["costs"].values())]
        for j, price in enumerate(fit["d1"]["grid"])])
    lines.extend([
        "D2 fits the projected laws over 1,200 OFFLINE episodes. Both command modes use the same "
        "winning parameters. The Laskaris adaptations use the sign that minimizes waiting triangles "
        "when printed signs conflict. The accessible [Wang and Jiang (2025) preview]"
        "(https://www.sciencedirect.com/science/article/pii/S0378437125002006) omits the full "
        "equations. Its stop-specific gain arm is a documented Network B adaptation. Exact "
        "replication of that optimizer could not be verified.", ""])
    table(lines, ["D2 rule", "Parameter", "Minimum offline core"], [
        [k, v, f"{min(fit['d2']['Y_core'][k]):.5f}"] for k, v in fit["d2"]["selected"].items()])
    lines.extend(["### Supervised controls", "",
                  "The compact trees use each original 48-day teacher archive. The inputs concatenate "
                  "local features, per-quota valid count, first token, masked sum and signed minimum, "
                  "and flattened action features. Histogram boosting predicts the teacher menu index, "
                  "with invalid actions excluded at deployment. Depth is capped at four with at most "
                  "12 leaves. The exported batch-one traversal was compared with sklearn logits. "
                  "The in-support networks train for 3,000 AdamW updates with batches of 256 and "
                  "cosine decay from 0.001 to 0.0001. Each matching p4 teacher runs all 48 assigned "
                  "days in every layout. Selection minimizes equal-weight validation core cost over "
                  "the training layouts, averaging both masks for dropout.", ""])
    table(lines, ["Student", "Training rows", "Rounds or steps", "Validation core by candidate"], [
        [k, v["rows"], v["step"], ", ".join(f"{step} → {value:.5f}"
                                           for step, value in v["validation_Y_core"].items())]
        for group in ("trees", "support") for k, v in fit[group].items()])
    decisions(lines, report)
    diagnostics(lines, report)
    engineering(lines, report)
    outcomes(lines, report)
    executive(lines, report)
    return "\n".join(lines)


def main():
    report = build()
    markdown = render(report)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    DESTINATION.with_suffix(".json").write_text(encoded + "\n", encoding="utf-8")
    DESTINATION.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown.splitlines()[2])


if __name__ == "__main__":
    main()
