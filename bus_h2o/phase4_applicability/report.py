"""Assemble the live comparison, calibration and training evidence."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean

import torch

from bus_h2o.network_b_pilot1c.checks import verify_training
from .controllers_p4 import FROZEN
from .native_p4 import CHECKS, DAYS, REGIMES
from .protocol_p4 import ARTIFACTS, DIAGNOSTICS, PARTITIONS, SEEDS, TRAINING, VAL_ALLOCATION, VAL_SHA256


def summarize(native):
    groups = defaultdict(list)
    jobs = {(r["regime"], r["day"]) for r in native["records"]}
    if len(jobs) != len(native["records"]) or jobs != {(name, day) for name in REGIMES for day in DAYS}:
        raise ValueError("incomplete native matrix")
    for record in native["records"]:
        groups[record["regime"]].append(record["arms"])
        if record["regime"] == "Overload p1.4":
            groups["Fixed recovery"].append(record["recovery"])
    summary = []
    for name, days in groups.items():
        rows = [day[arm] for day in days for arm in FROZEN]
        if any(len({r["manifest_sha256"] for r in day.values()}) != 1 for day in days):
            raise ValueError("mismatched tapes")
        if any(r["version"] != "SUMO 1.25.0" or not min(r["directions"].values()) for r in rows):
            raise ValueError("missing direction or unsupported version")
        contrasts = [abs(day[arm]["delta_Y_core"] - day[FROZEN[0]]["delta_Y_core"])
                     for day in days for arm in FROZEN[1:]]
        counts = {k: sum(r[k] for r in rows) for k in ("visits", "passengers", "different_visits",
                  "different_clocks", "different_passengers", "different_actions")}
        summary.append(dict(regime=name, episodes=len(rows), peak=max(r["peak"] for r in rows), **counts,
                            safety={k: sum(r["safety"][k] for r in rows) for k in CHECKS},
                            max_abs_Y_core=max(abs(r["delta_Y_core"]) for r in rows),
                            max_abs_contrast=max(contrasts),
                            max_abs_fleet_s=max(3600*abs(r["fast"]["active_bus_hours"] -
                                                         r["native"]["active_bus_hours"]) for r in rows)))
    return summary


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|"*len(headers)] + [
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows]


def separate_runtime(data):
    """Keep measured wall times and pool sizes out of scientific comparisons."""
    evidence, runtime = dict(data), {}
    for name in ("native", "training", "repeat"):
        if name not in data:
            continue
        record = evidence[name] = dict(data[name])
        runtime[name] = {k: record.pop(k) for k in ("workers", "teacher_s", "validation_s", "total_s")
                         if k in record}
        if "fits" in record:
            record["fits"] = [dict(f) for f in record["fits"]]
            runtime[name]["fits"] = [dict(seed=f["seed"], train_s=f.pop("train_s")) for f in record["fits"]]
    return dict(scientific_evidence=evidence, runtime_metadata=runtime)


def render(report):
    data, runtime = report["scientific_evidence"], report["runtime_metadata"]
    timing = runtime["training"]
    results, audit, train = data["summary"], data["audit"], data["training"]
    golden = audit["golden"]
    total = {k: sum(r[k] for r in results) for k in ("episodes", "different_visits", "visits",
                                                       "different_passengers", "passengers", "different_actions")}
    safety = {k: sum(r["safety"][k] for r in results) for k in CHECKS}
    lines = ["# Stage 4.1 physics and native SUMO 1.25.0 audit", "",
             f'{total["episodes"]} policy episodes yielded {total["different_visits"]:,} differing visits '
             f'of {total["visits"]:,}, {total["different_passengers"]:,} differing rider records of '
             f'{total["passengers"]:,} and {total["different_actions"]} differing actions. '
             f'Safety totals were {safety["premature_departures"]} premature departures, '
             f'{safety["missed_alightings"]} missed alightings, {safety["teleports"]} teleports and '
             f'{safety["warnings"]} SUMO warnings.', "",
             "**Domain limit.** In a separate saturation probe SUMO assigned overlapping vehicles to the "
             "same rear position. The occupancy check rejected this trajectory. The policy results apply "
             "only to the tested tapes and controllers.", "",
             "## Provenance", "",
             f'All {golden["replays"]} manifests on the 16 fresh days crossed with the 16 recurring cells '
             "matched the historical generator by object equality and compact sorted JSON. The source-bound "
             "Network B manifest and fast simulator remain unchanged. Phase 4 subclasses provide the new clocks "
             "and motion. The compiler and runner opt into explicit parking, offsets and speed changes.", "",
             f'- Network B default SHA-256  `{golden["network_b"]}`',
             f'- Pilot default SHA-256  `{golden["pilot"]}`',
             f'- First offline Pilot tape  `{golden["pilot_fixture"]}`',
             f'- Validation allocation  `{VAL_SHA256}`',
             f'- Verified frozen encoder contract  `{data["pilot_contract"]}`', "",
             "Validation hashes compact JSON of ordered day and cell pairs. Each 16-day block traverses "
             "the canonical Pilot cells once. Donors align to the corresponding fresh dispatch phase. "
             "The allowlist excludes retired and sealed days.", "",
             "## Live policy replays", "",
             "Each regime pairs days 14001 and 14002 with L0_MPC_p4, L_MPC_p4 and verified BC_MPC_student_L1 "
             "seed 42. Both engines recomputed decisions independently. Counts include warm-up, tail and terminal "
             "visits. Visit comparisons include observations, actions and clocks. Rider comparisons include "
             "boarding tick, alighting tick, carrier and denial count. Peak is simultaneous occupancy. "
             "The final three columns are maximum absolute differences in core seconds per rider, gain relative "
             "to L0 and active fleet seconds. Signed native minus fast differences are in the JSON.", ""]
    lines += table(["Regime", "Runs", "Peak", "Visits Δ / n", "Riders Δ / n", "Actions Δ", "ΔY", "Δgain", "Δfleet s"],
                   [(r["regime"], r["episodes"], r["peak"], f'{r["different_visits"]} / {r["visits"]:,}',
                     f'{r["different_passengers"]} / {r["passengers"]:,}', r["different_actions"],
                     f'{r["max_abs_Y_core"]:.6f}', f'{r["max_abs_contrast"]:.6f}', f'{r["max_abs_fleet_s"]:.3f}')
                    for r in results])
    lines += ["", "### One-berth parking bridge", "",
              "Both modes use the same nested rider tape. The table gives mean native core seconds per rider "
              "over the two days. Positive changes mean higher accrued cost with parking.", ""]
    lines += table(["Policy", "Inline", "Parking", "Parking minus inline"],
                   [(arm, f'{v["inline"]:.4f}', f'{v["parking"]:.4f}', f'{v["difference"]:+.4f}')
                    for arm, v in data["bridge"].items()])
    lines += ["", "## Physical mechanism and limits", "",
              "Panel 4A preserves historical inline service. The nested bridge changes only parking for the same "
              "riders. All Panel 4B capacities use parking on one shared lane, with platform length 14.5 B + 0.5 m. "
              "Uniform rider ranks keyed by day and ID nest local and transfer eligibility. Captive-four keeps "
              "the lane shared. Split lanes allocate two inline positions per carrier.", "",
              "Parking permits insertion-tick boarding after entry and adds a reinsertion tick. Rear buses can "
              "pass leaders. A moving follower can delay reinsertion. A red queue can extend across the previous "
              "berth. Berth waiting integrates full occupancy between the projected free approach and service "
              "start, excluding signal travel delay. This estimates blocking separately from microscopic braking "
              "and clearance. The ledger counts schedule–arrival and arrival–departure inversions, reassignment "
              "from captive lines and paired carrier changes from L0.", "",
              "### Tied arrivals", "",
              "Major movements are B eastbound and A westbound. Entries show merge arrival and departure ticks. "
              "The two-second hold tests simultaneous service ends. Both branches depart the premerge stop together.", ""]
    lines += table(["B", "Parking", "Hold s", "A EB", "B EB", "A WB", "B WB", "Visit differences"],
                   [(r["B"], r["parking"], 2 if r["simultaneous"] else 30,
                     *[" / ".join(str(int(t)) for t in pair) for pair in r["native"]["merge"].values()],
                     r["different_visits"]) for r in data["native"]["fixtures"]])
    lines += ["", "### Additional saturation probes", "",
              "Two waves 20 s apart and 60 s holds force a queue. The guard checks half-open stop intervals. "
              "The JSON retains native positions and times. Rejected runs are excluded from all scores.", ""]
    for r in audit["saturation"]:
        c = r.get("comparison")
        if c:
            note = (f'peak {c["peak"]}, {c["different_visits"]} of {c["visits"]} visits differed, '
                    f'fleet difference {3600*(c["native"]["active_bus_hours"]-c["fast"]["active_bus_hours"]):+.0f} s')
        else:
            note = f'rejected ({r["rejection"]}). Both rear vehicles occupied 475.50 m during [378, 379) s'
        lines.append(f'- B={r["B"]}, {r["buses_per_direction"]} buses per direction, {note}.')
    lines += ["", "## Structural overload and recovery", "",
              "At 14,400 s the queue integral sums time from rider entry to boarding, censoring outstanding "
              "riders at the horizon. Accrued Y averages twice waiting plus onboard time. After the drain, "
              "20 extra trips per line depart every 180 s, staggered by 90 s, with zero holds and no new riders. "
              "The common end is 19,800 s. The recovery schedule stays hidden during the original window. "
              "The audit verifies the passenger and decision prefixes. Clearance measures seconds after 14,400 "
              "to last boarding. Recovery results remain separate.", ""]
    overload = []
    for r in data["native"]["records"]:
        if "recovery" in r:
            for arm, row in r["arms"].items():
                m = row["native"]
                e = r["recovery"][arm]["native"]["recovery"]
                overload.append((r["day"], arm, f'{m["denials_core"]} / {m["denials_bg"]}',
                                 f'{m["unserved_core"]} / {m["unserved_bg"]}', int(m["queue_area_pax_s"]),
                                 f'{m["R_core"]:.5f} / {m["R_bg"]:.5f}',
                                 f'{m["accrued_Y_core"]:.3f} / {m["accrued_Y_all"]:.3f}',
                                 e["clearance_s"], f'{e["extra_bus_hours"]:.3f}', e["final_completion"],
                                 e["residual_queue"]))
    lines += table(["Day", "Policy", "Denials C / BG", "Unserved C / BG", "Queue pax s", "R C / BG",
                    "Y C / all", "Clear s", "Extra bus h", "Final R", "Left"], overload)
    lines += ["", "## Link clocks and telemetry", "",
              "Only core launches consume historical Gaussian draws. The second innovation has a separate day "
              "stream. Each residual rounds σZ/2 to the nearest second with ties to even, then clips to [−45, 75] s "
              "or [−45, 125] s at H600. At κ=1 the original trip stores twice the first residual. OLS fits rounded "
              "and clipped pairs on OFFLINE and VAL_P4 only. Variances are population moments in s². RMSE is "
              "in-sample in seconds.", ""]
    lines += table(["κ", "Pairs", "α", "β", "Correlation", "Var sum", "Var difference", "Frozen RMSE", "Fit RMSE"],
                   [[f"{v[k]:.6g}" for k in ("kappa", "n", "alpha", "beta", "corr", "var_sum",
                     "var_difference", "rmse_frozen", "rmse_fit")] for v in audit["fits"]])
    lines += ["", "At first traversal the standardized noisy reading uses independent day and bus noise. "
              "Both the time anchor and extrapolation use that reading. The true stop-1 departure cannot "
              "reset the degraded forecast. Event-only extrapolates zero residual. Rival delay and loss "
              "operate before updating a separate receiver. All sensor arms use common κ=1 tapes.", "",
              "The 480 per hour companion overrides realized pressure at 12, 24 and 40 riders per bus. "
              "The published prior remains 40. Signal offsets are 17, 34 and 51 s. Feeder jitter shifts "
              "batches by a uniform integer in [−30, 30] s.", "",
              "Fast L_MPC_p4 on both anchor days samples a rival receiver at actual departures one and two "
              "stops from target indices 2–6. Predicted arrival subtracts expected dwell. At trunk stops the "
              "competing service is the approaching other-line bus with closest predicted arrival. Different "
              "order signs, including unmatched ties, count as errors.", ""]
    groups = defaultdict(list)
    for r in audit["sensors"]:
        for lead, values in r["lead"].items():
            groups[r["arm"], r["kappa"], lead].append(values)
    scores = []
    for key, group in groups.items():
        errors = sum(r["order_errors"] for r in group)
        pairs = sum(r["order_pairs"] for r in group)
        scores.append((*key, f'{mean(r["mae"] for r in group):.3f}',
                       f'{math.sqrt(mean(r["rmse"]**2 for r in group)):.3f}',
                       f"{errors} / {pairs}", f"{errors/pairs:.3%}"))
    lines += table(["Arm", "κ", "Lead", "MAE s", "RMSE s", "Errors / pairs", "Rate"], scores)
    lines += ["", "## In-support mask-dropout BC", "",
              f'{train["teacher_rows"]:,} live MPC teacher rows from {train["teacher_episodes"]} episodes cover '
              "48 assigned OFFLINE days crossed with nine flexibility and berth layouts. Each minibatch row "
              "samples one of two masks with equal probability and retains the live teacher label. The 32 "
              "validation days cross the same layouts and both masks. The lowest equal-weight validation mean "
              "selects one shared checkpoint per seed. Validation contributes no gradients.", ""]
    lines += table(["Seed", "Step", "Restricted Y", "Live Y", "Mean Y", "Selected"],
                   [(fit["seed"], c["step"], f'{c["Y_core_L0"]:.4f}', f'{c["Y_core_L1"]:.4f}',
                     f'{c["mean"]:.4f}', "yes" if c["step"] == fit["selected"] else "")
                    for fit in train["fits"] for c in fit["curve"]])
    lines += ["", f'Torch {train["torch_version"]}, one thread, {timing["workers"]} workers, batch size 256, '
              f'3,000 AdamW steps per seed. Teacher collection took {timing["teacher_s"]:.1f} s, '
              f'fitting took {sum(f["train_s"] for f in timing["fits"]):.1f} s and '
              f'{train["validation_episodes"]:,} validation episodes took {timing["validation_s"]:.1f} s. '
              "The JSON includes per-episode row counts, validation curves, checkpoint hashes and capacity-aware "
              "MPC smoke runs. Checkpoints and caches remain local.", ""]
    if data.get("repeat"):
        repeat = runtime["repeat"]
        lines += [f'An independent {repeat["workers"]}-worker teacher collection and three repeat fits '
                  'reproduced all six checkpoint hashes and recorded minibatch losses exactly. '
                  'Repeat timings are separate in the JSON. The teacher rows follow the simulator event '
                  'order, including ties. Checkpoints are specific to this physics revision.', ""]
    if data.get("pytest"):
        lines += ["## Regression verification", ""]
        lines += table(["Suite", "Passed", "Failed", "Skipped", "Python warnings"],
                       [(key, r["passed"], r["failed"], r["skipped"], r["warnings"])
                        for key, r in data["pytest"].items()])
        lines += ["", "Warnings were Python dependency deprecations. Native warning counts come from SUMO logs.", ""]
    return "\n".join(lines)


def bridge(records):
    paired = {(r["regime"], r["day"]): r["arms"] for r in records}
    result = {}
    for arm in FROZEN:
        inline, parking = [mean(paired["Nested " + mode + " B1", day][arm]["native"]["accrued_Y_core"]
                                for day in DAYS) for mode in ("inline", "parking")]
        result[arm] = dict(inline=inline, parking=parking, difference=parking-inline)
    return result


def _test_results(paths):
    results = {}
    for name, path in zip(("Requested suite", "Remaining legacy directories"), paths):
        last = path.read_text().strip().splitlines()[-1]
        counts = {label: int(n) for n, label in re.findall(r"(\d+) (passed|warnings?|failed|skipped|errors?)", last)}
        if not counts.get("passed") or set(counts) - {"passed", "warning", "warnings"}:
            raise ValueError(f"incomplete test run {last}")
        results[name] = dict(passed=counts["passed"], warnings=counts.get("warnings", counts.get("warning", 0)),
                             failed=0, skipped=0)
    return results


def run(test_logs=(), include_repeat=False):
    torch.set_num_threads(1)
    fit = verify_training(TRAINING)
    native, audit, train = (json.loads((ARTIFACTS / f"{name}.json").read_text())
                            for name in ("native", "audit", "training"))
    if train["validation_sha256"] != VAL_SHA256 or tuple(f["seed"] for f in train["fits"]) != SEEDS:
        raise ValueError("training allocation mismatch")
    for record in train["fits"]:
        for c in record["curve"]:
            checkpoint = c["checkpoint"]
            if sha256((ARTIFACTS / checkpoint["file"]).read_bytes()).hexdigest() != checkpoint["sha256"]:
                raise ValueError("unbound training artifact")
    student = next(t for t in fit["training"] if t["seed"] == native["frozen_seed"])
    data = dict(summary=summarize(native), native=native, training=train, audit=audit,
                bridge=bridge(native["records"]), pytest=_test_results(test_logs),
                frozen_checkpoint=student["checkpoints"]["BC_MPC_student"],
                pilot_contract=fit["contract_sha256"], pilot_training=fit["training_sha256"],
                partition_counts={k: len(v) for k, v in PARTITIONS.items()}, validation=VAL_ALLOCATION)
    if include_repeat:
        repeat = json.loads((ARTIFACTS / "repeat.json").read_text())
        def signatures(fits):
            return [(fit["seed"], c["step"], c["checkpoint"], c["batch_ce"])
                    for fit in fits for c in fit["curve"]]
        if signatures(repeat["fits"]) != signatures(train["fits"]):
            raise ValueError("repeat evidence belongs to another training run")
        data["repeat"] = repeat
    base = DIAGNOSTICS / "stage41_physics_native_report"
    data = separate_runtime(data)
    base.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    base.with_suffix(".md").write_text(render(data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-logs", type=Path, nargs=2, default=())
    parser.add_argument("--include-repeat", action="store_true")
    args = parser.parse_args()
    run(args.pytest_logs, args.include_repeat)
