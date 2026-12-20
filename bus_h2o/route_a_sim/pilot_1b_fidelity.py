"""Pilot 1B. Compare within-engine policy-minus-zero responses to frozen SUMO.

Run from the repository root with --seeds 5 --workers 6. A complete episode is
the unit of work. Unchanged runs resume from a content-addressed cache in /tmp.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from bus_h2o.envs.all_lines_sim_env import AllLinesSimEnv
from bus_h2o.mdp_contract_v4 import RAW_EVENT_STATE_INDEX as IDX
from bus_h2o.passenger_time import aggregate_passenger_time_snapshots
from reproducibility.audit_simulator_intervention_fidelity_v7 import (
    EPISODE_SECONDS, _hold_seconds, _policy_seed, simulator_input_hashes,
)

ARCHIVE = HERE.parent / "calibrated_env/intervention_fidelity_audit_v7_formal_v3.json"
OUTPUT = HERE / "diagnostics/pilot_1b_fidelity_report"
ZERO = "zero"
HALF = "headway-gain-0.5"
BETA = "random-hurdle-p0.5-beta1-3"
UNIFORM = "random-hurdle-p0.5-uniform"
GAIN = "h_H"
RULE = "causal h_H+60"
ARMS = {1.25: (ZERO, BETA, UNIFORM, HALF, GAIN, RULE), 1.0: (ZERO, HALF, BETA)}


def _ablated(shared=False, clock=False, alighting=False):
    return dict(
        route_a_aligned=True, align_keyed_runtime_rng=True,
        align_shared_stop_boarding=shared, align_open_door_hold_clock=clock,
        align_alighting_clock=alighting, align_decision_time_neighbors=False,
    )


VARIANTS = {
    "legacy": dict(route_a_aligned=False),
    "keyed": _ablated(),
    "keyed+shared": _ablated(shared=True),
    "keyed+clock": _ablated(clock=True),
    "keyed+shared+clock": _ablated(shared=True, clock=True),
    "keyed+shared+clock+alight": _ablated(shared=True, clock=True, alighting=True),
    "aligned": dict(route_a_aligned=True),
}


FIELDS = {
    "Y": "generalized_seconds_per_person",
    "W": "wait_seconds_per_person",
    "I": "in_vehicle_seconds_per_person",
    "R": "completion_rate",
    "trip": "trip_duration_seconds",
    "hold": "mean_hold_seconds",
    "decisions": "control_decisions",
}


def _inputs(archive):
    # Ignored binary data are usually present only in the main checkout.
    for root in (ROOT, ROOT.parents[1]):
        env = root / "bus_h2o/calibrated_env"
        xml = env.parent / "network_data/a_sorted_busline_edge.xml"
        if xml.is_file() and (env / "observation_speed_profiles_v7_v1.npz").is_file():
            inputs = simulator_input_hashes(
                env, network_path=xml, runtime_calibration_version="v7_v4"
            )
            if inputs["runtime_sha256"] != archive["simulator"]["inputs"]["runtime_sha256"]:
                raise ValueError(f"v7 simulator inputs differ from the archive in {env}")
            return env, xml
    raise FileNotFoundError("Missing v7 calibration or network XML in worktree and main checkout")


def _holds(policy, raw, rng):
    # Reuse the v7 audit's exact batched hurdle RNG, precision and raw headway rule.
    holds = _hold_seconds(policy, raw, rng)
    if policy["policy_name"] == RULE:
        seconds = raw[:, IDX["sim_time_seconds"]]
        gate = (
            (seconds >= 3600) & (seconds < 18000)
            & (raw[:, IDX["forward_bus_present"]] == 1)
            & (raw[:, IDX["backward_bus_present"]] == 0)
            & (raw[:, IDX["eligible_arrival_rate_per_second"]] > 0)
            & (raw[:, IDX["onboard_passengers"]] <= 0.25 * raw[:, IDX["bus_capacity"]])
        )
        holds[gate] = 60.0
    return holds


def _episode(env_path, xml, variant, demand, policy, seed):
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(_policy_seed(policy["policy_name"], seed, demand))
    with redirect_stdout(io.StringIO()):
        env = AllLinesSimEnv(
            str(env_path), observation_schema="v7", episode_seconds=EPISODE_SECONDS,
            observation_speed_seed=seed, demand_scale=demand, network_xml=str(xml),
            **VARIANTS[variant],
        )
        env.reset()
    holds = []
    while not env.done:
        # In the calibrated one-way schedule one bus ID maps to one trip.
        agents = sorted(key for key, values in env.state.items() if values)
        if not agents:
            env.step_to_event({})
            continue
        raw = np.asarray([env.state[key][-1] for key in agents], dtype=np.float32)
        batch = _holds(policy, raw, rng)
        holds.extend(batch.tolist())
        env.step_to_event({key: [float(h), 1.0] for key, h in zip(agents, batch)})
    return _metrics(env, holds)


def _metrics(env, holds):
    lines = tuple(env.line_map.values())
    ledger = aggregate_passenger_time_snapshots(line.passenger_time_ledger.snapshot() for line in lines)
    people = [p for line in lines for p in line.last_episode_passengers]
    buses = [b for line in lines for b in line.bus_all]
    journeys = env.last_episode_journey_summary
    first_legs = sorted((p.journey_id, p.source_departure_time) for p in people if p.leg_index == 0)
    n = len(first_legs)
    if not (
        env.current_time == ledger.time_seconds == EPISODE_SECONDS
        and journeys["journey_state_balance_error"] == 0
        and 0 < n == journeys["generated_journeys"] == journeys.get("departed_journeys", n)
        and n == len({key for key, _ in first_legs})
        and len(buses) == 389 and all(b.terminal_arrival_time is not None for b in buses)
    ):
        raise RuntimeError(f"Pilot episode failed cohort, service or horizon checks: {journeys}")

    # Split the exact one-second ledger by the outcome of each ride leg.
    boarded_wait = stranded_wait = onboard = stranded = 0
    for p in people:
        ready = math.ceil(p.appear_time - 1e-9)
        if p.boarding_time is None:
            stranded += 1
            stranded_wait += EPISODE_SECONDS - ready
        else:
            boarded_wait += p.boarding_time - ready
            onboard += (p.arrive_time if p.arrive_time is not None else EPISODE_SECONDS) - p.boarding_time
    if not (
        stranded == ledger.waiting_passengers
        and boarded_wait + stranded_wait == ledger.accrued_wait_seconds
        and onboard == ledger.accrued_in_vehicle_seconds
        and journeys["completed_journeys"] + stranded == n
    ):
        raise RuntimeError("Terminal passenger timestamps fail to reproduce the ledger and partition")
    departure_times = defaultdict(list)
    for b in buses:
        for stop, _, departure in b.stop_records:
            departure_times[b.line_id_str, stop].append(departure)
    gaps = [gap for times in departure_times.values() for gap in np.diff(sorted(times))]
    result = {
        "cohort": hashlib.sha256(json.dumps(first_legs).encode()).hexdigest(),
        "n": n, "decisions": len(holds), "hold": float(np.mean(holds)),
        "Y": (2 * ledger.accrued_wait_seconds + onboard) / n,
        "W": ledger.accrued_wait_seconds / n, "I": onboard / n,
        "R": journeys["completion_rate"],
        "trip": float(np.mean([b.terminal_arrival_time - b.launch_time for b in buses])),
        "depart_gap_sd": float(np.std(gaps)),
        "boarded_2W": 2 * boarded_wait / n, "stranded_2W": 2 * stranded_wait / n,
        "stranded": stranded, "transfers": journeys["created_transfer_ride_legs"],
        "full_visits": sum(load == b.capacity for b in buses for load in b.stop_load_l),
        "unserved_visits": sum(sum(b.stop_strand_l) for b in buses),
    }
    if buses[0].align_open_door_hold_clock:
        for name in ("hold_boardings", "capacity_denials", "late_release_seconds"):
            result[name] = sum(getattr(b, name) for b in buses)
    if buses[0].align_alighting_clock:
        result["missed_alightings"] = sum(b.missed_alightings for b in buses)
    return result


def _cache_path():
    sources = [
        ARCHIVE, HERE.parent / "envs/all_lines_sim_env.py",
        HERE.parent / "passenger_time.py", *sorted(HERE.parent.glob("mdp_contract_v*.py")),
        *sorted((HERE.parent / "sim_core").glob("*.py")),
        ROOT / "SimpleSAC/transit_v4/policies.py",
        ROOT / "reproducibility/audit_simulator_intervention_fidelity_v7.py",
    ]
    digest = hashlib.sha256((sys.version + np.__version__).encode())
    # A reporting-only change need not invalidate completed simulations.
    digest.update(Path(__file__).read_bytes().split(b"\ndef _archive_index(")[0])
    for source in sources:
        digest.update(source.read_bytes())
    path = Path("/tmp") / f"pilot1b-{os.getuid()}-{digest.hexdigest()}"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _run(archive, seeds, workers, fresh):
    env, xml = _inputs(archive)
    policies = {p["policy_name"]: p for p in archive["design"]["policies"]}
    for name in (GAIN, RULE):
        policies[name] = dict(policy_name=name, policy="headway-balance", headway_gain=1.0)
    cache = _cache_path()
    episodes, pending = {}, {}
    started = time.monotonic()
    order = ("legacy", "aligned", *list(VARIANTS)[1:-1])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for demand in ARMS:
            for variant in order:
                for name in ARMS[demand]:
                    for seed in seeds:
                        key = (variant, demand, name, seed)
                        path = cache / ("_".join(map(str, key)) + ".json")
                        if not fresh and path.is_file():
                            episodes[key] = json.loads(path.read_text())
                        else:
                            job = pool.submit(_episode, env, xml, variant, demand, policies[name], seed)
                            pending[job] = key, path
        total = len(episodes) + len(pending)
        print(f"{total} episodes, {len(episodes)} cached, {workers} workers", flush=True)
        for job in as_completed(pending):
            key, path = pending[job]
            try:
                episodes[key] = job.result()
            except Exception as error:
                for task in pending:
                    task.cancel()
                raise RuntimeError(f"Episode failed: {key}") from error
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(episodes[key], allow_nan=False))
            temp.replace(path)
            print(f"[{len(episodes)}/{total}, {time.monotonic()-started:.0f}s] "
                  f"{key} Y={episodes[key]['Y']:.2f}", flush=True)
    return episodes


def _archive_index(rows, block):
    result = {}
    for row in rows:
        key = row["demand_scale"], row["policy_name"], row[block]
        if key in result:
            raise ValueError(f"Duplicate archive row {key}")
        result[key] = {k: row["metrics"][name] for k, name in FIELDS.items()}
    return result


def _sumo_versions(rows):
    """Check runtime provenance when the archived sidecars are available."""
    counts = defaultdict(int)
    for row in rows:
        source = row["source"]
        suffix = source["summary"].split("/bus_h2o/")[-1]
        for root in (ROOT, ROOT.parents[1]):
            path = root / "bus_h2o" / suffix
            if path.is_file():
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != source["summary_sha256"]:
                    raise ValueError(f"Archived sidecar changed: {path}")
                counts[json.loads(data)["runtime"]["sumo_version"]] += 1
                break
    return dict(counts)


def _paired(policy, zero):
    if len(policy) != len(zero):
        raise ValueError("Missing paired episodes")
    return {key: np.array([a[key] - b[key] for a, b in zip(policy, zero)])
            for key in policy[0] if key != "cohort"}


def _interval(a, b):
    """Pointwise 90% Welch interval on independent sets of paired differences."""
    if min(len(a), len(b)) < 2:
        return None
    gap = a.mean() - b.mean()
    x, y = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if x + y == 0:
        return [float(gap), float(gap)]
    df = (x + y) ** 2 / (x ** 2 / (len(a) - 1) + y ** 2 / (len(b) - 1))
    half = t.ppf(0.95, df) * math.sqrt(x + y)
    return [float(gap - half), float(gap + half)]


def _row(variant, demand, name, sim, base, sumo, blocks):
    d = _paired(sim, base)
    row = dict(
        variant=variant, demand=demand, policy=name,
        sim_dY=float(d["Y"].mean()), sim_d2W=float(2*d["W"].mean()),
        sim_dI=float(d["I"].mean()), sim_dR_pp=float(100*d["R"].mean()),
        sim_wins=int((d["Y"] < 0).sum()),
        sim_sd_dY=float(d["Y"].std(ddof=1)) if len(sim) > 1 else None,
        sim_means={k: float(np.mean([s[k] for s in sim])) for k in d},
        paired_sim_dY=d["Y"].tolist(),
        sumo_dY=None, sumo_d2W=None, sumo_dI=None, sumo_dR_pp=None, sumo_wins=None,
        gap_dY=None, gap_2W=None, gap_I=None, gap_dR_pp=None, sign_flip=None,
        gap_dY_ci90=None, gap_dR_pp_ci90=None,
    )
    if name not in (GAIN, RULE):
        s = _paired([sumo[demand, name, i] for i in blocks],
                    [sumo[demand, ZERO, i] for i in blocks])
        row.update(
            sumo_dY=float(s["Y"].mean()), sumo_d2W=float(2*s["W"].mean()),
            sumo_dI=float(s["I"].mean()), sumo_dR_pp=float(100*s["R"].mean()),
            sumo_wins=int((s["Y"] < 0).sum()),
            sign_flip=bool(s["Y"].mean() * d["Y"].mean() < 0),
            gap_dY_ci90=_interval(d["Y"], s["Y"]),
            gap_dR_pp_ci90=_interval(100*d["R"], 100*s["R"]),
        )
        for metric, key in (("dY", "dY"), ("d2W", "2W"), ("dI", "I"), ("dR_pp", "dR_pp")):
            row["gap_" + key] = row["sim_" + metric] - row["sumo_" + metric]
        if not math.isclose(row["gap_dY"], row["gap_2W"] + row["gap_I"], abs_tol=1e-8):
            raise RuntimeError("Waiting and in-vehicle gaps fail to reconcile")
    return row


def _effects(rows):
    """High-demand changes in response, paired by fast seed across variants."""
    joint = "keyed+shared+clock"
    contrasts = {
        "Keyed vs legacy": ("keyed", "legacy"),
        "Shared vs keyed": ("keyed+shared", "keyed"),
        "Clock vs keyed": ("keyed+clock", "keyed"),
        "Shared × clock": (joint, "keyed+shared", "keyed", "keyed+clock"),
        "Alighting after both": (joint+"+alight", joint),
        "Neighbors last": ("aligned", joint+"+alight"),
    }
    effects = []
    for policy in (BETA, UNIFORM):
        by_variant = {r["variant"]: r for r in rows if r["policy"] == policy and r["demand"] == 1.25}
        for label, variants in contrasts.items():
            effect = dict(policy=policy, contrast=label)
            for metric in ("paired_sim_dY", "sim_d2W", "sim_dI", "sim_dR_pp"):
                effect[metric] = sum((-1)**i * np.asarray(by_variant[v][metric])
                                     for i, v in enumerate(variants))
            changes = effect.pop("paired_sim_dY")
            effect["sim_dY"] = float(changes.mean())
            effect["ci90"] = None
            if len(changes) > 1:
                half = t.ppf(.95, len(changes)-1) * changes.std(ddof=1) / math.sqrt(len(changes))
                effect["ci90"] = [effect["sim_dY"] - half, effect["sim_dY"] + half]
            effects.append(effect)
    return effects


def _report(archive, episodes, seeds):
    sumo = _archive_index(archive["sumo_rows"], "realization_block_id")
    legacy = _archive_index(archive["simulator_episodes"], "simulator_seed")
    blocks = sorted({k[2] for k in sumo})
    if (len(blocks) != 10 or len(sumo) != 240 or len(legacy) != 240
            or archive["design"]["episode_seconds"] != EPISODE_SECONDS):
        raise ValueError("Unexpected v7 archive design")
    old_seeds = sorted({k[2] for k in legacy})
    historical = []
    for name in (BETA, UNIFORM):
        archived = _row(
            "archived-legacy", 1.25, name,
            [legacy[1.25, name, i] for i in old_seeds],
            [legacy[1.25, ZERO, i] for i in old_seeds], sumo, blocks,
        )
        historical.append({k: archived[k] for k in (
            "policy", "sim_dY", "sim_d2W", "sim_dI", "sumo_dY", "sumo_d2W", "sumo_dI",
            "gap_dY", "gap_2W", "gap_I", "sim_wins", "sumo_wins",
        )})
    errors = []
    for (variant, demand, name, seed), metrics in episodes.items():
        if metrics["cohort"] != episodes["legacy", demand, ZERO, seed]["cohort"]:
            raise RuntimeError(f"Initiated passenger cohort changed for {variant} {demand} {name}")
        if variant == "legacy" and (demand, name, seed) in legacy:
            old = legacy[demand, name, seed]
            errors.append(max(abs(metrics[k] - old[k]) for k in FIELDS))
    rows = []
    for demand in ARMS:
        for variant in VARIANTS:
            for name in ARMS[demand]:
                sim = [episodes[variant, demand, name, i] for i in seeds]
                zero = [episodes[variant, demand, ZERO, i] for i in seeds]
                rows.append(_row(variant, demand, name, sim, zero, sumo, blocks))
    return dict(
        archive=ARCHIVE.relative_to(ROOT).as_posix(),
        archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        runtime_sha256=archive["simulator"]["inputs"]["runtime_sha256"],
        python=sys.version.split()[0], numpy=np.__version__, episode_seconds=EPISODE_SECONDS,
        simulator_seeds=seeds, sumo_blocks=blocks, variants=VARIANTS,
        archived_fast_seeds=old_seeds, archived_high_demand=historical,
        verified_sumo_sidecars=_sumo_versions(archive["sumo_rows"]),
        departed_by_seed={
            str(demand): [episodes["aligned", demand, ZERO, i]["n"] for i in seeds]
            for demand in ARMS
        },
        episodes=len(episodes), legacy_rechecked=len(errors),
        legacy_max_abs_error=max(errors, default=None), legacy_metrics=FIELDS,
        comparison="Within-engine policy minus zero, then fast minus SUMO. "
                   "Independent-sample Welch 90% intervals on paired responses. "
                   "h_H and causal h_H+60 have no archived SUMO reference.",
        rows=rows, response_changes=_effects(rows),
    )


def _fmt(value, digits=2):
    return "—" if value is None else f"{value:+.{digits}f}"


def _markdown(report):
    rows = report["rows"]
    seeds = ", ".join(map(str, report["simulator_seeds"]))
    versions = ", ".join(f"{n} from {v}" for v, n in report["verified_sumo_sidecars"].items())
    high = {(r["variant"], r["policy"]): r for r in rows if r["demand"] == 1.25}
    lines = [
        "# Pilot 1B signed intervention fidelity",
        "",
        f"Fast seeds {seeds} and ten archived SUMO blocks (0–9) at 24,000 s. "
        "Each engine pairs policy and zero within its own blocks. "
        "Negative ΔY means lower passenger cost. Gaps are fast minus SUMO, in s/pax "
        "except completion (percentage points). A flip compares point estimates.",
        "",
        "The archive lacks gain one and the causal rule. Dashes indicate unavailable values. "
        "Both use raw scheduled-headway feedback. The rule sets 60 s only for "
        "3600 ≤ t < 18000, a present predecessor, an absent follower, a positive nominal "
        "rate and load ≤ 25% of capacity. Legacy demand scaling preserves the rate sign.",
        "",
        f"All {report['episodes']} fast episodes passed cohort, ledger and service checks. "
        f"{report['legacy_rechecked']} legacy episodes overlap the archive. The maximum absolute "
        f"metric difference was {report['legacy_max_abs_error']}.",
        f"SUMO sidecars verified by SHA-256 included {versions}." if versions else
        "No local SUMO sidecars were available to verify the runtime version.",
        "",
        "The keyed variant also enables the aligned observation and accounting contract. "
        "Shared adds first-feasible boarding. Clock adds timed boarding and exact holds. "
        "Alight adds timed alighting. Aligned also refreshes neighbors at service completion. "
        "Random commands follow the archived batch RNG, so changes in eligibility or event order "
        "can change the command assigned to a given bus.",
        "",
        "## Physical checks",
        "",
        "The archived fast simulator already reduces waiting under both random policies. "
        "It understates the waiting benefit and overstates the riding penalty. "
        "The original ten-seed comparison at 1.25× is separate from the reruns below.",
        "",
        "| Policy | Fast ΔY | SUMO ΔY | Fast 2ΔW | SUMO 2ΔW | Fast ΔI | SUMO ΔI | Gap ΔY |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["archived_high_demand"]:
        name = "Beta" if row["policy"] == BETA else "Uniform"
        values = [_fmt(row[k]) for k in (
            "sim_dY", "sumo_dY", "sim_d2W", "sumo_d2W", "sim_dI", "sumo_dI", "gap_dY"
        )]
        lines.append("| " + " | ".join([name] + values) + " |")
    lines.extend([
        "",
        "The live libsumo fixture in `test_sim_alignment.py` uses bus 7X_1, stop 7X02, "
        "four riders waiting and four due to alight. With the first boarding already "
        "visible, mandatory dwell is 11.5 s. Boarding occurs at offsets 0, 2, 4 and 7 s. "
        "At zero hold only two alight, at 9 and 12 s. A 5 s hold admits alighting at "
        "14 and 17 s as well. Riders carried past a stop occupy seats downstream.",
        "",
        "The shared-stop fixture gives 12 riders both 102S and 7S. The bus on 7S "
        "arrives first and starts boarding. Both buses then draw from the same queue. "
        "The 12 riders board exactly once in total.",
        "",
        "The aligned clock retains fractional work on one-second steps. A controlled zero "
        "uses the observed two ticks after decision for command and release. It adds "
        "ceil(hold) in full by design, so 1 s is distinct even though the live API can "
        "quantize 0 and 1 together. New boarding is possible through the release tick. "
        "The fast model releases remaining riders at vehicle retirement and starts any "
        "next leg one tick later at the specified transfer stop. It does not resolve "
        "access walks, recovery routing after a missed transfer, berth conflicts or signal "
        "phases. Segment draws keep the archived hour and demand strata.",
        "",
        "## What changes the high-demand response",
        "",
        "The following comparison holds the keyed runtime, shared queue and boarding "
        "settings fixed. It adds competition between boarding and alighting for the "
        "same door clock, then updates neighbor timing last. Misses count riders "
        "still aboard when the bus leaves their intended stop. The count can fall "
        "under holding because extra service frees seats for later stops.",
        "",
    ])
    joint = "keyed+shared+clock"
    for name, label in ((BETA, "Beta"), (UNIFORM, "Uniform")):
        before = high[joint, name]
        after = high[joint + "+alight", name]
        result = high["aligned", name]
        zero = high["aligned", ZERO]["sim_means"]
        means = result["sim_means"]
        lines.extend([
            f"- **{label}** ΔY goes from {_fmt(before['sim_dY'])} to "
            f"{_fmt(after['sim_dY'])} s/pax with serial exchange and to "
            f"{_fmt(result['sim_dY'])} with decision-time neighbors. In the aligned "
            f"runs, mean misses go from {zero['missed_alightings']:.1f} under zero "
            f"to {means['missed_alightings']:.1f}. The number waiting at the horizon "
            f"changes by {_fmt(means['stranded'] - zero['stranded'], 1)}. "
            f"The remaining gap consists of {_fmt(result['gap_2W'])} in 2ΔW "
            f"and {_fmt(result['gap_I'])} in ΔI.",
        ])
    lines.extend([
        "",
        "These are conditional changes in the fast model. The archived SUMO "
        "aggregates do not identify the contribution of individual mechanisms.",
        "",
        "## Policy responses against each variant’s own zero",
        "",
        "| Demand | Variant | Policy | sim_dY | sumo_dY | gap_dY | gap_2W | gap_I | sim_dR_pp | sumo_dR_pp | sign_flip |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in rows:
        fields = [f"{row['demand']:.2f}", row["variant"], row["policy"]]
        fields.extend(_fmt(row[k]) for k in ("sim_dY", "sumo_dY", "gap_dY", "gap_2W", "gap_I"))
        fields.extend(_fmt(row[k], 3) for k in ("sim_dR_pp", "sumo_dR_pp"))
        fields.append({False: "no", True: "yes", None: "—"}[row["sign_flip"]])
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "## Aligned uncertainty screen",
        "",
        "The Route A screen asks whether the entire 90% error interval lies within "
        "±5 s/pax and ±0.05 percentage points. These exploratory intervals use "
        "independent fast and SUMO samples. Missing references cannot establish equivalence.",
        "",
        "| Demand | Policy | ΔY error, 90% CI | Δcompletion error, 90% CI (pp) | Both inside |",
        "|---:|---|---|---|---|",
    ])
    for row in rows:
        if row["variant"] != "aligned" or row["policy"] == ZERO:
            continue
        welfare, completion = row["gap_dY_ci90"], row["gap_dR_pp_ci90"]
        if not welfare or not completion:
            continue
        inside = max(map(abs, welfare)) <= 5 and max(map(abs, completion)) <= 0.05
        lines.append(f"| {row['demand']:.2f} | {row['policy']} | "
                     f"[{_fmt(welfare[0])}, {_fmt(welfare[1])}] | "
                     f"[{_fmt(completion[0], 3)}, {_fmt(completion[1], 3)}] | "
                     f"{'yes' if inside else 'no'} |")
    lines.extend([
        "",
        "## Changes in the high-demand response",
        "",
        "Each row shows a shift in the policy-minus-zero response, paired by fast seed. "
        "The shared × clock interaction is joint − shared − clock + keyed. "
        "For each policy the six rows add to aligned minus legacy. "
        "The pointwise 90% t intervals describe seed uncertainty in these shifts.",
        "",
        "| Policy | Contrast | Shift in ΔY | 90% CI | Shift in 2ΔW | Shift in ΔI | Shift in ΔR (pp) |",
        "|---|---|---:|---|---:|---:|---:|",
    ])
    for effect in report["response_changes"]:
        ci = effect["ci90"]
        fields = ["Beta" if effect["policy"] == BETA else "Uniform", effect["contrast"],
                  _fmt(effect["sim_dY"]), f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "—",
                  _fmt(effect["sim_d2W"]), _fmt(effect["sim_dI"]), _fmt(effect["sim_dR_pp"], 3)]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "## High-demand random-hold diagnostics",
        "",
        "Pointwise 90% Welch intervals compare independent samples of paired responses. "
        "Wins count fast seeds improving over zero. The waiting columns split 2ΔW "
        "by whether the leg boarded by the horizon. Other deltas are counts per episode "
        "or mean seconds per trip. Repeated full visits may involve the same passengers.",
        "",
        "| Variant | Policy | gap_dY 90% CI | Wins | SD ΔY | Δ2W boarded | Δ2W stranded | Δwaiting at T | Δfull visits | Δtrip | Δhold boardings | Δmissed alightings |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        if row["demand"] != 1.25 or row["policy"] not in (BETA, UNIFORM):
            continue
        zero = high[row["variant"], ZERO]["sim_means"]
        ci = row["gap_dY_ci90"]
        fields = [row["variant"], "Beta" if row["policy"] == BETA else "Uniform",
                  f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "—", str(row["sim_wins"]),
                  _fmt(row["sim_sd_dY"])]
        for key in ("boarded_2W", "stranded_2W", "stranded", "full_visits",
                    "trip", "hold_boardings", "missed_alightings"):
            fields.append(_fmt(row["sim_means"][key] - zero[key]) if key in zero else "—")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5, help="Number of consecutive seeds from 9921")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fresh", action="store_true", help="Recompute all cached episodes")
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1:
        parser.error("seeds and workers must be positive")
    seeds = list(range(9921, 9921 + args.seeds))
    archive = json.loads(ARCHIVE.read_text())
    episodes = _run(archive, seeds, args.workers, args.fresh)
    report = _report(archive, episodes, seeds)
    markdown = _markdown(report)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    OUTPUT.with_suffix(".md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
