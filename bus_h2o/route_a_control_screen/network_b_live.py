"""Paired live Network B transfer using frozen fast-screen fits and native service."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import ceil
from statistics import mean
from tempfile import TemporaryDirectory

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo
from bus_h2o.route_a_control_screen.run_network_b_screen import make_policy, make_tape


PANELS = ((360, "sigma_75"), (600, "sigma_120"))
SEEDS = (9941, 9942)
TOPOLOGIES = ("coupled", "uncoupled")
ARMS = ("zero", "own_line_h_H", "L0_MPC", "L_MPC")
CHECKS = ("premature_departures", "missed_alightings", "teleports", "warnings")
METRICS = ("Y_core", "W_core", "V_core", "R_core", "Y_background", "bus_hours", "denials_core")


def _visits(result):
    visits = result["log"] + list(result["terminal_log"].values())
    ledger = {(v["bus_id"], v["stop_index"]): v for v in visits}
    if len(ledger) != result["stop_visits"]:
        raise RuntimeError("Duplicate or missing stop visits")
    return ledger


def _premature(ledger):
    return sum(row["departure_time"] < max(
        row["arrival_time"] + 4, row["decision_time"] + ceil(row["hold"]),
        row["last_exchange"] + 3 if row["last_exchange"] is not None else 0)
        for row in ledger.values())


def _passengers(tape, boarded, alighted, denials):
    # Normalize integer and floating-point spellings of the same clock tick.
    return [(p.pid, float(boarded.get(p.pid, -1)), float(alighted.get(p.pid, -1)), denials[p.pid])
            for p in tape.passengers]


def _digest(ledger):
    return sha256(json.dumps(ledger, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _episode(job):
    row, arm, price = job
    seed, h, topology = row["seed"], row["headway_s"], row["topology"]
    tape = make_tape(seed, row["rho"], row["pressure"], row["regime"], topology == "coupled", h)
    cross = arm == "L_MPC"
    if tape.sha256 != row["manifest_sha256"]:
        raise RuntimeError("Transfer manifest differs from the corresponding fast trial")
    fast_sim = FastSimulator(tape, can_use_cross_line=cross)
    fast = fast_sim.run(make_policy(arm, fast_sim.tracker, price))
    if any(fast[key] != row["arms"][arm][key] for key in METRICS):
        raise RuntimeError("Frozen fast scores failed to reproduce before transfer")
    with TemporaryDirectory(prefix="network-b-") as directory:
        # Both controllers plan from independent event streams. Commands are
        # recomputed at each engine's observed decision epochs.
        live = run_sumo(tape, None, directory, can_use_cross_line=cross,
                        policy_factory=lambda tracker: make_policy(arm, tracker, price),
                        include_passenger_ledger=True)
    fp = _passengers(tape, fast_sim.boarded, fast_sim.alighted, fast_sim.denials)
    lp = _passengers(tape, *live.pop("passenger_ledger"))
    fv, lv = _visits(fast), _visits(live)
    if fv.keys() != lv.keys() or _premature(fv):
        raise RuntimeError("Missing live visits or unprotected fast departure")
    mismatches = sorted(key for key in fast.keys() & live.keys()
                        if key not in ("log", "terminal_log") and fast[key] != live[key])
    return dict(seed=seed, headway_s=h, regime=row["regime"], topology=topology,
                arm=arm, price=price, manifest_sha256=tape.sha256, version=live["version"],
                stop_visits=len(lv), passenger_ids_reconciled=live["passenger_ids_reconciled"],
                different_passengers=sum(a != b for a, b in zip(fp, lp)),
                fast_passenger_sha256=_digest(fp), sumo_passenger_sha256=_digest(lp),
                premature_departures=_premature(lv), warnings=live["warnings"],
                missed_alightings=live["missed_alightings"], teleports=live["teleports"],
                different_visits=sum(fv[k] != lv[k] for k in fv),
                different_metrics=mismatches, delta_Y_core=live["Y_core"] - fast["Y_core"],
                fast={k: fast[k] for k in METRICS}, sumo={k: live[k] for k in METRICS})


def _summary(rows):
    checks = {k: sum(r[k] for r in rows) for k in CHECKS}
    stats = dict(episodes=len(rows), stop_visits=sum(r["stop_visits"] for r in rows),
                 passengers=sum(r["passenger_ids_reconciled"] for r in rows),
                 different_passengers=sum(r["different_passengers"] for r in rows),
                 max_abs_delta_Y_core=max(abs(r["delta_Y_core"]) for r in rows),
                 exact_episodes=sum(not (r["different_visits"] or r["different_metrics"]
                                         or r["different_passengers"])
                                    for r in rows), **checks)
    stats["passed"] = stats["exact_episodes"] == len(rows) and not any(checks.values())
    for engine in ("fast", "sumo"):
        scores = {}
        for topology in TOPOLOGIES:
            by_day = {(r["seed"], r["arm"]): r[engine]["Y_core"] for r in rows
                      if r["topology"] == topology}
            y = {a: mean(by_day[s, a] for s in SEEDS) for a in ARMS}
            gains = {a: mean(by_day[s, a] - by_day[s, "L_MPC"] for s in SEEDS)
                     for a in ("L0_MPC", "own_line_h_H")}
            scores[topology] = dict(Y=y, G_live=gains["L0_MPC"], own_minus_live=gains["own_line_h_H"])
        scores["double_difference"] = scores["coupled"]["G_live"] - scores["uncoupled"]["G_live"]
        stats[engine] = scores
    return stats


def live_screen(report, workers):
    """Run the prespecified eight matched manifests and four arms in separate processes."""
    selected = {(r["headway_s"], r["regime"], r["seed"], r["topology"]): r
                for r in report["trials"] if r["rho"] == 0.5 and r["pressure"] == 1.0}
    jobs = []
    for (h, regime), seed, topology, arm in product(PANELS, SEEDS, TOPOLOGIES, ARMS):
        row = selected[h, regime, seed, topology]
        price = report["price_fits"][f"{topology}_{arm}"]["price"] if arm.endswith("_MPC") else 0.
        jobs.append((row, arm, price))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_episode, jobs))
    summary = {str(h): _summary([r for r in rows if r["headway_s"] == h]) for h, _ in PANELS}
    return dict(version="SUMO 1.25.0", rho=0.5, pressure=1.0, seeds=SEEDS, summary=summary,
                passed=all(r["passed"] for r in summary.values()), trials=rows)


def live_markdown(live):
    lines = ["", "## Native SUMO 1.25.0 transfer", "",
             "Seeds 9941 and 9942 use ρ = 0.5 and pressure 1.0. Each engine recomputes "
             "all four policies from its own tracker on the identical hashed manifest. "
             "The controller fits remain frozen. Dedicated parallel through lanes split "
             "the four berths equally between carriers in the captive control, removing "
             "shared merge and parking reinsertion delays. The coupled corridor keeps "
             "one physical berth. Fast admission includes acceleration into a cleared "
             "berth and the second berth’s longitudinal offset on parallel lanes.", "",
             "An initial transfer check found rear-berth timing differences in the two "
             "H = 360 uncoupled zero-hold episodes. Two-bus fixtures isolated the effect. "
             "The results below use a complete rerun with the corrected movement clock "
             "and unchanged policy parameters. This is an implementation parity check "
             "on the specified seeds.", "",
             "The table gives means in seconds per core passenger. The first four columns "
             "of scores use coupled service. G is L0_MPC minus L_MPC, Own gain is "
             "own_line_h_H minus L_MPC and DD subtracts uncoupled G from coupled G.", "",
             "| H | Regime | Engine | zero | own_line_h_H | L0_MPC | L_MPC | G | Own gain | "
             "Uncoupled G | DD |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h, regime in PANELS:
        group = live["summary"][str(h)]
        for engine in ("fast", "sumo"):
            scores = group[engine]
            c = scores["coupled"]
            values = [c["Y"][a] for a in ARMS] + [c["G_live"], c["own_minus_live"],
                      scores["uncoupled"]["G_live"], scores["double_difference"]]
            lines.append(f"| {h} | {regime} | {engine} | " +
                         " | ".join(f"{x:.6f}" for x in values) + " |")
    lines += ["", "Exact agreement requires equality of every common metric, all decision "
              "and terminal records keyed by vehicle and stop, and every passenger’s "
              "boarding time, alighting time and denial count. JSON retains both passenger "
              "ledger digests. The premature count "
              "checks minimum dwell, commanded release and three seconds from last exchange. "
              "SUMO stop and trip XML were reconciled independently with live events.", "",
              "| H | Exact episodes | Visits | Passenger differences | Premature | Missed | Teleports | Warnings | "
              "Max absolute ΔY | Verification |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for h, stats in live["summary"].items():
        counts = " | ".join(str(stats[k]) for k in CHECKS)
        lines.append(f"| {h} | {stats['exact_episodes']}/{stats['episodes']} | {stats['stop_visits']} | "
                     f"{stats['different_passengers']}/{stats['passengers']} | "
                     f"{counts} | {stats['max_abs_delta_Y_core']:.9f} | "
                     f"{'PASS' if stats['passed'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"
