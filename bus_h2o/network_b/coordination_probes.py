"""Replicate with python -m bus_h2o.network_b.coordination_probes OUTPUT_DIRECTORY."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .baselines import POLICIES, analytic_optimal_hold, simple_trunk_mpc, zero_policy
from .fast_sim import FastSimulator, run_fast
from .manifest import NetworkBConfig, build_manifest, require_clean_service
from .sumo_runner import run_sumo


ACTIONS = (0, 15, 30, 45, 60)
SHOCKS = (-90, 90, 150)
CENTER_CASES = ((1.0, 0), (0.6, 90), (1.0, 90), (1.4, 90))
# A local-heavy, unsaturated cell makes a positive analytic action feasible.
# Disable feeder batches for the constant arrival rate mechanism experiment.
MECHANISM = NetworkBConfig(rho=0.5, pressure_multiplier=0.6, transfer_share=0.0)


def _focal_state(manifest):
    affected, = [t for t in manifest.trips if t.delay_s]
    focal = max((t for t in manifest.trips if t.line == "A_EB" and t.depart_time < affected.depart_time),
                key=lambda t: t.depart_time)
    sim = FastSimulator(manifest)
    while True:
        obs = sim.next_decision()
        if obs is None:
            raise RuntimeError("focal bus never reached the pre-merge decision")
        if obs["bus_id"] == focal.bus_id and obs["premerge"]:
            if obs["time"] <= affected.depart_time:
                raise RuntimeError("the approaching bus has not entered yet")
            return sim, obs
        sim.apply_hold(0)


def paired_world_probe():
    """Optimize realized full-core welfare on the grid with a common zero continuation."""
    worlds = {}
    for label, delay in (("early", -90), ("late", 90)):
        manifest = build_manifest(replace(MECHANISM, branch_delay_shock=delay))
        sim, obs = _focal_state(manifest)
        snapshot = sim.clone_state()
        costs = {}
        for hold in ACTIONS:
            sim.restore_state(snapshot)
            sim.apply_hold(hold)
            result = sim.run(zero_policy)
            if result["R_core"] != 1 or result["denials_core"]:
                raise RuntimeError("capacity or censoring confounded the paired experiment")
            costs[hold] = result["Y_core"]
        worlds[label] = dict(observation=obs, analytic=analytic_optimal_hold(obs),
                             best=min(costs, key=costs.get), costs=costs)
    return worlds


def _focal_policy(policy):
    """Keep B and all other stops on zero to isolate A's response to the B shock."""
    def decide(obs):
        return policy(obs) if obs["line"] == "A_EB" and obs["premerge"] else 0.0
    return decide


def double_difference_probe():
    """Separate focal pre-merge attribution from system-wide controller comparisons.

    Cost differences between different algorithms can survive uncoupling.
    The L0 and L arms also run the very same MPC with the sensor off and on.
    """
    panel = {}
    for coupled in (True, False):
        name = "coupled" if coupled else "uncoupled"
        panel[name] = {}
        for delay in SHOCKS:
            cfg = replace(MECHANISM, branch_delay_shock=delay,
                          flexible_share=0.7 if coupled else 0.0, generous_berth=not coupled)
            manifest = build_manifest(cfg)
            scores = {}
            for policy_name, policy in POLICIES.items():
                scores[policy_name] = run_fast(manifest, policy)["Y_core"]
                if policy_name != "zero":
                    scores["focal_" + policy_name] = run_fast(manifest, _focal_policy(policy))["Y_core"]
            for label, cross in (("L0", False), ("L", True)):
                scores[label] = run_fast(manifest, simple_trunk_mpc, can_use_cross_line=cross)["Y_core"]
            panel[name][delay] = scores

    gains = {}
    for label, base, control in (
        ("focal_analytic", "focal_own_line_h_H", "focal_analytic_optimal_hold"),
        ("focal_pacing", "focal_own_line_h_H", "focal_corridor_merge_pacing"),
        ("mpc", "L0", "L"),
        ("analytic", "own_line_h_H", "analytic_optimal_hold"),
        ("pacing", "own_line_h_H", "corridor_merge_pacing"),
    ):
        gain = {key: mean(s[base] - s[control] for s in rows.values()) for key, rows in panel.items()}
        gain["difference"] = gain["coupled"] - gain["uncoupled"]
        gains[label] = gain
    return dict(panel=panel, gains=gains)


def benchmark_pair(manifest, policy_name, directory):
    """Run both engines against one object and retain the native SUMO evidence."""
    policy = POLICIES[policy_name]
    c = manifest.config
    target = Path(directory) / f"p{c.pressure_multiplier}_delay{c.branch_delay_shock:g}" / policy_name
    fast = run_fast(manifest, policy)
    live = run_sumo(manifest, policy, target)
    require_clean_service(live["missed_alightings"], live["teleports"])
    return dict(pressure=c.pressure_multiplier, delay=c.branch_delay_shock, policy=policy_name,
                fast=fast, sumo=live)


def center_benchmark(directory):
    rows = []
    for pressure, delay in CENTER_CASES:
        manifest = build_manifest(NetworkBConfig(pressure_multiplier=pressure, branch_delay_shock=delay))
        for name in POLICIES:
            rows.append(benchmark_pair(manifest, name, directory))
    return rows


def overload_recovery_probe():
    """Hold all trips and pre-tail IDs fixed, reducing only tail demand under zero holding."""
    high = build_manifest(NetworkBConfig(pressure_multiplier=1.4, branch_delay_shock=90))
    low = build_manifest(replace(high.config, pressure_multiplier=0.6))
    prefix = tuple(p for p in high.passengers if p.cohort_tag != "tail")
    relief = tuple(replace(p, pid="relief_" + p.pid) for p in low.passengers if p.cohort_tag == "tail")
    cases = {"sustained": high, "recovery": replace(high, passengers=prefix + relief)}
    results = {}
    for name, manifest in cases.items():
        sim = FastSimulator(manifest)
        metrics = sim.run(zero_policy)
        waiting = [sum(p.depart_time < t <= sim.boarded.get(p.pid, manifest.config.horizon_s)
                       for p in manifest.passengers) for t in (1800, 5400, 9000, 12600, 14400)]
        results[name] = dict(waiting=waiting, Y=metrics["Y_core"], R=metrics["R_core"],
                             extra_600s=1200 * metrics["waiting_core"] / metrics["N_core"])
    return results


def write_report(rows, worlds, comparison, recovery, path):
    """Write an English Markdown summary without adding simulation files to the package."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    early = {"sumo": 0, "fast": 0}
    for row in rows:
        for engine in early:
            result = row[engine]
            require_clean_service(result["missed_alightings"], result["teleports"])
            visits = result["log"] + list(result["terminal_log"].values())
            if len(visits) != result["stop_visits"]:
                raise RuntimeError("incomplete visit ledger")
            early[engine] += sum(v["last_exchange"] is not None and
                                 v["departure_time"] < v["last_exchange"] + 3 for v in visits)
    focal = worlds["early"]["observation"]
    lines = [
        "# Network B center verification", "",
        "SUMO and netconvert 1.25.0. Seed 42, headway 360 s, 180 s stagger, "
        "through/local ratio 2, 50 seats, 500 m spacing, signals off. "
        "The delay affects one eastbound B trip. Transfers arrive in timed feeder batches "
        "at the second trunk platform. Only corridor travel is scored.", "",
        "Core entries are in [1800, 9000) s. Periodic service continues to 12600 s. "
        "Waiting and riding accrue through 14400 s, even for unfinished journeys. "
        "Y = 2W + V in seconds per passenger. R is the completed fraction. "
        "The 1.4 case has 56 nominal riders per 50 seats and measures finite overload.", "",
        "Controllers forecast rates and dwell at nominal pressure 1.0 with no hourly override "
        "or pulse. Scheduled launches and observed progress determine predicted gaps.", "",
        "| Pressure | Shock (s) | Rule | SUMO Y | Fast Y | SUMO W | SUMO V | R | Denials | "
        "Peak buses | Bus hours | Background Y | Combined Y |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        s, f = row["sumo"], row["fast"]
        lines.append(f"| {row['pressure']} | {row['delay']:+} | {row['policy']} | "
                     f"{s['Y_core']:.6f} | {f['Y_core']:.6f} | {s['W_core']:.6f} | "
                     f"{s['V_core']:.6f} | {s['R_core']:.4f} | {s['denials_core']} | "
                     f"{s['peak_active_vehicles']} | {s['bus_hours']:.4f} | "
                     f"{s['Y_background']:.6f} | {s['Y_combined']:.6f} |")

    lines.extend(["", "## Live evidence", "",
                  "| Pressure | Shock (s) | Reconciled per run | Core complete | Manifest SHA-256 |",
                  "|---:|---:|---:|---:|---|"])
    for row in rows:
        if row["policy"] == "zero":
            s = row["sumo"]
            lines.append(f"| {row['pressure']} | {row['delay']:+} | "
                         f"{s['passenger_ids_reconciled']}/{s['N_combined']} | "
                         f"{s['completed_core']}/{s['N_core']} | `{s['manifest_sha256']}` |")
    live = [row["sumo"] for row in rows]
    lines.extend([
        "", f"Across {len(live)} live runs, SUMO recorded {sum(s['stop_visits'] for s in live)} "
        f"stop visits, {sum(s['missed_alightings'] for s in live)} missed alightings, "
        f"{sum(s['teleports'] for s in live)} teleports and {sum(s['warnings'] for s in live)} "
        "warning log lines. ID and completion counts above use zero holding.", "",
        "Counting terminal visits and late boardings, departures before the final exchange "
        f"tick plus 3 s totaled {early['sumo']} in SUMO and {early['fast']} in the fast simulator.", "",
        "## Finite overload and recovery", "",
        "Fast zero holding with the +90 s delay. Recovery changes only the tail arrival "
        "pressure at 9000 s. Queue sizes count all entries still waiting just before each "
        "timestamp. The last column adds 600 s of accounting after service has drained.", "",
        "| Tail pressure | 1800 | 5400 | 9000 | 12600 | 14400 | Core Y | Core R | Extra Y |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, tail in (("sustained", 1.4), ("recovery", 0.6)):
        r = recovery[label]
        queues = " | ".join(map(str, r["waiting"]))
        lines.append(f"| {tail} | {queues} | {r['Y']:.6f} | {r['R']:.4f} | {r['extra_600s']:.6f} |")
    lines.extend([
        "", "## Fast coordination probes", "",
        "Pressure 0.6 and through/local ratio 0.5 give a positive interior solution "
        "without saturation. Feeder batches are off to keep arrivals regular. "
        f"The focal A bus has a {focal['forward_headway']:.0f} s forward gap, a predicted "
        f"{focal['backward_headway']:.0f} s backward gap and {focal['onboard']} riders. "
        "Each fork rolls forward with zero further holds.", "",
        "| B arrival | Predicted gap (s) | Analytic (s) | Best (s) | "
        "Y at 0 | Y at 15 | Y at 30 | Y at 45 | Y at 60 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, world in worlds.items():
        scores = " | ".join(f"{world['costs'][a]:.6f}" for a in ACTIONS)
        lines.append(f"| {label} | {world['observation']['g_plus']:.0f} | "
                     f"{world['analytic']:.6f} | {world['best']} | {scores} |")
    lines.extend([
        "", "Gains are baseline minus controller Y, averaged equally over −90, +90 and +150 s. "
        "The coupled cell has 70% flexible riders and one berth. The negative control "
        "has captive riders and four berths. The fast control keeps free travel times fixed. "
        "Focal rules control A eastbound at pre-merge throughout the episode. "
        "System-wide rules act on both lines. The MPC comparison masks only live cross-line inputs.", "",
        "| Comparison | Coupled | Uncoupled | Double difference |",
        "|---|---:|---:|---:|",
    ])
    for key, label in (("focal_analytic", "Focal own minus analytic"),
                       ("focal_pacing", "Focal own minus pacing"),
                       ("mpc", "System-wide MPC L0 minus L"),
                       ("analytic", "System-wide own minus analytic"),
                       ("pacing", "System-wide own minus pacing")):
        gain = comparison["gains"][key]
        lines.append(f"| {label} | {gain['coupled']:.6f} | {gain['uncoupled']:.6f} | "
                     f"{gain['difference']:.6f} |")
    lines.extend(["", "At pressure 0.6 the nominal forecast overestimates service times on the approach. "
                  "The own-line rule can therefore command positive holds even without coupling. "
                  "Only the matched MPC contrast directly isolates the value of live inputs. "
                  "These deterministic checks do not establish policy superiority or statistical equivalence."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    output = parser.parse_args().output_directory
    report = write_report(center_benchmark(output), paired_world_probe(), double_difference_probe(),
                          overload_recovery_probe(),
                          output / "diagnostics" / "network_b_center_verification.md")
    print(report.read_text(encoding="utf-8"))
