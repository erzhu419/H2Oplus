import csv
import json
from pathlib import Path

batch2 = Path("workflow/03_diagnosis/batch_002_service-v2-continuation-netb")
b9101_sumo = json.loads((batch2 / "b9101_live_sumo_waves_summary.json").read_bytes())
b9101_fast = json.loads(Path("bus_h2o/route_a_control_screen/diagnostics/changsha_b9101_fast_counterpart.json").read_bytes())
b9102_sumo = json.loads((batch2 / "b9102_live_sumo_waves_summary.json").read_bytes())

legacy = {}
with Path("workflow/03_diagnosis/batch_001_stage0-pilot1a-pilot1b/pilot_1a_results_b9101/summary.csv").open() as f:
    for r in csv.DictReader(f):
        if int(r["time_seconds"]) == 24000:
            legacy[(float(r["demand"]), r["arm"])] = r

arm_map = {"A0_zero": "A0", "A1_h_H": "A1", "A2_causal_h_H_60": "A2", "A3_fixed_table_F_h_H": "F_closed"}
fast_idx = {}
for cell in b9101_fast["cells"]:
    for ep in cell["episodes"]:
        fast_idx[(cell["mode"], float(cell["demand"]), ep["arm"])] = ep

print("=== 1. P0-S2-02 SAME-BLOCK FAST vs LIVE SUMO 1.25.0 (block 9101, service_v2) ===")
for wave, mode, snap in [
    ("wave1_dservice_b9101", "finite", "24000"),
    ("wave2_continuation_b9101", "continued", "28800"),
]:
    print(f"\n-- {wave} ({mode}, t={snap}) --")
    for key, ep_s in sorted(b9101_sumo[wave]["episodes"].items()):
        parts = key.split("_", 2)
        dem = float(parts[1][1:])
        arm_full = parts[2]
        arm_short = arm_map[arm_full]
        s = ep_s[snap]
        f = fast_idx[(mode, dem, arm_short)]
        fc = f["cohorts"]["core"]
        fb = f["cohorts"]["background"]
        dy = f["cohorts"]["core"]["Y"] - s["core_Y"]
        dr = 100.0 * (fc["R_phys_final"] - s["core_R"])
        d_hrs = f["bus_hours"] - s["fleet_metrics"]["bus_hours"]
        bg_s = s["bg_Y"]
        bg_f = fb["Y"]
        bg_str = f"bg_SUMO={bg_s:8.2f} bg_Fast={bg_f:8.2f} d_bg={bg_f-bg_s:+7.2f}" if bg_s is not None else ""
        print(
            f"d={dem:.2f} {arm_short:8s} | SUMO_Y={s['core_Y']:8.3f} Fast_Y={fc['Y']:8.3f} (Fast-SUMO={dy:+8.3f}) "
            f"| SUMO_R={100*s['core_R']:6.3f}% Fast_R={100*fc['R_phys_final']:6.3f}% ({dr:+6.3f}pp) "
            f"| hrs_S={s['fleet_metrics']['bus_hours']:6.2f} hrs_F={f['bus_hours']:6.2f} ({d_hrs:+5.2f}) {bg_str}"
        )

print("\n=== 2. PAIRED CONTRAST TRANSFER ERROR (Fast delta - SUMO delta, block 9101) ===")
for wave, mode, snap in [
    ("wave1_dservice_b9101", "finite", "24000"),
    ("wave2_continuation_b9101", "continued", "28800"),
]:
    print(f"\n-- {wave} ({mode}, t={snap}) --")
    for pkey, mp in sorted(b9101_sumo[wave]["matched_core_pairs"].items()):
        if f"_t{snap}_" not in pkey:
            continue
        left, right = pkey.split("__vs__")
        dem = float(left.split("_")[1][1:])
        a1 = arm_map[left.split(f"_t{snap}_")[1]]
        a2 = arm_map[right]
        f1 = fast_idx[(mode, dem, a1)]["cohorts"]["core"]
        f2 = fast_idx[(mode, dem, a2)]["cohorts"]["core"]
        s_dy = mp["delta_welfare_seconds_per_passenger"]
        f_dy = f2["Y"] - f1["Y"]
        s_dr = mp["delta_completion_pp"]
        f_dr = 100.0 * (f2["R_phys_final"] - f1["R_phys_final"])
        print(
            f"d={dem:.2f} {a2:8s}-{a1:8s} | SUMO_dY={s_dy:+8.3f} Fast_dY={f_dy:+8.3f} err={f_dy-s_dy:+7.3f} "
            f"| SUMO_dR={s_dr:+6.3f}pp Fast_dR={f_dr:+6.3f}pp"
        )

print("\n=== 3. BLOCK 9102 LIVE SUMO 1.25.0 SUMMARY ===")
for wave, snap in [
    ("wave1b_dservice_b9102", "24000"),
    ("wave2b_continuation_b9102", "28800"),
]:
    print(f"\n-- {wave} (t={snap}) --")
    for key, ep_s in sorted(b9102_sumo[wave]["episodes"].items()):
        s = ep_s[snap]
        bg_s = f"bg_Y={s['bg_Y']:8.3f} bg_R={100*s['bg_R']:6.3f}%" if s["bg_Y"] is not None else ""
        print(
            f"{key:36s} core_Y={s['core_Y']:8.3f} W={s['core_W']:7.3f} V={s['core_V']:8.3f} "
            f"R={100*s['core_R']:6.3f}% miss={s['missed_alighting_events']} "
            f"trips={s['completed_trip_count']}/{s['departed_trip_count']} "
            f"K={s['fleet_metrics'].get('min_fleet_lower_bound', s['fleet_metrics']['peak_active_vehicles'])} "
            f"hrs={s['fleet_metrics']['bus_hours']:.2f} {bg_s}"
        )
    for pkey, mp in sorted(b9102_sumo[wave]["matched_core_pairs"].items()):
        if f"_t{snap}_" in pkey:
            print(f"  PAIR {pkey}: dY={mp['delta_welfare_seconds_per_passenger']:+8.3f} dR={mp['delta_completion_pp']:+6.3f}pp")
