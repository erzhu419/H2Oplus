#!/usr/bin/env python3
"""Read-only checks on H2Oplus 86e723fc. Python 3.8+, standard library.
From the repository root pass no arguments. Alternatively use
python Route_A_Batch001_Probes.py /path/to/csv_folder [--fast pilot_1a_fast_summary.json --fidelity pilot_1b_fidelity_report.json]
JSON inputs are optional. Does not download files, mutate data or run simulations.
"""
import argparse
import csv
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import mean

BASE = Path("workflow/03_diagnosis/batch_001_stage0-pilot1a-pilot1b/pilot_1a_results_b9101")
DIAG = Path("bus_h2o/route_a_sim/diagnostics")
Y = "welfare_seconds_per_passenger"
A = ["A0_zero","A1_h_H","A2_causal_h_H_60","A3_fixed_table_F_h_H","A4_depot_p150_h_H",
     "A5_depot_p150_causal_h_H_60","A2_early_only","A2_final_only","A6_schedule_earliness"]
D = [1.,1.25]
GROUPS = ["both_complete","newly_complete","newly_incomplete","neither_complete"]

def check(x, context):
    if not x:
        raise ValueError(context)

def eq(x, y, context):
    check(isclose(x,y,rel_tol=0,abs_tol=1e-7),(context,x,y))

def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            yield {k:v if k in ("arm","reference","candidate") else float(v) for k,v in row.items()}

def bounds(r):
    m,u,c = (r[k] for k in ("distinct_missed_alighting_passengers","unfinished_count","completed_count"))
    return max(0,m-u), min(m,c)

def interact(y):
    return y[5]-y[4]-y[2]+y[1]

def cross_tabulate(left,right):
    def as_sets(r):
        universe,complete,missed,cost=(set(r["departed_ids"]),set(r["completed_ids"]),
            set(r["missed_alightings_by_id"]),r["passenger_seconds_by_id"])
        check(complete<=universe and missed<=universe and set(cost)==universe,"ID domains")
        check(len(universe)==r["departed_count"]==len(r["departed_ids"]),"departures")
        check(len(complete)==r["completed_count"]==len(r["completed_ids"]),"completions")
        check(len(missed)==r["distinct_missed_alighting_passengers"],"missed count")
        eq(sum(cost.values()),r[Y]*len(universe),"cost by ID")
        return universe,complete,missed,cost
    n,c1,m1,v1=as_sets(left)
    n2,c2,m2,v2=as_sets(right)
    check(n==n2,"different ID universes")
    print("  Flagged AND engine complete A1,A2",len(m1&c1),len(m2&c2))
    print("  No-flag diagnostic A2-A1 pp",100*(len(c2-m2)-len(c1-m1))/len(n))
    print("  C1 C2 M1 M2 (1 = yes) -> count and contribution to A2-A1 cost, s per full-cohort passenger")
    cells={}
    for i in n:
        group=tuple(int(i in population) for population in (c1,c2,m1,m2))
        count,total=cells.get(group,(0,0))
        cells[group]=(count+1,total+v2[i]-v1[i])
    eq(sum(v for _,v in cells.values())/len(n),right[Y]-left[Y],"joint partition")
    for k,(count,value) in sorted(cells.items()):
        print(" ",k,count,round(value/len(n),6))
    return cells

def audit_episodes(folder,d,s):
    snapshots=[]
    for i in (1,2):
        path=folder/f"9101_d{d:.2f}_{A[i]}.json"
        record=json.loads(path.read_text(encoding="utf-8"))
        check((record["block"],record["demand"],record["arm"])==(9101,d,A[i]),path)
        snap=record["snapshots"]["24000"]
        for field in [Y,"departed_count","completed_count","distinct_missed_alighting_passengers"]:
            eq(snap[field],s[d,24000,i][field],(d,i,field))
        snapshots.append(snap)
    cross_tabulate(*snapshots)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?",default=BASE)
    p.add_argument("--fast", type=Path)
    p.add_argument("--fidelity", type=Path)
    p.add_argument("--episodes", type=Path,help="Optional directory containing both A1 and A2 episode JSONs for both demands")
    a = p.parse_args()
    s, pairs = {}, {}
    statuses = "completed waiting_at_stop onboard_bus transfer_walking not_yet_departed other_active".split()
    for r in read(a.folder/"summary.csv"):
        d,t,i = key = r["demand"], r["time_seconds"], A.index(r["arm"])
        check(key not in s and r["block"]==9101 and d in D and t in (24000,27000),key)
        n = r["departed_count"]
        check(n == r["registered_count"] == {1:15079,1.25:18741}[d],key)
        check(r["departed_trip_count"]==r["completed_trip_count"]==389,key)
        check(r["completed"]==r["completed_count"]==n-r["unfinished_count"],key)
        check(sum(r[k] for k in statuses)==n,key)
        check(0<=r["distinct_missed_alighting_passengers"]<=min(n,r["missed_alighting_events"]),key)
        eq(r["completion_rate"],r["completed"]/n,key)
        for z in ("wait","in_vehicle"):
            eq(r[f"{z}_seconds_per_passenger"]*n,r[f"accrued_{z}_seconds"],key)
        eq(r[Y]*n,2*r["accrued_wait_seconds"]+r["accrued_in_vehicle_seconds"],key)
        s[key]=r
    check(len(s)==36,len(s))
    for r in read(a.folder/"matched_pairs.csv"):
        d,t = r["demand"],r["time_seconds"]
        i,j = A.index(r["reference"]),A.index(r["candidate"])
        x,y = s[d,t,i],s[d,t,j]
        key = d,t,*sorted([i,j])
        check(i!=j and key not in pairs and r["block"]==9101,key)
        n = r["departed_count"]
        check(n==x["departed_count"]==sum(r[g] for g in GROUPS),key)
        check(r["both_complete"]+r["newly_incomplete"]==x["completed_count"],key)
        check(r["both_complete"]+r["newly_complete"]==y["completed_count"],key)
        eq(r["delta_completion_pp"],100*(r["newly_complete"]-r["newly_incomplete"])/n,key)
        eq(r["delta_welfare_seconds_per_passenger"],y[Y]-x[Y],key)
        v = [r[g+"_delta_seconds_per_passenger"] for g in GROUPS]
        eq(sum(v),y[Y]-x[Y],key)
        for u in v:
            eq(u*n,round(u*n),key)
        pairs[key]=r
    check(len(pairs)==144,len(pairs))
    for (d,t,i),x in s.items():
        if t!=24000:
            continue
        z=s[d,27000,i]
        check(all(x[k]==z[k] for k in statuses+["bus_hours","peak_active_vehicles","accrued_in_vehicle_seconds"]),(d,i))
        eq(z[Y]-x[Y],6000*x["waiting_at_stop"]/x["departed_count"],(d,i))
    print("PASS 36 snapshots, 144 pair rows, 18 waiting-only horizon increments (aggregate identities).")
    print("other_active range",min(r["other_active"] for r in s.values()),max(r["other_active"] for r in s.values()))
    for d in D:
        rows=[s[d,24000,i] for i in range(9)]
        n=rows[0]["departed_count"]
        yy=[r[Y] for r in rows]
        print(f"\nDemand {d}   SUMO interaction in cost {interact(yy):+.3f} s/pax")
        for i in (0,1,2):
            print("  engine-completed & flagged",A[i],bounds(rows[i]))
        m1,M1=bounds(rows[1])
        m2,M2=bounds(rows[2])
        dc=rows[2]["completed"]-rows[1]["completed"]
        print(f"  A2-A1 no-flag completion diagnostic [{100*(dc-M2+m1)/n:.3f},{100*(dc-m2+M1)/n:.3f}] pp")
        for i,j in [(1,2),(1,4),(4,5),(2,5)]:
            x,y=rows[i],rows[j]
            dy=y[Y]-x[Y]
            print(f"  A{j}-A{i} cost {dy:+.3f}, completion {100*(y['completion_rate']-x['completion_rate']):+.4f} pp,"
                  f" active h {y['bus_hours']-x['bus_hours']:+.4f}, peak {y['peak_active_vehicles']-x['peak_active_vehicles']:+.0f},"
                  f" saved generalized passenger-hours {-dy*n/3600:+.3f}")
        pair=pairs[d,24000,2,5]
        print("  Group contributions",pair["candidate"],"minus",pair["reference"],
              [(g,int(pair[g]),round(pair[g+"_delta_seconds_per_passenger"],3)) for g in GROUPS])
        if a.episodes:
            audit_episodes(a.episodes,d,s)
    fast=a.fast or DIAG/"pilot_1a_fast_summary.json"
    if a.fast or fast.is_file():
        data=json.loads(fast.read_text(encoding="utf-8"))
        episodes=data["episodes"]
        seeds=data["simulator_seeds"]
        check(len(episodes)==80 and len(seeds)==5 and data["route_a_aligned"] and data["horizon_seconds"]==24000,"fast config")
        for d in D:
            y=[s[d,24000,i][Y] for i in range(8)]
            each=[]
            for seed in seeds:
                rows=[r for r in episodes if r["demand"]==d and r["seed"]==seed]
                check(len(rows)==8 and {r["arm"] for r in rows}==set(A[:8]),(seed,d))
                check(len({(r["cohort_sha256"],r["N_dep"]) for r in rows})==1,(seed,d))
                each.append([next(r["Y"] for r in rows if r["arm"]==name) for name in A[:8]])
            f=list(map(mean,zip(*each)))
            rev=[(A[i],A[j]) for i,j in combinations(range(8),2) if (f[i]-f[j])*(y[i]-y[j])<0]
            print(f"\n{d} reversed pairs {rev}, fast interaction {interact(f):+.3f}, SUMO {interact(y):+.3f}")
            print(f"  A3-early fast {f[3]-f[6]:+.3f}, SUMO {y[3]-y[6]:+.3f}")
            print("  Per-seed fast A3-early", [round(v[3]-v[6],3) for v in each])
            print("  Per-seed fast interaction", [round(interact(v),3) for v in each])
            print("  Fast minus SUMO A2-A1 effect",round(f[2]-f[1]-y[2]+y[1],3))
    fid=a.fidelity or DIAG/"pilot_1b_fidelity_report.json"
    if a.fidelity or fid.is_file():
        data=json.loads(fid.read_text(encoding="utf-8"))
        for k in ["legacy","aligned"]:
            rr=[r for r in data["rows"] if r["variant"]==k and r["policy"]!="zero" and r.get("sumo_dY") is not None]
            check(len(rr)==5,(k,len(rr)))
            print(k,"reversed signs",sum(r["sim_dY"]*r["sumo_dY"]<0 for r in rr),
                  "within 5 s",sum(abs(r["gap_dY"])<=5 for r in rr),
                  "both 90% CIs within margins",sum(max(map(abs,r["gap_dY_ci90"]))<=5 and
                  max(map(abs,r["gap_dR_pp_ci90"]))<=.05 for r in rr))
            if k=="aligned":
                print("  gaps (s/pax)",[(r["demand"],r["policy"],round(r["gap_dY"],3)) for r in rr])
    # Illustrative arithmetic only. Rounded Section 4C values, unavailable as raw episodes.
    print("\nReported equal-weight +/-600 pulse illustration. Negative is better.")
    for d,rule,table in [(1,[-63.6,-128.0],[-78.6,-93.1]),(1.25,[-94.1,-154.1],[-114.6,-174.6])]:
        print(d,"A2 minus F per shock",[round(x-y,2) for x,y in zip(rule,table)],
              "oracle gain over best fixed of two policies",round(min(mean(rule),mean(table))-mean(map(min,rule,table)),3))

if __name__=="__main__":
    main()

