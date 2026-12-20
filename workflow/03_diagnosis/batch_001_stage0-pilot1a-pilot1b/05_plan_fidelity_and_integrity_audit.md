# Batch 001 Plan-Fidelity, Integrity & Mechanism Falsification Dossier (Stage 0 + Pilot 1A + Pilot 1B + Clean 210-Ep Offline Sidecar)

**Branch**: `feat/route-a-overhaul`  
**Audited Code Commits**: `47f824b9` (Stage 0 + Pilot 1A) -> `8fdd074b` (Pilot 1B fast-sim alignment) -> `90f4bb62` (Tier-L P0-01/P1-01..03 fixes + SUMO missed-alighting instrumentation; Tier-L read-only Codex verdict **`PASS_FOR_PILOT_1A (P0=0)`**) -> `771b6cf1` (Clean 210-ep causal offline sidecar + 80-ep fast-sim Pilot 1A counterpart)  
**Target Review**: Tier-W Milestone Check (`H2Oplus-code-gpt`, `6.3 Astra Pro` max) before finalizing Pilot 1A expansion (`blocks 9102–9103`, shocks, operational continuation) and launching Pilot 1C (`Architecture A` + `Rolling-Horizon MPC`).

---

## 1. Executive Summary & Major Scientific Catch

All Stage 0 P0 fixes, Pilot 1B simulator alignments, the 210-episode clean causal offline sidecar, and the **18-episode live SUMO 1.25.0 Pilot 1A batch** (`block 9101` / demand seed `9201`, `d ∈ {1.00, 1.25}`, 9 arms, 27,000 s horizon with exact 24,000 s and 27,000 s snapshots) completed cleanly with **100% passenger-ID and 389-trip reconciliation**.

Two **major scientific discoveries** emerged from our post-run forensic audit — one **solves the simulator sign-reversal mystery**, and the second **exposes a critical confound in both our open-loop `A3` table and the historical `v19/v20` `I_b=0` 60-s rule**:

1. **Pilot 1B Physical Discovery (SUMO Serial Alighting Door Clock — Solved 5/5 Sign Reversals!)**:
   - In `SUMO_ruiguang`, mandatory dwell is computed as `d_base = 4 + max(1.5*n_alight, 2.5*n_board)` (assuming parallel doors), whereas SUMO internally executes boarding followed by alighting **serially** on a single `2.5 s/pax` door clock.
   - Live SUMO 1.25.0 Pilot 1A instrumentation directly measured **`683` missed alightings (678 distinct pax) at `1.00×`** and **`1,260` missed alightings (1,253 distinct pax) at `1.25×`** under `A0_zero`!
   - Adding serial alighting competition to `bus_h2o/sim_core/` (`route_a_aligned=True`) shifted `1.25×` Random Beta by **`-124.30 s/pax`** (`+63.65 -> -60.65`, `-52.81` with decision-time neighbors vs SUMO `-28.98`), eliminated **all 5/5 sign flips** vs SUMO, slashed `1.25×` Random Uniform error from `+97.65 s` to **`-3.85 s`**, matched `1.00×` Gain-0.50 within **`+2.16 s`**, and reproduced the **exact Pilot 1A arm ranking** (`A5 < A2 < A2_early < A3 < A4 < A1 < A0`).
   - Crucially, in real SUMO, `A2_causal_h_H_60` vs `A1_h_H` barely moves missed alightings (`637 vs 608` at `1.00×`; `1,176 vs 1,215` at `1.25×`), proving that `A2`'s welfare gain is **NOT** a missed-alighting artifact.

2. **Pilot 1A Self-Audit Catch (`F_open` Over-Holding Bug vs `F_closed` & Full Depot-Shift Curve — Falsification of `A2` as "Live Adaptive Control"!)**:
   - In the initial 18-episode SUMO batch, `A2_causal_h_H_60` beat `A1_h_H` by **`-62.03 s/pax` (`+0.471 pp`) at `1.00×`** and **`-152.76 s/pax` (`+0.816 pp`) at `1.25×`**, and beat our initial open-loop `A3_fixed_table_F_h_H` by `-43.51 s` (`1.00×`) and `-41.88 s` (`1.25×`) — including `-9.7 s` (`1.00×`) and `-55.2 s` (`1.25×`) strictly inside the **100%-completed interior departure cohort `[3600, 10800)`** (`U: 0 -> 0` at `1.00×`, `U: 8 -> 5` at `1.25×`)!
   - **HOWEVER**, our forensic audit of the 18 SUMO `decision_log` files caught a major flaw in our initial `A3` artifact (`fixed_table_F_v1.json`): because `fit_schedule()` replayed the **unheld** deterministic timetable without hold propagation, `F_open` assigned `60 s` to **`2,222` trip×stop cells** (`2,340–2,350` activations, mean hold `11.37 s`, `TripH_max = 1,020 s`, `peak_veh = 92–94`, `bus_hours = 319–322`, `+36 to +49 s` excess onboard delay `V`) — **2× the holding** of real `A2` (`1,156 / 1,038` rule overrides, mean hold `6.28 / 5.66 s`, `peak_veh = 81–82`, `bus_hours = 298`)!
   - Furthermore, **`99.7%` (`1,035 / 1,038`) of SUMO `1.25×` `A2` rule activations are a strict subset of SUMO `1.00×` `A2` activations** (`Jaccard = 0.893`).
   - Testing a **properly closed-loop-fitted static table `F_closed`** (fitted via majority vote on 5 independent nominal training seeds in the aligned fast simulator: `1,186` cells, zero live state!) PLUS a **pure depot-shift sweep (`+150, +240, +300, +450, +600 s`)** and **`±600 s` demand-pulse shocks** immediately revealed:
     - **`F_closed` reproduces 96.3%–100%+ of `A2`'s gain** with ZERO live state: at `1.00×` (`+3.90 s` vs `A2`, identical `R_cmp`); at `1.25×` (`-0.52 s` on 3 seeds; **`-13.7 s` nominal, `-20.5 s` at `-600 s` early pulse, `-20.5 s` at `+600 s` late pulse** vs `A2`!).
     - **Pure depot shifting (`depot_450` / `depot_600` + `h_H`, mean hold `1.2–1.4 s`, ZERO 60-s rule!)** beats `A2` at `0.75×` (`-12.7 s`, `+0.27 pp`) and `1.25×` (`-25.5 s`, `+1.06 pp`), **BUT creates a sharp interior-vs-late trade-off**: uniform `depot_600` **HURTS** the interior `[3600, 10800)` cohort (`+46.0 s` at `1.00×`, `+22.4 s` at `1.25×`, and **`+135.6 s`** under `-600 s` early pulse!) while rescuing `[14400, 18000)` late arrivals (`-340 to -417 s`) by pushing late trips past `18,000 s`.
     - **By contrast, `A2` and `F_closed` IMPROVE BOTH the interior `[3600, 10800)` cohort (`-9.7 to -55.2 s`) AND `[10800, 14400)` (`-74 to -281 s`) AND `[14400, 18000)` (`-125 to -241 s`)**, partly via line-heterogeneous timing (`7S/7X: +97–114 s` vs `102/122/406/705: +150–255 s`) and `+18 bus-hours` (`+4` peak vehicles) of corridor spacing.
   - **Implication**: The historical `v19/v20` `I_b=0` 60-s rule is **falsified as a live-adaptive control mechanism** (`F_closed` matches or beats it without live sensing). However, this does **NOT** yet bound the value of **true state-aware dynamic control** (queue/load/shared-stop/pulse-shock adaptive `MPC` or `Architecture A RL`), because `A2` never used queue length, downstream crowding, shared-trunk coordination, or real-time demand-innovation signals — and NO static `depot_+Δ` or `F_closed` can simultaneously handle unannounced `±600 s` demand pulses or localized traffic disruptions without hurting interior cohorts!

---

## 2. Itemized Plan-vs-Implementation Fidelity Matrix

| ROADMAP / Review Requirement | Status | Concrete Evidence & Exact Scope |
|---|---|---|
| Stage 0: Zero look-ahead causal arrival-rate prior (`1201–1210` nominal only) | **EXACT** | `bus_h2o/route_a/causal_prior.py`, frozen `causal_arrival_rate_prior_v1.json` (SHA-256 `819ab327...`), 2,295 bins / 387 explicit zeros; verified byte-for-byte reproducible & zero future-prefix dependence on live `libsumo 1.25.0`. |
| Stage 0: Uncompressed raw $b(x) = h_H(x)$ before ratio clipping | **EXACT** | `baseline_contract.py:compute_uncompressed_h_H`, `mdp_contract_v7.py` (`route_a_strict=True`), tested on clipped-ratio `(5,5)` collision pair returning exact `60.0` vs `0.0`. |
| Stage 0: Fail-closed TraCI actuation/sensors, 1-tick duration compensation, canonical integer tie-order, fixed 24k operating clock | **EXACT** | `rl_bridge.py` + `baseline_contract.py`; 15/15 Stage 0 pytest fixtures + 20/20 legacy tests + Tier-L Codex audit **`PASS_FOR_PILOT_1A (P0=0)`** (`tier_l_recheck_report.md`). Across 253,400 live SUMO Pilot 1A decisions: **0 real under-holds** (only 3 benign `< 0.0003 s` float-vs-integer tick roundings). |
| Stage 0: Exact `N_dep` accounting, 100% ID reconciliation, 24k/27k dual snapshots, 389-trip launch/completion checks, missed-alighting & fleet instrumentation | **EXACT** | All 18 live SUMO episodes reconciled 100% (`N_dep = 15,079` @ `1.00×`, `18,741` @ `1.25×`; 389/389 trips launched & completed; exact integer matched-pair sums across all 144 pair rows). Spot-checked real trace in `sample_sumo_decision_trace.jsonl`. |
| Pilot 1A: First 12-ep SUMO batch (`1 block × {1.00, 1.25} × 6 core arms`) + early/final decomposition + `A6_schedule_earliness` | **EXACT (expanded to 18 eps)** | Ran all 9 arms × 2 demands on fresh block `9101` (demand seed `9201`) in pinned SUMO `1.25.0` on `jtl110gpu2` (`t236019`, 20.5 min wall-clock). |
| Pilot 1A: Same-actuator static `A3_fixed_table_F_h_H` | **MODIFIED_OR_COMPROMISED (Caught & Diagnosed)** | Initial `fixed_table_F_v1.json` used open-loop `fit_schedule()` (`2,222` cells, `2×` over-holding vs `A2`). `fixed_table.py:fit_from_logs()` already exists; closed-loop `F_closed` (`1,186` cells) tested in aligned fast sim and MUST replace `F_open` in SUMO before expanding to blocks `9102–9103`. |
| Pilot 1A: 3-block × 3-demand (54-ep) expansion, train-fit `s*`, `±600 s` pulse/traffic shocks, operational continuation (common tail service) | **DROPPED_OR_DEFERRED (Gated on this Tier-W Review)** | Deferred pending `6.3 Astra Pro` judgment on `F_closed`, larger depot shifts (`+300/+450 s`), and operational-continuation tail service design so we do not waste compute on an obsolete `A3` arm. |
| Pilot 1B: Fast-simulator alignment (keyed RNG, shared-stop first-feasible boarding, open-door boarding clock, serial alighting clock, decision-time neighbors, zero `demand_scale` leak, `N_dep` denominator) | **EXACT** | `bus_h2o/sim_core/{sim,bus,station}.py`, `all_lines_sim_env.py` (`route_a_aligned=False` default preserved); 44/44 new tests + 54/54 sim tests + 35/35 legacy episodes exact `0.0` diff; 315-ep fidelity audit + 80-ep fast-sim Pilot 1A counterpart. Note: all 5/5 sign flips eliminated, but formal `±5 s` / `±0.05 pp` equivalence intervals remain unresolved (signal phases/berth conflicts remain approximate). |
| Offline Dataset Policy (User Option 1): Quarantine 30 `myopic-welfare` episodes & rebuild causal features + raw `b_x` on 210 clean episodes | **EXACT** | `bus_h2o/route_a/causal_offline_data.py` + 8/8 pytest; reproducible 45.6 MiB sidecar (SHA-256 `3b4a85cc...`, 2,874,121 transitions, 210/210 exact accounting, labeled SUMO `1.27.1` mixed-runtime warm-start sensitivity). |

---

## 3. Verified Live SUMO 1.25.0 Pilot 1A Results (`block 9101`, Demand Seed `9201`)

### 3A. Primary Ledger, Fleet Resources, Headway CV, Tail Costs & Door Physics (`T = 24,000 s` Snapshot)

| Dem | Arm | `Y` (s/pax) | `W` | `V` | `R_cmp` (%) | `U` | `p90` / `p99` | `H_CV` | `TripH` med/max (s) | Mean Cmd (s) | `>=55s` | CapDen (pax) | MissAl | PeakV | BusHr | `ΔY` vs `A1` (`24k` / `27k`) |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---|---:|---:|---:|---|
| 1.00 | `A0_zero` | 2385.14 | 674.13 | 1036.87 | 96.658 | 504 | 3821 / 16605 | 0.180 | 0 / 5 | 0.00 | 0 | 3109 (1538) | 683 | 76 | 274.75 | `+39.64` / `+54.37` |
| 1.00 | `A1_h_H` | 2345.49 | 649.35 | 1046.79 | 96.923 | 464 | 3791 / 16074 | 0.161 | 37 / 245 | 1.40 | 82 | 2910 (1435) | 608 | 77 | 279.79 | `0.00` / `0.00` |
| 1.00 | `A6_schedule_earliness` | 2355.52 | 662.25 | 1031.03 | 96.724 | 494 | 3764 / 16525 | 0.162 | 0 / 15 | 0.03 | 0 | 2989 (1495) | 654 | 76 | 273.96 | `+10.03` / `+20.78` |
| 1.00 | `A4_depot_p150_h_H` | 2332.97 | 639.74 | 1053.50 | 97.195 | 423 | 3818 / 15612 | 0.164 | 39 / 307 | 1.42 | 86 | 3035 (1409) | 660 | 77 | 280.02 | `-12.52` / `-30.42` |
| 1.00 | `A3_fixed_table_F_h_H` *(F_open!)* | 2326.98 | 606.59 | 1113.80 | 97.400 | 392 | 3798 / 15409 | 0.328 | 420 / 1020 | 11.37 | 2340 | 2870 (1356) | 595 | 92 | 318.65 | `-18.51` / `-46.77` |
| 1.00 | `A2_causal_h_H_60` | 2283.46 | 602.87 | 1077.73 | 97.394 | 393 | 3762 / 15329 | 0.189 | 240 / 536 | 6.28 | 1260 | 2810 (1380) | 637 | 81 | 297.81 | `-62.03` / `-92.27` |
| 1.00 | `A2_early_only` | 2306.26 | 614.21 | 1077.84 | 97.288 | 409 | 3788 / 15523 | 0.198 | 240 / 527 | 6.01 | 1199 | 2889 (1384) | 629 | 81 | 298.18 | `-39.23` / `-63.90` |
| 1.00 | `A2_final_only` | 2342.48 | 647.09 | 1048.29 | 96.983 | 455 | 3783 / 16074 | 0.162 | 38 / 245 | 1.42 | 101 | 2901 (1433) | 615 | 77 | 279.91 | `-3.01` / `-6.99` |
| 1.00 | `A5_depot_p150_causal_h_H_60` | **2220.29** | 573.21 | 1073.87 | **97.798** | **332** | 3669 / 14885 | 0.207 | 240 / 556 | 6.14 | 1240 | 2603 (1284) | 600 | 82 | 297.98 | **`-125.20`** / **`-178.52`** |
| 1.25 | `A0_zero` | 3280.85 | 1132.53 | 1015.78 | 92.012 | 1497 | 8040 / 20794 | 0.168 | 0 / 21 | 0.00 | 0 | 9297 (3317) | 1260 | 77 | 276.76 | `+6.98` / `+16.59` |
| 1.25 | `A1_h_H` | 3273.87 | 1120.26 | 1033.35 | 92.194 | 1463 | 7819 / 20630 | 0.169 | 44 / 334 | 1.56 | 96 | 9351 (3270) | 1215 | 78 | 283.83 | `0.00` / `0.00` |
| 1.25 | `A6_schedule_earliness` | 3291.58 | 1138.68 | 1014.21 | 91.969 | 1505 | 8049 / 20831 | 0.182 | 0 / 22 | 0.03 | 0 | 9408 (3351) | 1295 | 76 | 276.68 | `+17.71` / `+29.56` |
| 1.25 | `A4_depot_p150_h_H` | 3200.62 | 1081.81 | 1037.01 | 92.813 | 1347 | 7051 / 20285 | 0.176 | 43 / 261 | 1.45 | 90 | 9411 (3218) | 1236 | 78 | 282.26 | `-73.25` / `-109.10` |
| 1.25 | `A3_fixed_table_F_h_H` *(F_open!)* | 3162.99 | 1032.28 | 1098.43 | 93.079 | 1297 | 6620 / 19760 | 0.338 | 420 / 1020 | 11.34 | 2350 | 8711 (3026) | 1154 | 94 | 321.84 | `-110.87` / `-161.78` |
| 1.25 | `A2_causal_h_H_60` | 3121.11 | 1035.67 | 1049.76 | 93.010 | 1310 | 6541 / 19754 | 0.185 | 206 / 576 | 5.66 | 1123 | 8714 (3050) | 1176 | 82 | 298.06 | `-152.76` / `-198.86` |
| 1.25 | `A2_early_only` | 3130.23 | 1039.31 | 1051.61 | 92.962 | 1319 | 6500 / 19792 | 0.193 | 211 / 434 | 5.59 | 1100 | 8748 (3088) | 1209 | 82 | 298.38 | `-143.63` / `-188.46` |
| 1.25 | `A2_final_only` | 3271.26 | 1119.64 | 1031.97 | 92.210 | 1460 | 7770 / 20630 | 0.169 | 44 / 320 | 1.55 | 109 | 9349 (3267) | 1218 | 78 | 283.70 | `-2.61` / `-3.89` |
| 1.25 | `A5_depot_p150_causal_h_H_60` | **3082.45** | 1008.62 | 1065.20 | **93.490** | **1220** | 6254 / 19556 | 0.231 | 219 / 454 | 5.82 | 1143 | 8820 (3095) | 1193 | 83 | 301.08 | **`-191.42`** / **`-267.61`** |

*Note on `A6_schedule_earliness`*: Mean commanded hold is only `0.03 s` (`0` holds `>= 55 s`) because under Changsha SUMO traffic and dwell times, trips almost always run behind their `0.8 * edge_average_speed` published schedule once underway. Thus `A6` is nearly identical to `A0_zero` on the full-cohort welfare ledger.

### 3B. Exact Matched-Cohort & Departure-Band Decomposition (Real SUMO 1.25.0, `T = 24,000 s`)

| Dem | Contrast (Cand − Ref) | Total `ΔY` | `both_complete` `ΔY` (`n`) | `newly_comp` (`n`) | `newly_incomp` (`n`) | Band `0–3600` | Band `3600–10800` *(interior)* | Band `10800–14400` | Band `14400–18000` *(late)* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | `A2 − A1` | `-62.03` | `-14.30` (14,601) | `-52.43` (85) | `+6.39` (14) | `+35.9` | **`-9.7`** *(U: 0→0)* | `-74.1` *(U: 29→20)* | `-125.0` *(U: 435→373)* |
| 1.00 | `A4 − A1` | `-12.52` | `+17.15` (14,592) | `-41.03` (64) | `+11.21` (23) | `+23.9` | `+7.7` *(U: 0→0)* | `+7.7` *(U: 29→25)* | `-60.3` *(U: 435→398)* |
| 1.00 | `A5 − A4` | `-112.69` | **`-59.40`** (14,645) | `-56.83` (102) | `+5.28` (11) | `+38.6` | **`-45.9`** | `-105.6` | `-215.4` |
| 1.00 | `A3(F_open) − A1` | `-18.51` | `+26.39` (14,598) | `-51.93` (89) | `+7.61` (17) | `+74.5` | `+65.6` *(U: 0→0)* | `-49.6` *(U: 29→21)* | `-105.8` *(U: 435→371)* |
| 1.25 | `A2 − A1` | `-152.76` | **`-74.21`** (17,244) | `-91.63` (187) | `+13.66` (34) | `+27.6` | **`-55.2`** *(U: 8→5)* | **`-280.7`** *(U: 284→230)* | `-170.3` *(U: 1171→1075)* |
| 1.25 | `A4 − A1` | `-73.25` | `-17.10` (17,231) | `-74.83` (163) | `+20.92` (47) | `-4.2` | `+12.1` *(U: 8→11)* | `-111.9` *(U: 284→257)* | `-153.1` *(U: 1171→1079)* |
| 1.25 | `A5 − A4` | `-118.17` | **`-49.43`** (17,357) | `-80.83` (164) | `+12.91` (37) | `+61.5` | `-24.2` | `-250.9` | `-126.5` |
| 1.25 | `A3(F_open) − A1` | `-110.87` | `-26.21` (17,247) | `-96.61` (197) | `+13.16` (31) | `+61.5` | `+42.3` *(U: 8→5)* | `-252.8` *(U: 284→228)* | `-188.5` *(U: 1171→1064)* |

*Rule-override telemetry for `A2_causal_h_H_60`*: At `1.00×`, `1,156` rule overrides (`1,104` non-final early stops `0–4`, `30` non-final stops `>4`, `22` final-trip; `I_b_subreason`: `1,131` `future_scheduled_launch`, `3` `due_but_unlaunched`, `22` `no_later_trip`). At `1.25×`, `1,038` rule overrides (`1,002` non-final early, `18` non-final `>4`, `18` final-trip; `1,018` `future_scheduled_launch`, `2` `due_but_unlaunched`, `18` `no_later_trip`). Per-line extra hold vs `A1` is strongly frequency-dependent: high-frequency `7S/7X` add `+97–114 s/trip`, whereas lower-frequency lines (`102/122/406/705`) add `+150–255 s/trip`.

---

## 4. Aligned Fast-Sim Pilot 1A, `F_closed` Falsification & `±600 s` Demand-Pulse Shocks

### 4A. Aligned Fast-Sim vs Real SUMO Pilot 1A Agreement (`T = 24,000 s`)

| Dem | Contrast | Aligned Fast Sim (`5 seeds`, `9921–9925`) `ΔY` / `ΔR_cmp` | Real SUMO 1.25.0 (`b9101`) `ΔY` / `ΔR_cmp` | Sign Agreement? |
|---:|---|---:|---:|---|
| 1.00 | `A1 − A0` | `-25.17 s` / `+0.171 pp` | `-39.64 s` / `+0.265 pp` | YES |
| 1.00 | `A2 − A1` | `-102.72 s` / `+0.666 pp` | `-62.03 s` / `+0.471 pp` | YES |
| 1.00 | `A3(F_open) − A1` | `-71.39 s` / `+0.708 pp` | `-18.51 s` / `+0.477 pp` | YES |
| 1.00 | `A4 − A1` | `-44.00 s` / `+0.450 pp` | `-12.52 s` / `+0.272 pp` | YES |
| 1.00 | `A5 − A1` | `-122.67 s` / `+0.990 pp` | `-125.20 s` / `+0.875 pp` | YES |
| 1.25 | `A1 − A0` | `-28.00 s` / `+0.220 pp` | `-6.98 s` / `+0.181 pp` | YES |
| 1.25 | `A2 − A1` | `-172.14 s` / `+0.921 pp` | `-152.76 s` / `+0.816 pp` | YES |
| 1.25 | `A3(F_open) − A1` | `-158.75 s` / `+1.109 pp` | `-110.87 s` / `+0.886 pp` | YES |
| 1.25 | `A4 − A1` | `-71.38 s` / `+0.616 pp` | `-73.25 s` / `+0.619 pp` | YES |
| 1.25 | `A5 − A1` | `-212.01 s` / `+1.409 pp` | `-191.42 s` / `+1.297 pp` | YES |

*Exact arm rank order matches identically across both engines*: `A5 < A2 < A2_early < A3(F_open) < A4 < A2_final < A1 < A0`, and absolute `Y` at `1.25×` is strikingly close (`A2`: `3132.4` fast vs `3121.1` SUMO; `A5`: `3092.5` fast vs `3082.5` SUMO). Note that fast-sim `A2 − A1` magnitude is still larger than SUMO at `1.00×` (`-102.7` vs `-62.0 s`), partly because of single-block SUMO variance and unmodeled signal/berth dynamics.

### 4B. Critical Follow-Up Diagnostic: Closed-Loop `F_closed` (`1,186` cells) & Full Depot-Shift Curve (Aligned Fast Sim, 3 Seeds `9921–9923`)

| Dem | Arm | `Y` (s/pax) | `W` | `V` | `R_cmp` (%) | `U` | Mean Hold (s) | `#>=55s` | `ΔY` vs `A2` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.75 | `A1_h_H` | 1926.49 | 435.97 | 1054.54 | 98.814 | 133.7 | 1.15 | 46.3 | `+38.44` |
| 0.75 | `A2_causal_h_H_60` | 1888.04 | 401.99 | 1084.07 | 99.116 | 99.7 | 6.64 | 1344.7 | `0.00` |
| 0.75 | `A3_closed_loop_F` *(0 live state)* | 1895.56 | 408.47 | 1078.62 | 99.042 | 108.0 | 6.28 | 1242.0 | `+7.51` |
| 0.75 | `A3_starter` *(60/60/30)* | 1902.39 | 418.97 | 1064.46 | 99.015 | 111.0 | 4.48 | 715.3 | `+14.35` |
| 0.75 | `depot_450 + h_H` | **1875.37** | 407.78 | 1059.80 | **99.388** | **69.0** | 1.21 | 52.3 | **`-12.68`** |
| 1.00 | `A1_h_H` | 2372.62 | 656.54 | 1059.54 | 96.837 | 477.0 | 1.15 | 41.3 | `+106.02` |
| 1.00 | `A2_causal_h_H_60` | 2266.59 | 589.68 | 1087.23 | 97.511 | 375.3 | 6.18 | 1223.0 | `0.00` |
| 1.00 | `A3_closed_loop_F` *(0 live state)* | 2270.49 | 591.75 | 1086.99 | 97.504 | 376.3 | 6.23 | 1235.0 | **`+3.90`** |
| 1.00 | `depot_450 + h_H` | 2281.96 | 604.84 | 1072.28 | 97.938 | 311.0 | 1.22 | 47.3 | `+15.37` |
| 1.00 | `depot_600 + h_H` | 2272.96 | 598.20 | 1076.56 | **98.163** | **277.0** | 1.25 | 45.3 | `+6.37` |
| 1.25 | `A1_h_H` | 3297.94 | 1130.04 | 1037.86 | 92.207 | 1468.0 | 1.22 | 48.0 | `+171.41` |
| 1.25 | `A2_causal_h_H_60` | 3126.53 | 1029.51 | 1067.51 | 93.139 | 1292.3 | 5.92 | 1132.0 | `0.00` |
| 1.25 | `A3_closed_loop_F` *(0 live state)* | 3126.01 | 1026.78 | 1072.44 | 93.217 | 1277.7 | 6.28 | 1242.7 | **`-0.52`** |
| 1.25 | `depot_450 + h_H` | 3131.55 | 1037.60 | 1056.36 | 93.807 | 1166.7 | 1.30 | 52.3 | `+5.02` |
| 1.25 | `depot_600 + h_H` | **3101.02** | 1018.09 | 1064.84 | **94.199** | **1092.7** | 1.37 | 54.3 | **`-25.51`** |

### 4C. `±600 s` Demand-Pulse Shocks & Interior-vs-Late Decomposition (Aligned Fast Sim, Seed `9921`)

| Cell | Arm | `Y` (`Δ` vs `A1`) | `R_cmp` (%) | `ΔMid1` (`3600–10800`) | `ΔMid2` (`10800–14400`) | `ΔLate` (`14400–18000`) |
|---|---|---:|---:|---:|---:|---:|
| `1.00, pulse=0` | `A2` / `F_closed` | `2280.5 (-106.4)` / `2284.5 (-102.5)` | `97.51` / `97.51` | `-16.2` / `-6.5` | `-141.9` / `-137.8` | `-199.1` / `-202.4` |
| `1.00, pulse=0` | `depot_600` / `depot_600+A2` | `2271.7 (-115.2)` / `2221.9 (-165.1)` | `98.16` / `98.44` | **`+46.0`** / `+57.8` | `-114.7` / `-194.6` | `-339.5` / `-447.1` |
| `1.00, pulse=-600s` | `A2` / `F_closed` / `depot_600` | `-63.6` / `-78.6` / `-67.1` | `98.32` / `98.31` / `98.83` | `+3.1` / `-1.4` / **`+65.6`** | `-116.0` / `-115.8` / `-110.3` | `-127.7` / `-178.3` / `-260.4` |
| `1.00, pulse=+600s` | `A2` / `F_closed` / `depot_600` | `-128.0` / `-93.1` / `-202.2` | `95.82` / `95.66` / `97.08` | `-21.1` / `-10.1` / `+18.5` | `-131.9` / `-89.4` / `-174.8` | `-241.2` / `-185.9` / `-463.2` |
| `1.25, pulse=0` | `A2` / `F_closed` / `depot_600` | `-156.1` / **`-169.8`** / **`-202.5`** | `93.13` / `93.26` / `94.26` | `-40.6` / `-43.5` / `+22.4` | `-275.0` / `-287.2` / `-306.9` | `-206.4` / `-236.5` / `-417.1` |
| `1.25, pulse=-600s` | `A2` / `F_closed` / `depot_600` | `-94.1` / **`-114.6`** / `-73.0` | `94.68` / `94.82` / `95.61` | `-9.4` / `+1.3` / **`+135.6`** | `-139.8` / `-172.0` / `-87.4` | `-198.6` / `-262.4` / `-432.1` |
| `1.25, pulse=+600s` | `A2` / `F_closed` / `depot_600` | `-154.1` / **`-174.6`** / **`-215.6`** | `90.94` / `91.13` / `92.33` | `-55.6` / `-35.0` / `+3.0` | `-183.6` / `-219.2` / `-168.9` | `-238.6` / `-289.8` / `-491.3` |

---

## 5. Clean 210-Episode Causal Offline Sidecar Telemetry (`771b6cf1`)

- Quarantined all 30 leaked `myopic-welfare-v2` episodes (`410,597` rows); retained **210 clean episodes (`2,874,121` transitions across 7 policies)**; 210/210 exact `N_dep`/`U_T` passenger identities; SHA-256 `3b4a85cc...` reproducible byte-for-byte.
- **Conditional support audit**: Overall `79.58%` of logged actions lie within `5 s` of uncompressed `b_x = h_H(x)`, **but among the `43,280` rows where `b_x = 60`, only `6.31%` lie within `5 s` of `b_x`**, and overall only `0.67%` of actions are `>= 55 s` (`0.63%` at early stops `0–4`). Confirms that `D_off` should be used strictly for encoder/auxiliary pretraining (not actor imitation), and explicitly labeled as SUMO `1.27.1` mixed-runtime warm-start sensitivity.

---

## 6. Questions & Strategic Forks for `6.3 Astra Pro`

We seek your rigorous judgment on **four concrete strategic/architectural questions** before launching our next compute wave:

1. **Pilot 1A Falsification Verdict & Redesign of the Changsha Benchmark Estimand**:
   - `F_closed` (0 live state) already captures **96–100%+ of `A2_causal_h_H_60`**, AND uniform `depot_450/600` beats `A2` on `Y` and `R_cmp` at `0.75×` and `1.25×` — **yet** uniform `depot_450/600` severely degrades the 100%-complete interior `[3600, 10800)` cohort (`+46 s` nominal, `+136 s` under `-600 s` early pulse) while deriving most of its gain from shifting late launches past `18,000 s` to clear an unserved end-of-window tail!
   - **Proposed Path A (Clean Retimed + Operational-Continuation + Shock Benchmark)**: Fix `A3` to `F_closed` (verified in SUMO), add a **common tail-service operational continuation** (so end-of-window service scarcity stops confounding interior holding control!) AND **unannounced `±600 s` demand pulses + localized travel-time disruptions**, then run the cheap **Value-of-Information ($\mathcal{V}$) + 3-feature linear causal rule + Rolling-Horizon MPC** screen on BOTH `s_0` and train-fit `s*` before full RL training.
   - **Proposed Path B (Pivot Primary Learning Claim to Shock-Adaptive + Multi-Line Shared-Trunk Corridor)**: Keep Changsha `s_0` & `s*` as an honest **decomposition study** (explicitly publishing our finding that static `F_closed` / retiming captures the old `I_b=0` heuristic under stationary templates, while testing whether RL/MPC adds `>= 10 s/pax` under **shocks + interior crowding + shared-stop multi-line coordination** on Changsha AND on our clean **Network B** 2-line shared-trunk SUMO corridor where there is no timetable-lag artifact!).
   - *Question*: Between Path A, Path B, or their synthesis, what is the cleanest falsification experiment to run **next** (minimal SUMO budget) to definitively measure true dynamic headroom `G_live` beyond `F_closed` and `s*`?
2. **SUMO Serial-Alighting Dwell Finding (`683 / 1,260` Missed Alightings)**:
   - Should we **(i)** keep `SUMO_ruiguang`'s inherited `d_base = 4 + max(1.5*n_alight, 2.5*n_board)` as the primary Changsha runtime (for direct comparability with `tdag059` and historical baselines, transparently reporting missed alightings on every row) PLUS a sensitivity table with completed mandatory alighting (`4 + 2.5*(n_board + n_alight)`), OR **(ii)** fix mandatory alighting dwell in Route A's primary evaluation (and on Network B)?
3. **Fleet / Bus-Hours Resource Accounting**:
   - Notice `A2` and `F_closed` achieve their interior `[3600, 10800)` gain (`-9.7 / -55.2 s`) while increasing `bus_hours` from `280 -> 298` (`+6.4%`) and `peak_active_vehicles` from `77 -> 81–82` (`+4–5` buses), whereas `A4 (depot_150)` holds `bus_hours` constant (`280`). Should our Architecture A / MPC objective include an explicit per-trip cumulative hold cap or bus-hour resource constraint (or Pareto front) so learned policies cannot "buy" welfare merely by inflating fleet commitment?
4. **Pilot 1C Exact Spec Check (Before Coding Architecture A & Rolling-Horizon MPC)**:
   - Please stress-test our immediate next engineering sprint:
     - **Track 1 (Diagnostic + MPC + Linear Causal Rule + $\mathcal{V}$ Probe)**: Build (a) closed-loop `F_closed` + real-SUMO verification (`block 9101` + `0.75×`), (b) operational-continuation + `±600 s` pulse / localized speed-drop shock generator, (c) Value-of-Information $\mathcal{V}$ probe + 3-feature linear causal residual rule, and (d) genuine multi-step **Rolling-Horizon Passenger-Time MPC** (beam search with doubled-horizon/beam verification & latency logging).
     - **Track 2 (Pilot 1C Architecture A Prototype)**: Service-invariant encoder (no 12-line one-hots), exact uncompressed `b_x = h_H(x)`, discrete full-range residual grid $\mathcal{A}(o) = \mathrm{unique}\{b, 0, 30, 60, [b\pm 5]_0^{60}, [b\pm 15]_0^{60}\}$ initialized at $\widehat D \equiv 0$, undiscounted global critic with physical-time trace decay $\lambda_k = e^{-\Delta t_k / H}$ ($H \in \{600, 1800\}$ s) + MC anchor ($\omega = 0.25$) + dense telescoping completion cost $c_k^u$, trained on 24 balanced complete `route_a_aligned=True` simulator episodes explicitly crossing `(demand, speed_profile, exogenous_tape, shock)`. Should we run Track 1's $\mathcal{V}$ / MPC / shock check **first** as a 1-day gate before training Architecture A, or build Track 1 & Track 2 in parallel?
