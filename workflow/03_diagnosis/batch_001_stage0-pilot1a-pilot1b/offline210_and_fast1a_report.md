**Both deliverables are complete.** All three verification commands succeeded on `feat/route-a-overhaul`. The frozen HDF5 and all protected source files remain unchanged.

## 1. Clean 210-episode causal dataset

Implemented [causal_offline_data.py](bus_h2o/route_a/causal_offline_data.py) and [test_causal_offline_data.py](bus_h2o/route_a/test_causal_offline_data.py).

| Verification | Result |
|---|---:|
| Collection summaries verified | 240/240 |
| Quarantined myopic-welfare episodes | 30 |
| Clean episodes | **210** |
| Clean behavior policies | 7 |
| Clean transitions | **2,874,121** |
| Passenger accounting identities | 210/210 |
| Current and successor baseline checks | 100% matched |
| Active-slot causal prior checks | 100% matched |
| Clipped-ratio rows verified | 1,334 |
| Compressed sidecar size | 45.6 MiB |
| Generator runtime | 15.0 s |
| Pytest | **8 passed in 18.98 s** |

The [generated sidecar](bus_h2o/datasets_v7/route_a_clean_210/clean_210_sidecar.npz) is Git-ignored and reproducible. Its [manifest](bus_h2o/datasets_v7/route_a_clean_210/manifest.json) records the source hashes, quarantine, support statistics and mixed-runtime disclosure.

**Sidecar SHA-256**

```text
3b4a85ccc2f6d165746d1ddcc5ca794091774e4a850d0465d718bbd969bdb9ca
```

Two independent builds produced identical hashes.

### Conditional action support

I defined early stops as indices 0–4 and late stops as indices 5 onward, across all trips.

| Stratum | Rows | Within 5 s of h_H | Exact zero | ≥55 s |
|---|---:|---:|---:|---:|
| Overall | 2,874,121 | 79.5754% | 77.5489% | 0.6678% |
| Early | 395,850 | 68.8925% | 60.1728% | 0.6260% |
| Late | 2,478,271 | 81.2818% | 80.3243% | 0.6744% |

**Important for Pilot 1C:** Among the 43,280 decisions where `b_x = 60`, only 6.31% of logged actions are within five seconds of the baseline. The overall support percentage conceals weak coverage at this endpoint.

The collection remains explicitly classified as SUMO **1.27.1** mixed-runtime warm-start data for **1.25.0** evaluation. Baselines preserve the full precision available in the original raw HDF5 fields.

## 2. Fast-Sim Pilot 1A

Implemented [pilot_1a_fast_counterpart.py](bus_h2o/route_a_sim/pilot_1a_fast_counterpart.py).

All **80 episodes** completed using seeds 9921–9925, six workers, two demand regimes, eight arms and a 24,000-second horizon.

- All ten paired passenger cohorts matched.
- All 32 paired contrasts were independently verified.
- A4/A5 shifted 335 of 389 launches while preserving published targets.
- Both A0 means reproduced the existing aligned Pilot 1B audit.

Outputs are available in the [complete Markdown report](bus_h2o/route_a_sim/diagnostics/pilot_1a_fast_summary.md) and [full-precision JSON report](bus_h2o/route_a_sim/diagnostics/pilot_1a_fast_summary.json).

### Complete Fast-Sim summary table

Values are five-seed means. Y, W and V are seconds per departed passenger. Misses are missed alighting events. Negative ΔY indicates improvement.

| Demand | Arm | Y | W | V | R_cmp (%) | U | Misses | ΔY vs A0 | ΔY vs A1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | A0_zero | 2406.259 | 680.356 | 1045.548 | 96.6178 | 510.0 | 571.0 | — | +25.165 |
| 1.00 | A1_h_H | 2381.094 | 661.192 | 1058.710 | 96.7889 | 484.2 | 553.2 | −25.165 | — |
| 1.00 | A2_causal_h_H_60 | 2278.376 | 595.534 | 1087.308 | 97.4547 | 383.8 | 538.4 | −127.883 | −102.718 |
| 1.00 | A3_fixed_table_F_h_H | 2309.707 | 591.328 | 1127.051 | 97.4972 | 377.4 | 523.2 | −96.552 | −71.387 |
| 1.00 | A2_early_only | 2303.667 | 610.074 | 1083.519 | 97.3102 | 405.6 | 537.2 | −102.593 | −77.428 |
| 1.00 | A2_final_only | 2372.538 | 656.548 | 1059.442 | 96.8977 | 467.8 | 554.0 | −33.721 | −8.556 |
| 1.00 | A4_depot_p150_h_H | 2337.096 | 637.128 | 1062.841 | 97.2385 | 416.4 | 527.6 | −69.163 | −43.998 |
| 1.00 | **A5_depot_p150_causal_h_H_60** | **2258.424** | 584.743 | 1088.938 | **97.7784** | **335.0** | 518.6 | −147.835 | −122.670 |
| 1.25 | A0_zero | 3332.547 | 1153.888 | 1024.770 | 91.9225 | 1521.2 | 1110.6 | — | +27.999 |
| 1.25 | A1_h_H | 3304.547 | 1133.665 | 1037.217 | 92.1422 | 1479.8 | 1086.4 | −27.999 | — |
| 1.25 | A2_causal_h_H_60 | 3132.406 | 1033.631 | 1065.144 | 93.0631 | 1306.4 | 1072.6 | −200.141 | −172.142 |
| 1.25 | A3_fixed_table_F_h_H | 3145.794 | 1019.349 | 1107.097 | 93.2510 | 1271.0 | 1022.0 | −186.753 | −158.753 |
| 1.25 | A2_early_only | 3166.643 | 1052.213 | 1062.216 | 92.9080 | 1335.6 | 1072.8 | −165.904 | −137.905 |
| 1.25 | A2_final_only | 3301.321 | 1131.939 | 1037.443 | 92.1953 | 1469.8 | 1087.0 | −31.226 | −3.227 |
| 1.25 | A4_depot_p150_h_H | 3233.164 | 1094.092 | 1044.980 | 92.7583 | 1363.8 | 1086.8 | −99.383 | −71.383 |
| 1.25 | **A5_depot_p150_causal_h_H_60** | **3092.538** | 1011.154 | 1070.230 | **93.5513** | **1214.4** | 1054.4 | −240.009 | −212.009 |

### Key paired contrasts

| Demand | Contrast | ΔY | ΔW | ΔV | ΔR_cmp (pp) | ΔU | ΔMisses |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.00 | A2 − A1 | −102.718 | −65.658 | +28.597 | +0.6658 | −100.4 | −14.8 |
| 1.00 | A3 − A1 | −71.387 | −69.864 | +68.341 | +0.7083 | −106.8 | −30.0 |
| 1.00 | A4 − A1 | −43.998 | −24.064 | +4.131 | +0.4496 | −67.8 | −25.6 |
| 1.00 | A5 − A1 | −122.670 | −76.449 | +30.228 | +0.9895 | −149.2 | −34.6 |
| 1.00 | A2 − A3 | −31.331 | +4.206 | −39.743 | −0.0424 | +6.4 | +15.2 |
| 1.00 | A2 − A4 | −58.720 | −41.593 | +24.467 | +0.2162 | −32.6 | +10.8 |
| 1.25 | A2 − A1 | −172.142 | −100.034 | +27.927 | +0.9208 | −173.4 | −13.8 |
| 1.25 | A3 − A1 | −158.753 | −114.316 | +69.880 | +1.1088 | −208.8 | −64.4 |
| 1.25 | A4 − A1 | −71.383 | −39.573 | +7.763 | +0.6160 | −116.0 | +0.4 |
| 1.25 | A5 − A1 | −212.009 | −122.511 | +33.013 | +1.4091 | −265.4 | −32.0 |
| 1.25 | A2 − A3 | −13.388 | +14.282 | −41.953 | −0.1880 | +35.4 | +50.6 |
| 1.25 | A2 − A4 | −100.758 | −60.461 | +20.164 | +0.3048 | −57.4 | −14.2 |

**Main finding:** A5 achieved the lowest welfare cost and highest completion rate at both demands in the fast simulator. A2 improved welfare relative to A3 by 31.331 and 13.388 s/passenger, respectively, while losing 0.0424 and 0.1880 percentage points of completion. This tradeoff warrants comparison against the pending SUMO Pilot 1A results.

## 3. Git status

`git status -s` returned the following. The unrelated untracked files were already present before this task.

```text
?? .worktrees/
?? bus_h2o/datasets_v7/route_a_clean_210/
?? bus_h2o/route_a/causal_offline_data.py
?? bus_h2o/route_a/test_causal_offline_data.py
?? bus_h2o/route_a_sim/diagnostics/pilot_1a_fast_summary.json
?? bus_h2o/route_a_sim/diagnostics/pilot_1a_fast_summary.md
?? bus_h2o/route_a_sim/pilot_1a_fast_counterpart.py
?? paper/GPT_diagnosis.md
?? paper/TITS_Bus_Holding_Complete/
?? paper/gemini_v1.md
?? paper/gemini_v1_preview/
?? paper/gemini_v1_real_data/
?? paper/gemini_v1_updated_preview/
?? paper/revision_v2_20261031/
?? workflow/00_scouting/run_scout_1.sh
?? workflow/00_scouting/run_scout_2.sh
?? workflow/00_scouting/run_scout_3.sh
?? workflow/00_scouting/scout_1_rl_and_disc.md
?? workflow/00_scouting/scout_2_mechanism_and_r1_data.md
?? workflow/00_scouting/scout_3_sibling_and_baselines.md
?? workflow/01_brainstorm/gpt_pro_blueprint_review.md.meta.json
?? workflow/01_brainstorm/init_route_a.sh
?? workflow/03_diagnosis/
?? workflow/PROJECT_STATE.md
?? workflow/loop_active.json
?? workflow/loop_state_code.json
?? workflow/relay_config.json
```

**Anti-drift verification passed.** No existing tracked files were modified, no datasets were committed, and the original HDF5 retains its verified SHA-256.