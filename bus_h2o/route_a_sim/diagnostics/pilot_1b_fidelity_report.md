# Pilot 1B signed intervention fidelity

Fast seeds 9921, 9922, 9923, 9924, 9925 and ten archived SUMO blocks (0–9) at 24,000 s. Each engine pairs policy and zero within its own blocks. Negative ΔY means lower passenger cost. Gaps are fast minus SUMO, in s/pax except completion (percentage points). A flip compares point estimates.

The archive lacks gain one and the causal rule. Dashes indicate unavailable values. Both use raw scheduled-headway feedback. The rule sets 60 s only for 3600 ≤ t < 18000, a present predecessor, an absent follower, a positive nominal rate and load ≤ 25% of capacity. Legacy demand scaling preserves the rate sign.

All 315 fast episodes passed cohort, ledger and service checks. 35 legacy episodes overlap the archive. The maximum absolute metric difference was 0.0.
SUMO sidecars verified by SHA-256 included 240 from Eclipse SUMO sumo 1.27.1.

The keyed variant also enables the aligned observation and accounting contract. Shared adds first-feasible boarding. Clock adds timed boarding and exact holds. Alight adds timed alighting. Aligned also refreshes neighbors at service completion. Random commands follow the archived batch RNG, so changes in eligibility or event order can change the command assigned to a given bus.

## Physical checks

The archived fast simulator already reduces waiting under both random policies. It understates the waiting benefit and overstates the riding penalty. The original ten-seed comparison at 1.25× is separate from the reruns below.

| Policy | Fast ΔY | SUMO ΔY | Fast 2ΔW | SUMO 2ΔW | Fast ΔI | SUMO ΔI | Gap ΔY |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beta | +40.56 | -28.98 | -56.54 | -109.20 | +97.10 | +80.22 | +69.54 |
| Uniform | +116.24 | +13.45 | -81.90 | -168.74 | +198.14 | +182.19 | +102.79 |

The live libsumo fixture in `test_sim_alignment.py` uses bus 7X_1, stop 7X02, four riders waiting and four due to alight. With the first boarding already visible, mandatory dwell is 11.5 s. Boarding occurs at offsets 0, 2, 4 and 7 s. At zero hold only two alight, at 9 and 12 s. A 5 s hold admits alighting at 14 and 17 s as well. Riders carried past a stop occupy seats downstream.

The shared-stop fixture gives 12 riders both 102S and 7S. The bus on 7S arrives first and starts boarding. Both buses then draw from the same queue. The 12 riders board exactly once in total.

The aligned clock retains fractional work on one-second steps. A controlled zero uses the observed two ticks after decision for command and release. It adds ceil(hold) in full by design, so 1 s is distinct even though the live API can quantize 0 and 1 together. New boarding is possible through the release tick. The fast model releases remaining riders at vehicle retirement and starts any next leg one tick later at the specified transfer stop. It does not resolve access walks, recovery routing after a missed transfer, berth conflicts or signal phases. Segment draws keep the archived hour and demand strata.

## What changes the high-demand response

The following comparison holds the keyed runtime, shared queue and boarding settings fixed. It adds competition between boarding and alighting for the same door clock, then updates neighbor timing last. Misses count riders still aboard when the bus leaves their intended stop. The count can fall under holding because extra service frees seats for later stops.

- **Beta** ΔY goes from +63.65 to -60.65 s/pax with serial exchange and to -52.81 with decision-time neighbors. In the aligned runs, mean misses go from 1110.6 under zero to 585.6. The number waiting at the horizon changes by -129.6. The remaining gap consists of -22.24 in 2ΔW and -1.59 in ΔI.
- **Uniform** ΔY goes from +107.12 to +20.36 s/pax with serial exchange and to +9.60 with decision-time neighbors. In the aligned runs, mean misses go from 1110.6 under zero to 557.8. The number waiting at the horizon changes by -184.2. The remaining gap consists of -3.76 in 2ΔW and -0.09 in ΔI.

These are conditional changes in the fast model. The archived SUMO aggregates do not identify the contribution of individual mechanisms.

## Policy responses against each variant’s own zero

| Demand | Variant | Policy | sim_dY | sumo_dY | gap_dY | gap_2W | gap_I | sim_dR_pp | sumo_dR_pp | sign_flip |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1.25 | legacy | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | legacy | random-hurdle-p0.5-beta1-3 | +42.81 | -28.98 | +71.79 | +54.69 | +17.11 | +0.283 | +0.639 | yes |
| 1.25 | legacy | random-hurdle-p0.5-uniform | +111.11 | +13.45 | +97.65 | +80.25 | +17.40 | +0.575 | +1.003 | no |
| 1.25 | legacy | headway-gain-0.5 | -9.99 | -12.70 | +2.71 | +2.84 | -0.13 | +0.127 | +0.140 | no |
| 1.25 | legacy | h_H | -5.91 | — | — | — | — | +0.087 | — | — |
| 1.25 | legacy | causal h_H+60 | -178.53 | — | — | — | — | +1.004 | — | — |
| 1.25 | keyed | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | keyed | random-hurdle-p0.5-beta1-3 | +60.12 | -28.98 | +89.10 | +73.32 | +15.78 | +0.219 | +0.639 | yes |
| 1.25 | keyed | random-hurdle-p0.5-uniform | +125.59 | +13.45 | +112.14 | +98.24 | +13.89 | +0.460 | +1.003 | no |
| 1.25 | keyed | headway-gain-0.5 | +8.62 | -12.70 | +21.32 | +22.73 | -1.41 | +0.005 | +0.140 | yes |
| 1.25 | keyed | h_H | -1.61 | — | — | — | — | +0.081 | — | — |
| 1.25 | keyed | causal h_H+60 | -159.11 | — | — | — | — | +0.936 | — | — |
| 1.25 | keyed+shared | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | keyed+shared | random-hurdle-p0.5-beta1-3 | +50.43 | -28.98 | +79.42 | +63.53 | +15.89 | +0.254 | +0.639 | yes |
| 1.25 | keyed+shared | random-hurdle-p0.5-uniform | +113.99 | +13.45 | +100.54 | +84.20 | +16.34 | +0.531 | +1.003 | no |
| 1.25 | keyed+shared | headway-gain-0.5 | -3.42 | -12.70 | +9.27 | +10.06 | -0.79 | +0.063 | +0.140 | no |
| 1.25 | keyed+shared | h_H | -6.10 | — | — | — | — | +0.099 | — | — |
| 1.25 | keyed+shared | causal h_H+60 | -158.40 | — | — | — | — | +0.931 | — | — |
| 1.25 | keyed+clock | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | keyed+clock | random-hurdle-p0.5-beta1-3 | +51.38 | -28.98 | +80.36 | +57.91 | +22.46 | +0.276 | +0.639 | yes |
| 1.25 | keyed+clock | random-hurdle-p0.5-uniform | +108.44 | +13.45 | +94.99 | +70.62 | +24.37 | +0.575 | +1.003 | no |
| 1.25 | keyed+clock | headway-gain-0.5 | -9.17 | -12.70 | +3.53 | +3.63 | -0.10 | +0.100 | +0.140 | no |
| 1.25 | keyed+clock | h_H | -10.27 | — | — | — | — | +0.141 | — | — |
| 1.25 | keyed+clock | causal h_H+60 | -160.53 | — | — | — | — | +0.948 | — | — |
| 1.25 | keyed+shared+clock | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | keyed+shared+clock | random-hurdle-p0.5-beta1-3 | +63.65 | -28.98 | +92.64 | +70.18 | +22.46 | +0.221 | +0.639 | yes |
| 1.25 | keyed+shared+clock | random-hurdle-p0.5-uniform | +107.12 | +13.45 | +93.66 | +70.02 | +23.65 | +0.562 | +1.003 | no |
| 1.25 | keyed+shared+clock | headway-gain-0.5 | -5.07 | -12.70 | +7.62 | +7.67 | -0.05 | +0.074 | +0.140 | no |
| 1.25 | keyed+shared+clock | h_H | -5.11 | — | — | — | — | +0.101 | — | — |
| 1.25 | keyed+shared+clock | causal h_H+60 | -159.04 | — | — | — | — | +0.935 | — | — |
| 1.25 | keyed+shared+clock+alight | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | keyed+shared+clock+alight | random-hurdle-p0.5-beta1-3 | -60.65 | -28.98 | -31.66 | -29.60 | -2.06 | +0.709 | +0.639 | no |
| 1.25 | keyed+shared+clock+alight | random-hurdle-p0.5-uniform | +20.36 | +13.45 | +6.91 | +8.01 | -1.10 | +0.939 | +1.003 | no |
| 1.25 | keyed+shared+clock+alight | headway-gain-0.5 | -23.19 | -12.70 | -10.49 | -9.22 | -1.26 | +0.171 | +0.140 | no |
| 1.25 | keyed+shared+clock+alight | h_H | -28.09 | — | — | — | — | +0.222 | — | — |
| 1.25 | keyed+shared+clock+alight | causal h_H+60 | -204.02 | — | — | — | — | +1.158 | — | — |
| 1.25 | aligned | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.25 | aligned | random-hurdle-p0.5-beta1-3 | -52.81 | -28.98 | -23.82 | -22.24 | -1.59 | +0.688 | +0.639 | no |
| 1.25 | aligned | random-hurdle-p0.5-uniform | +9.60 | +13.45 | -3.85 | -3.76 | -0.09 | +0.978 | +1.003 | no |
| 1.25 | aligned | headway-gain-0.5 | -22.20 | -12.70 | -9.50 | -8.39 | -1.11 | +0.167 | +0.140 | no |
| 1.25 | aligned | h_H | -28.00 | — | — | — | — | +0.220 | — | — |
| 1.25 | aligned | causal h_H+60 | -200.14 | — | — | — | — | +1.141 | — | — |
| 1.00 | legacy | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | legacy | headway-gain-0.5 | -16.26 | -16.32 | +0.07 | -3.08 | +3.15 | +0.109 | +0.115 | no |
| 1.00 | legacy | random-hurdle-p0.5-beta1-3 | +60.09 | +26.44 | +33.64 | +19.30 | +14.34 | +0.257 | +0.343 | no |
| 1.00 | keyed | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | keyed | headway-gain-0.5 | -10.96 | -16.32 | +5.36 | +2.98 | +2.38 | +0.065 | +0.115 | no |
| 1.00 | keyed | random-hurdle-p0.5-beta1-3 | +65.37 | +26.44 | +38.92 | +28.69 | +10.24 | +0.204 | +0.343 | no |
| 1.00 | keyed+shared | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | keyed+shared | headway-gain-0.5 | -9.83 | -16.32 | +6.50 | +4.13 | +2.37 | +0.069 | +0.115 | no |
| 1.00 | keyed+shared | random-hurdle-p0.5-beta1-3 | +66.02 | +26.44 | +39.57 | +26.92 | +12.65 | +0.198 | +0.343 | no |
| 1.00 | keyed+clock | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | keyed+clock | headway-gain-0.5 | -1.27 | -16.32 | +15.05 | +11.83 | +3.23 | +0.037 | +0.115 | no |
| 1.00 | keyed+clock | random-hurdle-p0.5-beta1-3 | +77.70 | +26.44 | +51.25 | +30.66 | +20.60 | +0.224 | +0.343 | no |
| 1.00 | keyed+shared+clock | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | keyed+shared+clock | headway-gain-0.5 | -6.49 | -16.32 | +9.83 | +6.43 | +3.41 | +0.062 | +0.115 | no |
| 1.00 | keyed+shared+clock | random-hurdle-p0.5-beta1-3 | +64.03 | +26.44 | +37.59 | +18.13 | +19.45 | +0.241 | +0.343 | no |
| 1.00 | keyed+shared+clock+alight | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | keyed+shared+clock+alight | headway-gain-0.5 | -14.78 | -16.32 | +1.55 | -0.16 | +1.71 | +0.088 | +0.115 | no |
| 1.00 | keyed+shared+clock+alight | random-hurdle-p0.5-beta1-3 | +7.41 | +26.44 | -19.03 | -19.16 | +0.13 | +0.414 | +0.343 | no |
| 1.00 | aligned | zero | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | no |
| 1.00 | aligned | headway-gain-0.5 | -14.16 | -16.32 | +2.16 | +0.70 | +1.46 | +0.084 | +0.115 | no |
| 1.00 | aligned | random-hurdle-p0.5-beta1-3 | +10.60 | +26.44 | -15.84 | -15.85 | +0.01 | +0.397 | +0.343 | no |

## Aligned uncertainty screen

The Route A screen asks whether the entire 90% error interval lies within ±5 s/pax and ±0.05 percentage points. These exploratory intervals use independent fast and SUMO samples. Missing references cannot establish equivalence.

| Demand | Policy | ΔY error, 90% CI | Δcompletion error, 90% CI (pp) | Both inside |
|---:|---|---|---|---|
| 1.25 | random-hurdle-p0.5-beta1-3 | [-42.90, -4.75] | [-0.035, +0.134] | no |
| 1.25 | random-hurdle-p0.5-uniform | [-30.87, +23.16] | [-0.101, +0.052] | no |
| 1.25 | headway-gain-0.5 | [-17.68, -1.33] | [-0.023, +0.076] | no |
| 1.00 | headway-gain-0.5 | [-2.30, +6.62] | [-0.069, +0.007] | no |
| 1.00 | random-hurdle-p0.5-beta1-3 | [-28.57, -3.11] | [-0.031, +0.138] | no |

## Changes in the high-demand response

Each row shows a shift in the policy-minus-zero response, paired by fast seed. The shared × clock interaction is joint − shared − clock + keyed. For each policy the six rows add to aligned minus legacy. The pointwise 90% t intervals describe seed uncertainty in these shifts.

| Policy | Contrast | Shift in ΔY | 90% CI | Shift in 2ΔW | Shift in ΔI | Shift in ΔR (pp) |
|---|---|---:|---|---:|---:|---:|
| Beta | Keyed vs legacy | +17.31 | [-12.44, +47.05] | +18.64 | -1.33 | -0.064 |
| Beta | Shared vs keyed | -9.69 | [-36.58, +17.21] | -9.79 | +0.11 | +0.035 |
| Beta | Clock vs keyed | -8.74 | [-43.94, +26.47] | -15.42 | +6.68 | +0.058 |
| Beta | Shared × clock | +21.96 | [-25.14, +69.06] | +22.07 | -0.11 | -0.090 |
| Beta | Alighting after both | -124.30 | [-155.31, -93.28] | -99.79 | -24.51 | +0.489 |
| Beta | Neighbors last | +7.84 | [-7.79, +23.47] | +7.37 | +0.47 | -0.021 |
| Uniform | Keyed vs legacy | +14.48 | [-6.49, +35.46] | +17.99 | -3.50 | -0.115 |
| Uniform | Shared vs keyed | -11.60 | [-30.47, +7.27] | -14.04 | +2.45 | +0.071 |
| Uniform | Clock vs keyed | -17.15 | [-40.80, +6.50] | -27.62 | +10.48 | +0.115 |
| Uniform | Shared × clock | +10.27 | [-12.90, +33.44] | +13.44 | -3.17 | -0.084 |
| Uniform | Alighting after both | -86.75 | [-101.39, -72.11] | -62.01 | -24.75 | +0.377 |
| Uniform | Neighbors last | -10.76 | [-33.59, +12.06] | -11.77 | +1.01 | +0.039 |

## High-demand random-hold diagnostics

Pointwise 90% Welch intervals compare independent samples of paired responses. Wins count fast seeds improving over zero. The waiting columns split 2ΔW by whether the leg boarded by the horizon. Other deltas are counts per episode or mean seconds per trip. Repeated full visits may involve the same passengers.

| Variant | Policy | gap_dY 90% CI | Wins | SD ΔY | Δ2W boarded | Δ2W stranded | Δwaiting at T | Δfull visits | Δtrip | Δhold boardings | Δmissed alightings |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | Beta | [+52.02, +91.57] | 0 | +20.53 | -6.61 | -47.91 | -53.20 | +1.20 | +257.69 | — | — |
| legacy | Uniform | [+69.52, +125.79] | 0 | +26.79 | +7.20 | -95.69 | -108.20 | -0.80 | +521.96 | — | — |
| keyed | Beta | [+70.95, +107.25] | 0 | +18.73 | +0.43 | -36.31 | -41.20 | +4.40 | +254.37 | — | — |
| keyed | Uniform | [+89.44, +134.83] | 0 | +18.65 | +10.18 | -80.68 | -86.60 | +25.00 | +518.53 | — | — |
| keyed+shared | Beta | [+57.43, +101.40] | 0 | +22.94 | -2.01 | -43.66 | -47.80 | +9.20 | +254.79 | — | — |
| keyed+shared | Uniform | [+82.82, +118.26] | 0 | +1.97 | +3.00 | -87.54 | -100.00 | +19.40 | +519.21 | — | — |
| keyed+clock | Beta | [+51.23, +109.50] | 0 | +30.58 | -4.42 | -46.88 | -52.00 | -2.00 | +271.63 | +243.40 | — |
| keyed+clock | Uniform | [+73.97, +116.01] | 0 | +15.45 | +1.70 | -99.81 | -108.20 | +18.80 | +536.57 | +471.60 | — |
| keyed+shared+clock | Beta | [+69.93, +115.34] | 0 | +23.72 | -2.42 | -36.60 | -41.60 | +7.80 | +270.99 | +319.60 | — |
| keyed+shared+clock | Uniform | [+75.09, +112.24] | 0 | +8.57 | -2.73 | -95.99 | -105.80 | +8.40 | +534.22 | +567.20 | — |
| keyed+shared+clock+alight | Beta | [-45.18, -18.14] | 5 | +13.31 | -21.73 | -117.07 | -133.60 | -58.60 | +270.08 | +384.60 | -532.80 |
| keyed+shared+clock+alight | Uniform | [-11.39, +25.22] | 0 | +7.30 | -5.41 | -155.32 | -176.80 | -42.80 | +534.49 | +669.80 | -559.00 |
| aligned | Beta | [-42.90, -4.75] | 5 | +19.76 | -19.94 | -111.50 | -129.60 | -51.20 | +271.86 | +386.00 | -525.00 |
| aligned | Uniform | [-30.87, +23.16] | 2 | +25.26 | -12.26 | -160.25 | -184.20 | -27.60 | +534.61 | +646.60 | -552.80 |
