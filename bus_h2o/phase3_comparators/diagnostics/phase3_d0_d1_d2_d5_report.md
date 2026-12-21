# Network B Phase 3 development screen · D0, D1, D2 and D5

**Mechanism PASS · BC seed mean PASS · 2/3 BC seeds pass both blocks.** On the 16-day screen, live p4 improves core cost by 2.165 [1.779, 2.551] s/passenger. The corresponding BC gain is 1.977 [1.563, 2.391]. BC minus full live MPC is 0.349 [0.167, 0.531] s/passenger. Seed 44 missed raw retention on both blocks (-0.182 and -0.195 s/passenger).

These checks use point estimates. The pooled BC raw retention margin is 0.842 [0.132, 1.553] s/passenger. The common-reference margin is 0.743 [-0.183, 1.670]. Intervals quantify traffic-day uncertainty conditional on the fitted models.

This is development evidence only. No sealed tapes were generated. [Machine-readable estimates and integer ledgers](phase3_d0_d1_d2_d5_report.json) · [Reproduction](../README.md) · [D0 and D1 methods](../D01.md) · [D2 equations, sources and adaptations](../D2.md)

## Design and accounting

Block 1 covers days 13001–13008 and Block 2 covers 13009–13016. Each day runs all 16 cells. H360 uses σ45 and σ75, H600 uses σ75 and σ120. Each crosses ρ of 0.5 or 2 and pressure of 0.6 or 1. Stressed means H360/σ75 and H600/σ120, both at ρ 0.5 and pressure 1. The two blocks give 128 paired day-cells apiece. All 55 pairs of the 11 traffic partitions are disjoint. The dedicated donor days are 13901–13916.

The deployable link_one tracker estimates delay after the first measured link. Primary controllers act at stops 2–5 after mandatory exchanges. All use native merge priority and feasible integer commands. The historical own-line arm retains stop 6. D2 continuous sensitivities keep the unprojected real-valued commands while the simulator rounds release up to a second. The clock-only table and MLP choose among the five fixed grid points in every menu to exclude live own-gap information.

Core and background Y use (2 × wait + ride) / passengers, including passengers unfinished at the horizon. Y_all divides the sum of exact integer passenger-second numerators by the sum of both passenger counts in each episode. We average seeds within a day-cell, then cells within each day, then days equally. JSON passenger_pooled_Y_all also pools counts across the entire stratum. All contrasts subtract costs on identical traffic days and cells before averaging. Intervals are two-sided Student t limits over 8 or 16 whole days, 95% unless marked 90%. They condition on the frozen training seeds. No multiplicity adjustment is applied to these development diagnostics.

## P2-3E-01 and training provenance

**PASS** · The fail-closed preflight checked the exact canonical contract `e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300` and bound training metadata before loading frozen weights. The fixed day 11001 paired output digest is `149498777bc2c9e323ba917d57208f5bcde77ed0e05c99d4fcb53d69668154fd`. All 60 original checkpoint digests and the Pilot report digest `885829f0a77fdfd90008344915e3445cc6f012880196a541f4a08b45c28a2d59` remain unchanged. Token selection ranks absolute offsets independently by line. Pooling uses the minimum signed offset across valid tokens. The seven requested compatibility cases and the signed pooling fixture are in the Pilot tests.

Frozen Pilot 1C policies retain their original training and selection histories, including the original online and validation days where applicable. New tuning and fitting use only the 48 assigned OFFLINE days and 32 VAL_P3 days, two complete validation factorials. No fresh outcomes are used for fitting. In-support fitting uses seed 42. Frozen portfolio means use 42, 43 and 44.

### Offline pricing and classical gains

D1 evaluates all three families at seven prices on 48 assigned days. The matched column averages restricted and live costs. The s5fix versions restore the published flexible share at the final boarding stop. The beam uses three retained prefixes and a nominal equal-load follower response. The continuation comparator propagates the own-line holding heuristic.

| Price | L0_MPC_matched | L_MPC_matched | one_move_MPC | matched |
| --- | ---: | ---: | ---: | ---: |
| 0 | 777.86995 | 776.49896 | 777.86403 | 777.18446 |
| 0.25 | 777.80593 | 776.42700 | 777.73662 | 777.11646 |
| 1 | 777.72585 | 776.34379 | 777.69218 | 777.03482 |
| 4 | 777.43521 | 775.94721 | 777.67991 | 776.69121 |
| 8 | 777.36630 | 776.03861 | 777.59292 | 776.70246 |
| 16 | 777.94378 | 776.26451 | 777.92015 | 777.10414 |
| 32 | 779.06474 | 777.94816 | 779.61278 | 778.50645 |

D2 fits the projected laws over 1,200 OFFLINE episodes. Both command modes use the same winning parameters. The Laskaris adaptations use the sign that minimizes waiting triangles when printed signs conflict. The accessible [Wang and Jiang (2025) preview](https://www.sciencedirect.com/science/article/pii/S0378437125002006) omits the full equations. Its stop-specific gain arm is a documented Network B adaptation. Exact replication of that optimizer could not be verified.

| D2 rule | Parameter | Minimum offline core |
| --- | ---: | ---: |
| Daganzo_2009 | 0.1 | 792.54250 |
| Bartholdi_Eisenstein_2012 | 0.01 | 790.79752 |
| Laskaris_2018_merge | 2.0 | 784.76374 |
| Laskaris_2021_diverge | 1.0 | 784.62395 |
| Heterogeneous_2025 | [0.25, 1.0, 0.5, 0.25] | 785.85642 |

### Supervised controls

The compact trees use each original 48-day teacher archive. The inputs concatenate local features, per-quota valid count, first token, masked sum and signed minimum, and flattened action features. Histogram boosting predicts the teacher menu index, with invalid actions excluded at deployment. Depth is capped at four with at most 12 leaves. The exported batch-one traversal was compared with sklearn logits. The in-support networks train for 3,000 AdamW updates with batches of 256 and cosine decay from 0.001 to 0.0001. Each matching p4 teacher runs all 48 assigned days in every layout. Selection minimizes equal-weight validation core cost over the training layouts, averaging both masks for dropout.

| Student | Training rows | Rounds or steps | Validation core by candidate |
| --- | ---: | ---: | ---: |
| GBDT_MPC_student_L0 | 21504 | 20 | 20 → 777.91155, 50 → 777.99612 |
| GBDT_MPC_student_L1 | 21504 | 20 | 20 → 778.18159, 50 → 779.46340 |
| BC_insupport_L0 | 107520 | 3000 | 1500 → 821.73431, 3000 → 820.93932 |
| BC_insupport_L1 | 107520 | 3000 | 1500 → 821.48315, 3000 → 820.76950 |
| BC_drop_insupport | 107520 | 3000 | 1500 → 821.71885, 3000 → 821.19097 |

## Phase 3 release decisions

All gains use restricted minus live core cost. Shuffle effects use shuffled minus live. Mechanism release requires positive broad gain and positive stressed shuffle cost on each block. BC uses the three-seed mean within each day-cell. The individual seed decisions below expose sensitivity to initialization.

| Days | MPC gain | MPC stress shuffle | Mechanism | BC gain | BC − MPC | One p4 − BC | One p8 − BC | BC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block 1 | 1.938 [1.473, 2.403] | 9.156 [6.009, 12.302] | PASS | 1.917 [1.227, 2.607] | 0.407 [0.069, 0.745] | 1.497 [0.375, 2.618] | 1.522 [0.457, 2.587] | PASS |
| Block 2 | 2.392 [1.695, 3.090] | 9.436 [6.380, 12.492] | PASS | 2.037 [1.386, 2.689] | 0.290 [0.056, 0.524] | 1.586 [0.867, 2.304] | 1.725 [1.096, 2.354] | PASS |
| Pooled | 2.165 [1.779, 2.551] | 9.296 [7.384, 11.207] | PASS | 1.977 [1.563, 2.391] | 0.349 [0.167, 0.531] | 1.541 [0.961, 2.122] | 1.623 [1.082, 2.165] | PASS |

BC requires positive broad gain, broad loss at most 1 s versus full p4 and a strictly lower broad cost than **both** one-move rivals. Let M be the stressed L0 p4 minus live p4 gain. The raw margin is BC L0 minus BC L1 minus 0.8 M. The common-reference margin substitutes L0 p4 for BC L0. Each margin must be nonnegative over the two stress cells pooled within the block. The JSON also gives broad and individual stress margins.

For each cell the maximum acceptable harm is 5 s in either cohort and 0.10 percentage points of completion in either cohort. The comparison set follows Pilot 1C and adds the p8 one-move rival. It includes L0 and live p4, both one-move arms and own_skip6. A negative loss favors BC. These are point-estimate screens. Both blocks must pass.

| Block / seed | Stress raw | Stress common | Max core loss | Max bg loss | Max core pp | Max bg pp | Failed checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block 1 / mean | 1.133 [0.093, 2.172] | 0.877 [-0.327, 2.082] | 1.5633 | 1.4730 | -0.0000 | 0.0338 | none |
| Block 1 / 42 | 2.090 [0.227, 3.952] | 1.111 [0.627, 1.596] | 1.6713 | 0.8666 | -0.0000 | 0.0289 | none |
| Block 1 / 43 | 1.490 [0.499, 2.481] | 0.961 [-0.541, 2.463] | 1.5624 | 1.6701 | -0.0000 | 0.0289 | none |
| Block 1 / 44 | -0.182 [-1.759, 1.395] | 0.559 [-1.459, 2.577] | 2.1553 | 1.8822 | -0.0000 | 0.0434 | raw |
| Block 2 / mean | 0.552 [-0.652, 1.757] | 0.609 [-1.136, 2.355] | 1.2822 | 2.9890 | -0.0000 | 0.0289 | none |
| Block 2 / 42 | 1.772 [0.615, 2.930] | 1.498 [0.023, 2.973] | 0.5831 | 3.0167 | -0.0000 | 0.0289 | none |
| Block 2 / 43 | 0.080 [-1.839, 2.000] | 0.021 [-2.236, 2.278] | 2.3638 | 3.3597 | -0.0000 | 0.0289 | none |
| Block 2 / 44 | -0.195 [-1.858, 1.467] | 0.309 [-1.457, 2.075] | 1.6804 | 2.6270 | -0.0000 | 0.0434 | raw |
| Pooled / mean | 0.842 [0.132, 1.553] | 0.743 [-0.183, 1.670] | 1.1831 | 2.1994 | -0.0000 | 0.0313 | none |
| Pooled / 42 | 1.931 [0.972, 2.890] | 1.305 [0.620, 1.989] | 0.9283 | 1.9319 | -0.0000 | 0.0289 | none |
| Pooled / 43 | 0.785 [-0.232, 1.803] | 0.491 [-0.717, 1.700] | 1.2118 | 2.4856 | -0.0000 | 0.0289 | none |
| Pooled / 44 | -0.189 [-1.187, 0.809] | 0.434 [-0.736, 1.604] | 1.9178 | 2.2546 | -0.0000 | 0.0362 | raw |

### Worst safeguards for the mean BC policy score

| Days | Loss | Worst value | Comparator | Cell |
| --- | ---: | ---: | ---: | ---: |
| Block 1 | core | 1.56335 | L_MPC_p4 | (600, 'sigma_120', 2.0, 1.0) |
| Block 1 | background | 1.47297 | L0_MPC_p4 | (600, 'sigma_75', 2.0, 1.0) |
| Block 1 | core_pp | -0.00000 | L0_MPC_p4 | (360, 'sigma_45', 0.5, 0.6) |
| Block 1 | background_pp | 0.03376 | own_skip6 | (600, 'sigma_75', 2.0, 0.6) |
| Block 2 | core | 1.28223 | L_MPC_p4 | (600, 'sigma_120', 0.5, 1.0) |
| Block 2 | background | 2.98900 | L0_MPC_p4 | (600, 'sigma_120', 2.0, 1.0) |
| Block 2 | core_pp | -0.00000 | L0_MPC_p4 | (360, 'sigma_45', 0.5, 0.6) |
| Block 2 | background_pp | 0.02894 | L0_MPC_p4 | (600, 'sigma_75', 0.5, 0.6) |
| Pooled | core | 1.18309 | L_MPC_p4 | (600, 'sigma_75', 0.5, 1.0) |
| Pooled | background | 2.19942 | L0_MPC_p4 | (600, 'sigma_75', 2.0, 1.0) |
| Pooled | core_pp | -0.00000 | L0_MPC_p4 | (360, 'sigma_45', 0.5, 0.6) |
| Pooled | background_pp | 0.03135 | own_skip6 | (600, 'sigma_75', 2.0, 0.6) |

## Matched-origin placebo and causal channel interventions

Each recipient day pairs with the donor in the same ordinal position. The donor retains its independent shocks and passenger draws. Before simulation, each trip takes the recipient's scheduled dispatch time by bus ID. The donor runs the same live policy and, for BC, the same checkpoint. At time t only rival information from events strictly before t replaces the recipient's rival stream. The own history and all passenger service remain on the recipient. Both contrasts are in seconds per core passenger with 95% intervals.

| Days | Cells | Policy | Shuffled − live | Restricted − shuffled |
| --- | ---: | ---: | ---: | ---: |
| Block 1 | Broad | L_MPC_p4 | 3.121 [2.066, 4.175] | -1.183 [-2.006, -0.359] |
| Block 1 | Broad | BC_MPC_student_L1 | 3.065 [2.211, 3.919] | -1.148 [-2.089, -0.208] |
| Block 1 | Broad | BC_MPC_student_L1@42 | 3.087 [2.153, 4.021] | -1.056 [-2.117, 0.006] |
| Block 1 | Broad | BC_MPC_student_L1@43 | 3.124 [2.231, 4.016] | -1.140 [-2.163, -0.117] |
| Block 1 | Broad | BC_MPC_student_L1@44 | 2.985 [2.180, 3.790] | -1.250 [-2.252, -0.248] |
| Block 1 | Stressed | L_MPC_p4 | 9.156 [6.009, 12.302] | -3.050 [-4.421, -1.678] |
| Block 1 | Stressed | BC_MPC_student_L1 | 8.693 [5.997, 11.390] | -2.676 [-4.835, -0.517] |
| Block 1 | Stressed | BC_MPC_student_L1@42 | 8.361 [5.765, 10.957] | -1.386 [-4.040, 1.267] |
| Block 1 | Stressed | BC_MPC_student_L1@43 | 8.939 [6.178, 11.700] | -2.564 [-4.628, -0.500] |
| Block 1 | Stressed | BC_MPC_student_L1@44 | 8.781 [5.963, 11.599] | -4.078 [-6.757, -1.399] |
| Block 2 | Broad | L_MPC_p4 | 3.094 [2.264, 3.924] | -0.702 [-1.336, -0.068] |
| Block 2 | Broad | BC_MPC_student_L1 | 2.838 [2.037, 3.640] | -0.801 [-1.496, -0.106] |
| Block 2 | Broad | BC_MPC_student_L1@42 | 3.046 [2.302, 3.789] | -0.712 [-1.543, 0.119] |
| Block 2 | Broad | BC_MPC_student_L1@43 | 2.886 [2.097, 3.676] | -0.995 [-1.519, -0.470] |
| Block 2 | Broad | BC_MPC_student_L1@44 | 2.583 [1.664, 3.503] | -0.696 [-1.530, 0.138] |
| Block 2 | Stressed | L_MPC_p4 | 9.436 [6.380, 12.492] | -1.960 [-5.020, 1.101] |
| Block 2 | Stressed | BC_MPC_student_L1 | 8.731 [5.499, 11.962] | -2.197 [-4.401, 0.006] |
| Block 2 | Stressed | BC_MPC_student_L1@42 | 9.332 [5.915, 12.749] | -1.579 [-4.607, 1.449] |
| Block 2 | Stressed | BC_MPC_student_L1@43 | 8.743 [5.393, 12.093] | -2.682 [-4.395, -0.968] |
| Block 2 | Stressed | BC_MPC_student_L1@44 | 8.117 [4.672, 11.563] | -2.332 [-4.719, 0.056] |
| Pooled | Broad | L_MPC_p4 | 3.107 [2.523, 3.692] | -0.942 [-1.414, -0.471] |
| Pooled | Broad | BC_MPC_student_L1 | 2.952 [2.438, 3.466] | -0.975 [-1.493, -0.457] |
| Pooled | Broad | BC_MPC_student_L1@42 | 3.066 [2.546, 3.586] | -0.884 [-1.479, -0.289] |
| Pooled | Broad | BC_MPC_student_L1@43 | 3.005 [2.482, 3.528] | -1.067 [-1.569, -0.565] |
| Pooled | Broad | BC_MPC_student_L1@44 | 2.784 [2.241, 3.328] | -0.973 [-1.561, -0.385] |
| Pooled | Stressed | L_MPC_p4 | 9.296 [7.384, 11.207] | -2.505 [-3.995, -1.014] |
| Pooled | Stressed | BC_MPC_student_L1 | 8.712 [6.880, 10.544] | -2.437 [-3.786, -1.087] |
| Pooled | Stressed | BC_MPC_student_L1@42 | 8.846 [6.959, 10.734] | -1.483 [-3.236, 0.271] |
| Pooled | Stressed | BC_MPC_student_L1@43 | 8.841 [6.950, 10.732] | -2.623 [-3.791, -1.454] |
| Pooled | Stressed | BC_MPC_student_L1@44 | 8.449 [6.502, 10.396] | -3.205 [-4.840, -1.570] |

Rival load is imputed as unknown (−1), update age as zero, or both for ETA-only. The intervention applies to valid rival tokens after selection. Eligibility, conflict and the ETA-dependent cost prior remain available. Positive cost changes indicate harm from removing a channel.

| Days | Cells | No load − live | No age − live | ETA only − live |
| --- | ---: | ---: | ---: | ---: |
| Block 1 | Broad | -0.166 [-0.541, 0.208] | -0.304 [-0.478, -0.129] | -0.265 [-0.584, 0.055] |
| Block 1 | Stressed | -0.775 [-2.054, 0.505] | -1.210 [-2.290, -0.131] | -1.200 [-2.491, 0.092] |
| Block 2 | Broad | -0.175 [-0.338, -0.011] | -0.254 [-0.489, -0.018] | -0.232 [-0.545, 0.080] |
| Block 2 | Stressed | -1.381 [-2.396, -0.366] | -1.807 [-2.960, -0.654] | -2.211 [-3.568, -0.854] |
| Pooled | Broad | -0.171 [-0.348, 0.007] | -0.279 [-0.407, -0.150] | -0.249 [-0.443, -0.054] |
| Pooled | Stressed | -1.078 [-1.809, -0.348] | -1.509 [-2.216, -0.801] | -1.705 [-2.567, -0.844] |

### Additional live gains

| Days | Cells | GBDT_MPC_student_L1 | ArchB_L1 | ArchB_drop_L1 | RL1_hybrid | L_MPC_s5fix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block 1 | Broad | 1.127 [0.266, 1.987] | -0.104 [-0.565, 0.356] | 0.808 [0.348, 1.269] | 1.713 [1.046, 2.380] | 1.947 [1.489, 2.405] |
| Block 1 | Stressed | 5.339 [0.869, 9.808] | 0.146 [-1.884, 2.175] | 1.212 [-0.174, 2.598] | -5.115 [-8.133, -2.098] | 6.102 [4.060, 8.144] |
| Block 2 | Broad | 1.267 [0.535, 2.000] | -0.262 [-0.821, 0.298] | 1.335 [0.888, 1.783] | 2.281 [1.554, 3.009] | 2.399 [1.708, 3.089] |
| Block 2 | Stressed | 5.490 [2.899, 8.082] | 0.220 [-1.137, 1.577] | 2.801 [1.094, 4.509] | -4.782 [-7.020, -2.544] | 7.468 [5.500, 9.435] |
| Pooled | Broad | 1.197 [0.703, 1.690] | -0.183 [-0.501, 0.136] | 1.072 [0.757, 1.387] | 1.997 [1.540, 2.455] | 2.173 [1.791, 2.554] |
| Pooled | Stressed | 5.415 [3.165, 7.665] | 0.183 [-0.880, 1.246] | 2.007 [0.954, 3.059] | -4.949 [-6.587, -3.310] | 6.785 [5.494, 8.075] |

## Layout controls

The five layouts use the same geometry. Coupled has 70% flexible demand and one berth. Flex four changes capacity to four berths. Captive one and captive four have no flexible demand. Split lanes adds independent lanes to captive four. The latter two are the uncoupled diagnostics. Captive one still has berth conflict. Each layout uses all 256 day-cells. Separate students use the matching p4 teacher on every layout. The shared student uses live teacher commands and samples the timetable mask with probability 0.5 per training row. Its two evaluations share one weight file.

Equivalence requires the entire paired 90% interval inside [−1, +1] s. The final two columns test the live gain and the same-policy shuffle effect separately. All 95% intervals and outcome summaries for each layout are in the JSON.

The two uncoupled layouts have distinct manifests in 256/256 day-cells. All six arms produced identical integer outcomes across these layouts. The paired intervals therefore repeat and provide no additional independent replication.

### Block 1

| Cells | Layout | Model | Live gain (90%) | Shuffle − live (90%) | Restricted − shuffle (95%) | Gain equiv. | Shuffle equiv. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad | coupled | BC_insupport_L1 | 1.697 [1.031, 2.363] | 3.026 [2.086, 3.965] | -1.329 [-1.984, -0.674] | HOLD | HOLD |
| Broad | coupled | BC_drop_insupport_L1 | 1.357 [0.779, 1.935] | 2.477 [1.801, 3.154] | -1.120 [-1.643, -0.597] | HOLD | HOLD |
| Broad | captive_four | BC_insupport_L1 | -0.431 [-0.633, -0.230] | -0.044 [-0.146, 0.058] | -0.387 [-0.660, -0.115] | PASS | PASS |
| Broad | captive_four | BC_drop_insupport_L1 | -0.077 [-0.283, 0.128] | 0.044 [-0.049, 0.137] | -0.121 [-0.358, 0.115] | PASS | PASS |
| Broad | captive_one | BC_insupport_L1 | -0.566 [-0.911, -0.221] | 0.056 [-0.076, 0.189] | -0.623 [-1.030, -0.215] | PASS | PASS |
| Broad | captive_one | BC_drop_insupport_L1 | -0.060 [-0.270, 0.149] | 0.091 [-0.073, 0.256] | -0.152 [-0.413, 0.110] | PASS | PASS |
| Broad | split_lanes | BC_insupport_L1 | -0.431 [-0.633, -0.230] | -0.044 [-0.146, 0.058] | -0.387 [-0.660, -0.115] | PASS | PASS |
| Broad | split_lanes | BC_drop_insupport_L1 | -0.077 [-0.283, 0.128] | 0.044 [-0.049, 0.137] | -0.121 [-0.358, 0.115] | PASS | PASS |
| Broad | flex_four | BC_insupport_L1 | 0.434 [-0.200, 1.068] | 1.898 [1.080, 2.717] | -1.465 [-2.212, -0.717] | HOLD | HOLD |
| Broad | flex_four | BC_drop_insupport_L1 | 0.346 [-0.108, 0.799] | 1.385 [0.777, 1.992] | -1.039 [-1.581, -0.497] | PASS | HOLD |
| Stressed | coupled | BC_insupport_L1 | 5.891 [4.043, 7.738] | 9.176 [6.132, 12.221] | -3.285 [-6.201, -0.370] | HOLD | HOLD |
| Stressed | coupled | BC_drop_insupport_L1 | 3.432 [1.688, 5.177] | 7.782 [5.675, 9.890] | -4.350 [-6.124, -2.576] | HOLD | HOLD |
| Stressed | captive_four | BC_insupport_L1 | -0.998 [-2.111, 0.114] | -0.446 [-1.418, 0.526] | -0.552 [-2.181, 1.077] | HOLD | HOLD |
| Stressed | captive_four | BC_drop_insupport_L1 | 0.114 [-0.307, 0.536] | 0.128 [-0.159, 0.416] | -0.014 [-0.650, 0.622] | PASS | PASS |
| Stressed | captive_one | BC_insupport_L1 | -1.375 [-2.522, -0.228] | 0.014 [-0.917, 0.944] | -1.388 [-2.579, -0.198] | HOLD | PASS |
| Stressed | captive_one | BC_drop_insupport_L1 | -0.593 [-1.625, 0.439] | -0.076 [-1.136, 0.983] | -0.517 [-1.890, 0.857] | HOLD | HOLD |
| Stressed | split_lanes | BC_insupport_L1 | -0.998 [-2.111, 0.114] | -0.446 [-1.418, 0.526] | -0.552 [-2.181, 1.077] | HOLD | HOLD |
| Stressed | split_lanes | BC_drop_insupport_L1 | 0.114 [-0.307, 0.536] | 0.128 [-0.159, 0.416] | -0.014 [-0.650, 0.622] | PASS | PASS |
| Stressed | flex_four | BC_insupport_L1 | 0.971 [-0.798, 2.739] | 4.493 [2.167, 6.819] | -3.522 [-6.581, -0.463] | HOLD | HOLD |
| Stressed | flex_four | BC_drop_insupport_L1 | -0.564 [-2.043, 0.916] | 3.661 [1.952, 5.371] | -4.225 [-6.099, -2.351] | HOLD | HOLD |

### Block 2

| Cells | Layout | Model | Live gain (90%) | Shuffle − live (90%) | Restricted − shuffle (95%) | Gain equiv. | Shuffle equiv. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad | coupled | BC_insupport_L1 | 2.213 [1.746, 2.680] | 2.570 [1.960, 3.180] | -0.357 [-0.912, 0.198] | HOLD | HOLD |
| Broad | coupled | BC_drop_insupport_L1 | 1.728 [1.355, 2.101] | 2.322 [1.696, 2.948] | -0.594 [-1.122, -0.066] | HOLD | HOLD |
| Broad | captive_four | BC_insupport_L1 | -0.193 [-0.538, 0.152] | -0.041 [-0.131, 0.050] | -0.152 [-0.562, 0.257] | PASS | PASS |
| Broad | captive_four | BC_drop_insupport_L1 | -0.021 [-0.143, 0.101] | 0.016 [-0.096, 0.128] | -0.037 [-0.267, 0.193] | PASS | PASS |
| Broad | captive_one | BC_insupport_L1 | 0.072 [-0.271, 0.414] | 0.218 [0.082, 0.353] | -0.146 [-0.489, 0.197] | PASS | PASS |
| Broad | captive_one | BC_drop_insupport_L1 | -0.049 [-0.213, 0.115] | 0.097 [-0.005, 0.199] | -0.146 [-0.376, 0.083] | PASS | PASS |
| Broad | split_lanes | BC_insupport_L1 | -0.193 [-0.538, 0.152] | -0.041 [-0.131, 0.050] | -0.152 [-0.562, 0.257] | PASS | PASS |
| Broad | split_lanes | BC_drop_insupport_L1 | -0.021 [-0.143, 0.101] | 0.016 [-0.096, 0.128] | -0.037 [-0.267, 0.193] | PASS | PASS |
| Broad | flex_four | BC_insupport_L1 | 1.003 [0.685, 1.322] | 1.558 [1.029, 2.087] | -0.555 [-1.047, -0.064] | HOLD | HOLD |
| Broad | flex_four | BC_drop_insupport_L1 | 0.683 [0.435, 0.931] | 1.284 [0.796, 1.772] | -0.601 [-0.998, -0.204] | PASS | HOLD |
| Stressed | coupled | BC_insupport_L1 | 7.328 [5.909, 8.747] | 8.058 [6.069, 10.048] | -0.731 [-2.299, 0.837] | HOLD | HOLD |
| Stressed | coupled | BC_drop_insupport_L1 | 5.826 [3.891, 7.760] | 6.616 [4.472, 8.760] | -0.791 [-2.284, 0.703] | HOLD | HOLD |
| Stressed | captive_four | BC_insupport_L1 | -0.694 [-2.744, 1.355] | -0.104 [-0.349, 0.141] | -0.590 [-3.274, 2.095] | HOLD | PASS |
| Stressed | captive_four | BC_drop_insupport_L1 | 0.052 [-0.356, 0.460] | -0.103 [-0.481, 0.275] | 0.155 [-0.657, 0.967] | PASS | PASS |
| Stressed | captive_one | BC_insupport_L1 | 0.673 [-0.335, 1.681] | 0.861 [-0.018, 1.741] | -0.188 [-1.838, 1.462] | HOLD | HOLD |
| Stressed | captive_one | BC_drop_insupport_L1 | -0.085 [-0.624, 0.453] | -0.005 [-0.367, 0.358] | -0.081 [-0.762, 0.601] | PASS | PASS |
| Stressed | split_lanes | BC_insupport_L1 | -0.694 [-2.744, 1.355] | -0.104 [-0.349, 0.141] | -0.590 [-3.274, 2.095] | HOLD | PASS |
| Stressed | split_lanes | BC_drop_insupport_L1 | 0.052 [-0.356, 0.460] | -0.103 [-0.481, 0.275] | 0.155 [-0.657, 0.967] | PASS | PASS |
| Stressed | flex_four | BC_insupport_L1 | 2.940 [1.330, 4.551] | 4.413 [2.670, 6.156] | -1.472 [-2.836, -0.109] | HOLD | HOLD |
| Stressed | flex_four | BC_drop_insupport_L1 | 2.098 [0.477, 3.720] | 3.219 [1.419, 5.019] | -1.120 [-2.560, 0.319] | HOLD | HOLD |

### Pooled

| Cells | Layout | Model | Live gain (90%) | Shuffle − live (90%) | Restricted − shuffle (95%) | Gain equiv. | Shuffle equiv. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad | coupled | BC_insupport_L1 | 1.955 [1.573, 2.337] | 2.798 [2.287, 3.309] | -0.843 [-1.303, -0.383] | HOLD | HOLD |
| Broad | coupled | BC_drop_insupport_L1 | 1.542 [1.224, 1.861] | 2.399 [1.986, 2.813] | -0.857 [-1.212, -0.502] | HOLD | HOLD |
| Broad | captive_four | BC_insupport_L1 | -0.312 [-0.499, -0.126] | -0.042 [-0.103, 0.019] | -0.270 [-0.494, -0.046] | PASS | PASS |
| Broad | captive_four | BC_drop_insupport_L1 | -0.049 [-0.157, 0.058] | 0.030 [-0.035, 0.095] | -0.079 [-0.224, 0.066] | PASS | PASS |
| Broad | captive_one | BC_insupport_L1 | -0.247 [-0.508, 0.014] | 0.137 [0.045, 0.229] | -0.384 [-0.651, -0.118] | PASS | PASS |
| Broad | captive_one | BC_drop_insupport_L1 | -0.055 [-0.174, 0.064] | 0.094 [0.008, 0.181] | -0.149 [-0.301, 0.003] | PASS | PASS |
| Broad | split_lanes | BC_insupport_L1 | -0.312 [-0.499, -0.126] | -0.042 [-0.103, 0.019] | -0.270 [-0.494, -0.046] | PASS | PASS |
| Broad | split_lanes | BC_drop_insupport_L1 | -0.049 [-0.157, 0.058] | 0.030 [-0.035, 0.095] | -0.079 [-0.224, 0.066] | PASS | PASS |
| Broad | flex_four | BC_insupport_L1 | 0.718 [0.376, 1.061] | 1.728 [1.286, 2.171] | -1.010 [-1.473, -0.547] | HOLD | HOLD |
| Broad | flex_four | BC_drop_insupport_L1 | 0.515 [0.271, 0.758] | 1.334 [0.985, 1.684] | -0.820 [-1.136, -0.503] | PASS | HOLD |
| Stressed | coupled | BC_insupport_L1 | 6.609 [5.518, 7.700] | 8.617 [6.972, 10.263] | -2.008 [-3.612, -0.404] | HOLD | HOLD |
| Stressed | coupled | BC_drop_insupport_L1 | 4.629 [3.345, 5.913] | 7.199 [5.830, 8.569] | -2.570 [-3.977, -1.163] | HOLD | HOLD |
| Stressed | captive_four | BC_insupport_L1 | -0.846 [-1.891, 0.198] | -0.275 [-0.730, 0.179] | -0.571 [-1.938, 0.796] | HOLD | PASS |
| Stressed | captive_four | BC_drop_insupport_L1 | 0.083 [-0.179, 0.346] | 0.013 [-0.206, 0.231] | 0.071 [-0.381, 0.522] | PASS | PASS |
| Stressed | captive_one | BC_insupport_L1 | -0.351 [-1.176, 0.474] | 0.437 [-0.166, 1.041] | -0.788 [-1.734, 0.157] | HOLD | HOLD |
| Stressed | captive_one | BC_drop_insupport_L1 | -0.339 [-0.872, 0.194] | -0.041 [-0.541, 0.460] | -0.299 [-0.977, 0.380] | PASS | PASS |
| Stressed | split_lanes | BC_insupport_L1 | -0.846 [-1.891, 0.198] | -0.275 [-0.730, 0.179] | -0.571 [-1.938, 0.796] | HOLD | PASS |
| Stressed | split_lanes | BC_drop_insupport_L1 | 0.083 [-0.179, 0.346] | 0.013 [-0.206, 0.231] | 0.071 [-0.381, 0.522] | PASS | PASS |
| Stressed | flex_four | BC_insupport_L1 | 1.956 [0.797, 3.114] | 4.453 [3.154, 5.752] | -2.497 [-4.061, -0.934] | HOLD | HOLD |
| Stressed | flex_four | BC_drop_insupport_L1 | 0.767 [-0.384, 1.919] | 3.440 [2.326, 4.554] | -2.673 [-4.010, -1.335] | HOLD | HOLD |

## Pinned batch-one latency

CPU AMD Ryzen 9 7945HX with Radeon Graphics, logical CPU 29, one Torch thread. The analysis uses 30 independent interpreter starts collected sequentially after all Track 1 worker pools exited. Each timed one cold request and 3,000 warm requests per arm. Cell order and arm order are randomized. The six arms receive the same open-door states from own_skip6 across all 16 cells. Timing starts at observation reconstruction and ends at scalar action selection, excluding tape construction, model loading and simulation. Neural inference uses seed 42. Across the sampling loops, process CPU time was 93.188% of wall time. The remaining logical CPUs averaged 0.941% busy time. The benchmark CPU's SMT sibling averaged 0.189% busy time. These Linux counters include the simulation between requests. Affinity does not reserve a physical core.

**Measurement conditions.** All 30 starts met the CPU activity limits. Each required two seconds with at most 1% activity on the target CPU. Both before and during sampling, its sibling had to stay at or below 1% and the other logical CPUs at or below 1.5% on average. We repeated 30 whole starts due to external activity, keeping the day and randomization fixed. No timing value entered that decision. No other Track 1 worker ran during this series.

Warm percentiles pool 90,000 calls per method. Cold is the median first request across processes. A miss exceeds one second. The ratio averages 30 within-process p99 ratios to live p4. The two-sided 95% Student t upper limit must be below 1. All times are wall-clock milliseconds.

| Method | n | p50 | p95 | p99 | Max | Cold | Missed | p99 ratio [95%] | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L_MPC_p4 | 90000 | 0.3925 | 0.9824 | 1.1574 | 5.0449 | 1.0610 | 0 | 1.0000 [1.0000, 1.0000] | reference |
| L_MPC_s5fix | 90000 | 0.3925 | 0.9838 | 1.1666 | 34.1598 | 1.5172 | 0 | 1.0104 [0.9975, 1.0234] | HOLD |
| one_move_MPC_p8 | 90000 | 0.2778 | 0.3678 | 0.4245 | 6.3865 | 0.4023 | 0 | 0.3685 [0.3624, 0.3747] | PASS |
| BC_MPC_student_L1 | 90000 | 0.4152 | 0.5733 | 0.7728 | 7.1959 | 1.7965 | 0 | 0.6570 [0.6368, 0.6771] | PASS |
| GBDT_MPC_student_L1 | 90000 | 0.1614 | 0.2100 | 0.2554 | 1.7619 | 0.2588 | 0 | 0.2188 [0.2153, 0.2223] | PASS |
| Laskaris_2018_merge | 90000 | 0.0270 | 0.0505 | 0.0642 | 2.1065 | 0.0554 | 0 | 0.0555 [0.0547, 0.0564] | PASS |

## Native SUMO parity

Each engine recomputes commands from its own tracker. The comparison includes terminal visits and individual boarding, alighting, carrier and denial records. The independent fast run must reproduce the screen ledger.

**PASS** on 32/32 episodes with 35,840 visits and 143,360 passengers. Visit differences 0, passenger differences 0, metric differences 0, max |ΔY| 0.000000000. Premature departures 0, missed alightings 0, teleports 0, warnings 0.

| Day | H | Method | SUMO | Visits Δ | Passengers Δ | Core Y | ΔY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13001 | 360 | L_MPC_p4 | SUMO 1.25.0 | 0 | 0 | 623.13844 | 0.000000000 |
| 13001 | 360 | L_MPC_s5fix | SUMO 1.25.0 | 0 | 0 | 623.13844 | 0.000000000 |
| 13001 | 360 | one_move_MPC_p8 | SUMO 1.25.0 | 0 | 0 | 620.65656 | 0.000000000 |
| 13001 | 360 | Laskaris_2018_merge | SUMO 1.25.0 | 0 | 0 | 636.84125 | 0.000000000 |
| 13001 | 360 | BC_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 622.94719 | 0.000000000 |
| 13001 | 360 | GBDT_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 629.78344 | 0.000000000 |
| 13001 | 360 | ArchB_plain | SUMO 1.25.0 | 0 | 0 | 619.78531 | 0.000000000 |
| 13001 | 360 | ArchB_drop_L1 | SUMO 1.25.0 | 0 | 0 | 619.48719 | 0.000000000 |
| 13001 | 600 | L_MPC_p4 | SUMO 1.25.0 | 0 | 0 | 830.20990 | 0.000000000 |
| 13001 | 600 | L_MPC_s5fix | SUMO 1.25.0 | 0 | 0 | 830.20990 | 0.000000000 |
| 13001 | 600 | one_move_MPC_p8 | SUMO 1.25.0 | 0 | 0 | 833.01250 | 0.000000000 |
| 13001 | 600 | Laskaris_2018_merge | SUMO 1.25.0 | 0 | 0 | 838.01719 | 0.000000000 |
| 13001 | 600 | BC_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 830.06042 | 0.000000000 |
| 13001 | 600 | GBDT_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 831.99063 | 0.000000000 |
| 13001 | 600 | ArchB_plain | SUMO 1.25.0 | 0 | 0 | 825.78125 | 0.000000000 |
| 13001 | 600 | ArchB_drop_L1 | SUMO 1.25.0 | 0 | 0 | 827.97240 | 0.000000000 |
| 13002 | 360 | L_MPC_p4 | SUMO 1.25.0 | 0 | 0 | 614.54938 | 0.000000000 |
| 13002 | 360 | L_MPC_s5fix | SUMO 1.25.0 | 0 | 0 | 614.54938 | 0.000000000 |
| 13002 | 360 | one_move_MPC_p8 | SUMO 1.25.0 | 0 | 0 | 615.01281 | 0.000000000 |
| 13002 | 360 | Laskaris_2018_merge | SUMO 1.25.0 | 0 | 0 | 628.97594 | 0.000000000 |
| 13002 | 360 | BC_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 614.52625 | 0.000000000 |
| 13002 | 360 | GBDT_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 622.79281 | 0.000000000 |
| 13002 | 360 | ArchB_plain | SUMO 1.25.0 | 0 | 0 | 617.09687 | 0.000000000 |
| 13002 | 360 | ArchB_drop_L1 | SUMO 1.25.0 | 0 | 0 | 613.21687 | 0.000000000 |
| 13002 | 600 | L_MPC_p4 | SUMO 1.25.0 | 0 | 0 | 825.15260 | 0.000000000 |
| 13002 | 600 | L_MPC_s5fix | SUMO 1.25.0 | 0 | 0 | 825.15260 | 0.000000000 |
| 13002 | 600 | one_move_MPC_p8 | SUMO 1.25.0 | 0 | 0 | 824.49219 | 0.000000000 |
| 13002 | 600 | Laskaris_2018_merge | SUMO 1.25.0 | 0 | 0 | 825.02135 | 0.000000000 |
| 13002 | 600 | BC_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 824.12396 | 0.000000000 |
| 13002 | 600 | GBDT_MPC_student_L1 | SUMO 1.25.0 | 0 | 0 | 827.66719 | 0.000000000 |
| 13002 | 600 | ArchB_plain | SUMO 1.25.0 | 0 | 0 | 829.43177 | 0.000000000 |
| 13002 | 600 | ArchB_drop_L1 | SUMO 1.25.0 | 0 | 0 | 826.78490 | 0.000000000 |

## Full coupled outcomes

The column Δ is the paired core cost minus L_MPC_p4. Denials count rejected boarding attempts across both cohorts. R is the fraction completing the trip. The JSON includes denial counts by cohort, all paired contrasts, and seed-specific entries marked @42, @43 and @44.

### Block 1 · Broad

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 795.801 [787.206, 804.397] | 18.252 [12.871, 23.634] | 819.284 [812.501, 826.067] | 805.865 [801.714, 810.017] | 45.578 [33.310, 57.846] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.188 [24.010, 24.366] |
| own_skip6 | 795.908 [793.286, 798.531] | 18.359 [13.139, 23.580] | 828.191 [820.250, 836.133] | 809.744 [805.813, 813.675] | 25.852 [16.257, 35.446] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98325, 0.98939] | 25.331 [25.169, 25.493] |
| own_line_h_H (historical, stop 6) | 800.537 [797.779, 803.296] | 22.988 [17.842, 28.134] | 832.717 [824.911, 840.523] | 814.329 [810.419, 818.238] | 25.852 [16.257, 35.446] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98325, 0.98939] | 25.657 [25.484, 25.829] |
| schedule_adherence | 794.051 [791.305, 796.797] | 16.502 [10.706, 22.298] | 828.941 [820.242, 837.640] | 809.004 [804.699, 813.308] | 29.016 [19.665, 38.366] | 1.00000 [1.00000, 1.00000] | 0.98636 [0.98329, 0.98942] | 25.180 [25.066, 25.295] |
| dispatch_stagger_static | 799.352 [791.135, 807.570] | 21.803 [16.731, 26.875] | 824.469 [817.425, 831.512] | 810.117 [806.797, 813.436] | 46.164 [33.773, 58.555] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98326, 0.98942] | 24.567 [24.389, 24.746] |
| stop_phase_table | 798.097 [791.215, 804.979] | 20.548 [16.788, 24.308] | 823.841 [814.276, 833.406] | 809.130 [806.203, 812.058] | 46.898 [34.098, 59.699] | 1.00000 [1.00000, 1.00000] | 0.98633 [0.98324, 0.98941] | 24.668 [24.521, 24.814] |
| phase_only_student | 793.523 [785.837, 801.209] | 15.974 [11.646, 20.302] | 820.029 [811.701, 828.356] | 804.883 [802.223, 807.542] | 47.141 [34.526, 59.755] | 1.00000 [1.00000, 1.00000] | 0.98633 [0.98325, 0.98940] | 24.619 [24.479, 24.759] |
| analytic_optimal_hold | 789.648 [782.937, 796.359] | 12.099 [8.722, 15.476] | 818.253 [811.165, 825.340] | 801.907 [798.802, 805.013] | 37.484 [26.091, 48.877] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.294 [24.119, 24.468] |
| corridor_merge_pacing | 822.992 [814.471, 831.513] | 45.443 [39.019, 51.866] | 861.359 [854.849, 867.869] | 839.435 [832.793, 846.077] | 20.938 [10.640, 31.235] | 1.00000 [1.00000, 1.00000] | 0.98645 [0.98342, 0.98948] | 27.327 [26.967, 27.687] |
| L0_MPC_p4 | 779.487 [774.734, 784.240] | 1.938 [1.473, 2.403] | 816.932 [809.404, 824.460] | 795.535 [792.978, 798.091] | 29.430 [19.419, 39.440] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.723 [24.589, 24.856] |
| L_MPC_p4 | 777.549 [772.803, 782.295] | 0.000 [0.000, 0.000] | 816.144 [808.810, 823.479] | 794.090 [791.619, 796.561] | 26.789 [16.913, 36.665] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98327, 0.98936] | 24.715 [24.568, 24.862] |
| L0_MPC_p8 | 779.778 [775.479, 784.076] | 2.229 [1.497, 2.960] | 816.664 [809.282, 824.047] | 795.586 [793.046, 798.126] | 28.594 [18.618, 38.570] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98324, 0.98936] | 24.751 [24.604, 24.898] |
| one_move_MPC_p4 | 779.453 [774.912, 783.994] | 1.904 [0.832, 2.976] | 818.393 [811.045, 825.741] | 796.142 [793.152, 799.131] | 25.977 [16.147, 35.806] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98326, 0.98938] | 24.732 [24.557, 24.907] |
| one_move_MPC_p8 | 779.478 [774.975, 783.982] | 1.929 [0.883, 2.975] | 818.652 [811.214, 826.090] | 796.267 [793.314, 799.220] | 25.242 [15.567, 34.918] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98326, 0.98938] | 24.769 [24.587, 24.951] |
| L0_MPC_s5fix | 779.482 [774.734, 784.229] | 1.933 [1.468, 2.397] | 816.923 [809.394, 824.453] | 795.528 [792.975, 798.081] | 29.414 [19.410, 39.418] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.722 [24.589, 24.855] |
| L_MPC_s5fix | 777.535 [772.799, 782.270] | -0.015 [-0.033, 0.004] | 816.667 [809.282, 824.053] | 794.306 [791.841, 796.771] | 26.766 [16.866, 36.665] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98327, 0.98936] | 24.729 [24.584, 24.875] |
| one_move_MPC_nonzero_cont | 784.606 [781.070, 788.142] | 7.057 [4.790, 9.324] | 821.767 [814.537, 828.997] | 800.532 [797.629, 803.435] | 24.891 [14.737, 35.044] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98330, 0.98939] | 25.254 [25.158, 25.350] |
| beam_mpc_follower | 778.966 [774.783, 783.150] | 1.417 [0.483, 2.351] | 816.561 [808.694, 824.428] | 795.078 [792.049, 798.108] | 26.742 [17.037, 36.448] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.617 [24.438, 24.796] |
| L_MPC_p4_shuffled | 780.670 [775.543, 785.796] | 3.121 [2.066, 4.175] | 816.358 [809.000, 823.716] | 795.965 [793.307, 798.623] | 30.078 [20.089, 40.067] | 1.00000 [1.00000, 1.00000] | 0.98631 [0.98326, 0.98936] | 24.748 [24.596, 24.899] |
| Daganzo_2009 | 797.383 [788.928, 805.838] | 19.834 [14.743, 24.924] | 818.541 [811.551, 825.531] | 806.451 [802.697, 810.204] | 37.758 [26.641, 48.875] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.472 [24.262, 24.681] |
| Bartholdi_Eisenstein_2012 | 794.992 [787.047, 802.937] | 17.443 [12.691, 22.195] | 820.873 [813.791, 827.955] | 806.084 [802.860, 809.308] | 45.031 [32.852, 57.211] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.304 [24.128, 24.479] |
| Laskaris_2018_merge | 787.975 [782.829, 793.121] | 10.426 [7.703, 13.150] | 817.953 [810.735, 825.170] | 800.823 [797.920, 803.725] | 30.680 [20.388, 40.971] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.431 [24.255, 24.607] |
| Laskaris_2021_diverge | 787.674 [783.575, 791.773] | 10.125 [7.813, 12.437] | 817.606 [810.410, 824.801] | 800.502 [797.821, 803.183] | 27.109 [17.177, 37.041] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.552 [24.380, 24.724] |
| Heterogeneous_2025 (adapted) | 788.944 [783.702, 794.186] | 11.395 [8.780, 14.010] | 817.397 [809.947, 824.848] | 801.138 [798.392, 803.884] | 30.047 [20.083, 40.011] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.646 [24.432, 24.860] |
| Daganzo_2009_continuous | 797.440 [789.169, 805.710] | 19.890 [14.902, 24.879] | 819.293 [812.628, 825.959] | 806.805 [803.169, 810.442] | 37.422 [26.446, 48.398] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.485 [24.278, 24.692] |
| Bartholdi_Eisenstein_2012_continuous | 800.102 [792.402, 807.801] | 22.553 [17.843, 27.262] | 825.478 [818.603, 832.353] | 810.977 [807.802, 814.152] | 43.992 [31.649, 56.335] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.565 [24.391, 24.739] |
| Laskaris_2018_merge_continuous | 787.939 [782.800, 793.079] | 10.390 [7.607, 13.173] | 817.893 [810.703, 825.082] | 800.776 [797.856, 803.697] | 30.758 [20.616, 40.900] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.430 [24.255, 24.606] |
| Laskaris_2021_diverge_continuous | 787.648 [783.471, 791.824] | 10.099 [7.746, 12.452] | 817.517 [810.324, 824.710] | 800.449 [797.714, 803.184] | 27.242 [17.349, 37.135] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.550 [24.376, 24.724] |
| Heterogeneous_2025_continuous (adapted) | 789.345 [784.035, 794.656] | 11.796 [9.040, 14.552] | 817.746 [810.351, 825.140] | 801.517 [798.673, 804.360] | 30.055 [20.168, 39.942] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.655 [24.444, 24.867] |
| GBDT_MPC_student_L0 | 782.960 [778.664, 787.257] | 5.411 [3.771, 7.051] | 817.189 [808.692, 825.687] | 797.630 [794.699, 800.561] | 31.711 [22.191, 41.231] | 1.00000 [1.00000, 1.00000] | 0.98627 [0.98319, 0.98934] | 24.611 [24.467, 24.755] |
| GBDT_MPC_student_L1 | 781.834 [777.534, 786.133] | 4.285 [3.347, 5.222] | 816.721 [808.688, 824.753] | 796.785 [794.153, 799.417] | 31.344 [20.942, 41.745] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.561 [24.386, 24.736] |
| BC_MPC_student_L0 | 779.873 [775.499, 784.247] | 2.324 [1.436, 3.212] | 816.350 [808.907, 823.793] | 795.506 [792.984, 798.028] | 29.560 [19.916, 39.203] | 1.00000 [1.00000, 1.00000] | 0.98627 [0.98320, 0.98935] | 24.720 [24.574, 24.866] |
| BC_MPC_student_L1 | 777.956 [773.343, 782.570] | 0.407 [0.069, 0.745] | 815.896 [808.210, 823.583] | 794.216 [791.655, 796.778] | 26.685 [17.019, 36.351] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98323, 0.98936] | 24.697 [24.549, 24.846] |
| ArchB_L0 | 781.957 [777.379, 786.535] | 4.408 [3.550, 5.267] | 824.999 [818.653, 831.345] | 800.403 [797.943, 802.864] | 28.180 [17.972, 38.387] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98329, 0.98938] | 25.052 [24.939, 25.165] |
| ArchB_L1 | 782.062 [777.428, 786.695] | 4.513 [3.639, 5.386] | 830.297 [824.545, 836.050] | 802.734 [800.361, 805.107] | 27.349 [17.374, 37.324] | 1.00000 [1.00000, 1.00000] | 0.98633 [0.98327, 0.98939] | 25.252 [25.121, 25.384] |
| ArchB_plain | 781.447 [776.777, 786.116] | 3.897 [3.087, 4.708] | 833.655 [828.679, 838.631] | 803.822 [801.419, 806.225] | 35.758 [22.949, 48.567] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98323, 0.98937] | 25.185 [25.041, 25.330] |
| ArchB_drop_L0 | 781.744 [776.827, 786.661] | 4.195 [3.059, 5.331] | 825.700 [819.332, 832.069] | 800.583 [798.073, 803.093] | 27.951 [17.294, 38.607] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98327, 0.98941] | 25.209 [25.093, 25.325] |
| ArchB_drop_L1 | 780.936 [775.995, 785.876] | 3.387 [2.346, 4.428] | 825.105 [818.769, 831.441] | 799.866 [797.526, 802.206] | 25.693 [15.424, 35.961] | 1.00000 [1.00000, 1.00000] | 0.98638 [0.98332, 0.98944] | 25.224 [25.095, 25.353] |
| RL0_hybrid | 809.122 [805.514, 812.730] | 31.573 [29.919, 33.227] | 856.186 [850.653, 861.719] | 829.292 [827.022, 831.563] | 45.992 [34.252, 57.732] | 1.00000 [1.00000, 1.00000] | 0.98642 [0.98340, 0.98944] | 26.043 [25.901, 26.185] |
| RL1_hybrid | 807.409 [803.820, 810.998] | 29.860 [28.123, 31.597] | 848.950 [842.225, 855.675] | 825.212 [823.015, 827.410] | 45.945 [34.199, 57.692] | 1.00000 [1.00000, 1.00000] | 0.98636 [0.98332, 0.98939] | 25.838 [25.699, 25.977] |
| BC_no_load | 777.790 [773.082, 782.498] | 0.241 [-0.151, 0.632] | 816.539 [808.961, 824.117] | 794.397 [791.925, 796.868] | 26.703 [16.617, 36.790] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98326, 0.98939] | 24.792 [24.672, 24.912] |
| BC_no_age | 777.653 [772.979, 782.326] | 0.104 [-0.184, 0.391] | 816.321 [808.716, 823.926] | 794.225 [791.738, 796.711] | 25.883 [16.010, 35.756] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98326, 0.98938] | 24.773 [24.641, 24.905] |
| BC_ETA_only | 777.692 [773.042, 782.342] | 0.143 [-0.168, 0.454] | 816.914 [809.134, 824.693] | 794.501 [791.900, 797.102] | 26.099 [15.975, 36.223] | 1.00000 [1.00000, 1.00000] | 0.98632 [0.98327, 0.98937] | 24.834 [24.717, 24.951] |
| BC_MPC_student_L1_shuffled | 781.022 [775.973, 786.070] | 3.472 [2.516, 4.429] | 816.100 [808.505, 823.694] | 796.055 [793.300, 798.810] | 30.021 [20.062, 39.979] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98324, 0.98936] | 24.720 [24.577, 24.863] |
| BC_insupport_L0 | 779.838 [775.017, 784.658] | 2.289 [1.472, 3.105] | 816.274 [808.638, 823.911] | 795.453 [792.779, 798.128] | 29.438 [19.621, 39.254] | 1.00000 [1.00000, 1.00000] | 0.98629 [0.98322, 0.98935] | 24.683 [24.536, 24.831] |
| BC_insupport_L1 | 778.141 [773.593, 782.689] | 0.592 [0.161, 1.023] | 816.082 [808.198, 823.966] | 794.401 [791.986, 796.817] | 27.102 [17.259, 36.944] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98324, 0.98936] | 24.653 [24.498, 24.808] |
| BC_drop_insupport_L0 | 779.807 [774.980, 784.634] | 2.258 [1.602, 2.914] | 816.192 [808.522, 823.861] | 795.400 [792.697, 798.104] | 29.156 [19.320, 38.993] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98329, 0.98939] | 24.648 [24.496, 24.801] |
| BC_drop_insupport_L1 | 778.450 [773.899, 783.001] | 0.901 [0.405, 1.397] | 816.102 [808.050, 824.155] | 794.587 [791.974, 797.200] | 27.766 [18.057, 37.474] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98329, 0.98939] | 24.636 [24.479, 24.793] |
| BC_insupport_L1_shuffled | 781.167 [776.202, 786.131] | 3.618 [2.497, 4.738] | 816.088 [808.369, 823.807] | 796.133 [793.407, 798.859] | 30.031 [20.145, 39.917] | 1.00000 [1.00000, 1.00000] | 0.98630 [0.98324, 0.98936] | 24.676 [24.518, 24.834] |
| BC_drop_insupport_L1_shuffled | 780.927 [776.129, 785.725] | 3.378 [2.391, 4.365] | 816.196 [808.320, 824.071] | 796.042 [793.392, 798.692] | 30.094 [20.210, 39.977] | 1.00000 [1.00000, 1.00000] | 0.98634 [0.98329, 0.98939] | 24.652 [24.490, 24.815] |

### Block 1 · Stressed

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 756.991 [739.941, 774.040] | 44.161 [33.761, 54.562] | 754.717 [751.669, 757.764] | 756.016 [745.672, 766.360] | 200.000 [152.503, 247.497] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.648 [25.421, 25.874] |
| own_skip6 | 727.921 [721.287, 734.556] | 15.092 [8.639, 21.545] | 753.444 [747.206, 759.682] | 738.859 [733.618, 744.101] | 111.125 [76.225, 146.025] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.586 [26.352, 26.819] |
| own_line_h_H (historical, stop 6) | 730.619 [723.897, 737.342] | 17.790 [11.573, 24.007] | 755.833 [749.513, 762.152] | 741.425 [736.106, 746.745] | 111.125 [76.225, 146.025] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.844 [26.592, 27.096] |
| schedule_adherence | 730.322 [722.066, 738.577] | 17.492 [9.707, 25.278] | 754.513 [749.728, 759.298] | 740.689 [735.596, 745.783] | 127.375 [92.271, 162.479] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.260 [26.073, 26.446] |
| dispatch_stagger_static | 756.998 [740.177, 773.818] | 44.169 [33.542, 54.795] | 756.580 [752.441, 760.719] | 756.819 [747.202, 766.435] | 202.500 [152.982, 252.018] | 1.00000 [1.00000, 1.00000] | 0.99048 [0.98837, 0.99258] | 25.983 [25.752, 26.213] |
| stop_phase_table | 754.729 [737.492, 771.965] | 41.900 [31.748, 52.051] | 753.832 [750.083, 757.581] | 754.344 [744.581, 764.108] | 207.562 [152.702, 262.423] | 1.00000 [1.00000, 1.00000] | 0.99048 [0.98837, 0.99258] | 26.077 [25.869, 26.285] |
| phase_only_student | 752.928 [735.260, 770.596] | 40.099 [29.800, 50.397] | 753.964 [748.935, 758.993] | 753.372 [743.370, 763.374] | 207.188 [153.206, 261.169] | 1.00000 [1.00000, 1.00000] | 0.99048 [0.98837, 0.99258] | 26.330 [26.144, 26.517] |
| analytic_optimal_hold | 739.668 [725.830, 753.505] | 26.838 [20.243, 33.434] | 752.525 [749.679, 755.370] | 745.178 [737.009, 753.346] | 156.562 [112.202, 200.923] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.756 [25.529, 25.982] |
| corridor_merge_pacing | 737.741 [728.382, 747.100] | 24.912 [19.410, 30.414] | 779.693 [766.963, 792.422] | 755.720 [745.409, 766.032] | 84.500 [47.522, 121.478] | 1.00000 [1.00000, 1.00000] | 0.99056 [0.98848, 0.99264] | 28.732 [28.439, 29.024] |
| L0_MPC_p4 | 718.935 [707.236, 730.634] | 6.106 [4.045, 8.166] | 746.396 [740.979, 751.812] | 730.704 [722.742, 738.666] | 122.438 [82.029, 162.846] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.253 [26.079, 26.428] |
| L_MPC_p4 | 712.829 [702.533, 723.126] | 0.000 [0.000, 0.000] | 745.267 [739.601, 750.932] | 726.731 [719.448, 734.014] | 105.438 [67.979, 142.896] | 1.00000 [1.00000, 1.00000] | 0.99043 [0.98842, 0.99245] | 26.349 [26.201, 26.497] |
| L0_MPC_p8 | 719.086 [708.552, 729.620] | 6.256 [3.873, 8.639] | 745.920 [740.433, 751.407] | 730.586 [723.139, 738.034] | 120.188 [80.474, 159.901] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.238 [26.037, 26.439] |
| one_move_MPC_p4 | 713.638 [703.758, 723.518] | 0.808 [-2.672, 4.289] | 748.983 [744.441, 753.525] | 728.786 [721.920, 735.652] | 98.750 [61.928, 135.572] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.418 [26.221, 26.616] |
| one_move_MPC_p8 | 713.638 [703.739, 723.536] | 0.809 [-2.661, 4.278] | 748.916 [744.549, 753.282] | 728.757 [722.000, 735.514] | 96.750 [60.478, 133.022] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.439 [26.227, 26.652] |
| L0_MPC_s5fix | 718.891 [707.258, 730.525] | 6.062 [4.059, 8.065] | 746.392 [740.965, 751.820] | 730.678 [722.746, 738.610] | 122.312 [81.955, 162.670] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.252 [26.080, 26.425] |
| L_MPC_s5fix | 712.790 [702.521, 723.059] | -0.040 [-0.109, 0.030] | 746.227 [740.673, 751.780] | 727.120 [719.913, 734.326] | 105.250 [67.618, 142.882] | 1.00000 [1.00000, 1.00000] | 0.99043 [0.98842, 0.99245] | 26.374 [26.232, 26.516] |
| one_move_MPC_nonzero_cont | 713.836 [703.966, 723.705] | 1.006 [-0.890, 2.903] | 750.351 [744.760, 755.941] | 729.485 [722.454, 736.516] | 104.500 [66.351, 142.649] | 1.00000 [1.00000, 1.00000] | 0.99048 [0.98845, 0.99250] | 26.653 [26.517, 26.788] |
| beam_mpc_follower | 714.384 [704.964, 723.804] | 1.555 [-0.863, 3.973] | 746.838 [741.942, 751.733] | 728.293 [721.847, 734.739] | 103.750 [67.174, 140.326] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.237 [26.040, 26.435] |
| L_MPC_p4_shuffled | 721.985 [709.625, 734.345] | 9.156 [6.009, 12.302] | 746.612 [740.907, 752.318] | 732.540 [724.247, 740.832] | 128.000 [87.891, 168.109] | 1.00000 [1.00000, 1.00000] | 0.99043 [0.98842, 0.99245] | 26.446 [26.276, 26.616] |
| Daganzo_2009 | 751.544 [734.084, 769.004] | 38.714 [27.945, 49.484] | 753.220 [750.434, 756.006] | 752.262 [742.293, 762.231] | 165.688 [120.727, 210.648] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.000 [25.727, 26.273] |
| Bartholdi_Eisenstein_2012 | 754.656 [738.194, 771.118] | 41.826 [31.890, 51.763] | 754.005 [750.485, 757.524] | 754.377 [745.444, 763.310] | 197.250 [149.445, 245.055] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.725 [25.498, 25.952] |
| Laskaris_2018_merge | 731.096 [720.384, 741.808] | 18.267 [12.454, 24.079] | 750.828 [748.593, 753.064] | 739.553 [733.085, 746.020] | 122.562 [83.841, 161.284] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.935 [25.708, 26.163] |
| Laskaris_2021_diverge | 725.390 [717.858, 732.923] | 12.561 [7.656, 17.466] | 750.193 [747.637, 752.748] | 736.020 [731.314, 740.725] | 106.000 [69.744, 142.256] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.057 [25.836, 26.278] |
| Heterogeneous_2025 (adapted) | 729.524 [718.974, 740.074] | 16.695 [10.853, 22.536] | 750.450 [746.541, 754.358] | 738.492 [732.766, 744.218] | 127.000 [90.082, 163.918] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.156 [25.897, 26.414] |
| Daganzo_2009_continuous | 750.804 [734.170, 767.438] | 37.975 [27.918, 48.031] | 753.610 [750.464, 756.756] | 752.007 [742.137, 761.877] | 163.875 [119.756, 207.994] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.994 [25.720, 26.269] |
| Bartholdi_Eisenstein_2012_continuous | 755.312 [738.412, 772.212] | 42.483 [31.788, 53.178] | 756.737 [752.172, 761.301] | 755.923 [746.407, 765.438] | 193.875 [143.540, 244.210] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.924 [25.699, 26.150] |
| Laskaris_2018_merge_continuous | 731.036 [720.491, 741.580] | 18.206 [12.443, 23.970] | 750.864 [748.738, 752.991] | 739.534 [733.243, 745.824] | 122.750 [85.213, 160.287] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 25.934 [25.710, 26.159] |
| Laskaris_2021_diverge_continuous | 725.744 [718.026, 733.462] | 12.914 [8.224, 17.605] | 750.175 [747.702, 752.647] | 736.214 [731.425, 741.003] | 106.750 [71.552, 141.948] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.054 [25.828, 26.280] |
| Heterogeneous_2025_continuous (adapted) | 730.182 [719.566, 740.797] | 17.352 [11.367, 23.337] | 750.400 [746.909, 753.891] | 738.847 [732.973, 744.721] | 128.000 [90.509, 165.491] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.136 [25.875, 26.397] |
| GBDT_MPC_student_L0 | 725.397 [713.849, 736.946] | 12.568 [7.445, 17.690] | 746.919 [741.221, 752.617] | 734.621 [727.892, 741.350] | 130.812 [93.387, 168.238] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.151 [25.968, 26.333] |
| GBDT_MPC_student_L1 | 720.058 [709.215, 730.901] | 7.229 [5.216, 9.242] | 747.105 [742.928, 751.282] | 731.650 [724.808, 738.492] | 125.938 [85.463, 166.412] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.168 [26.000, 26.336] |
| BC_MPC_student_L0 | 719.191 [707.655, 730.726] | 6.361 [3.384, 9.338] | 745.298 [739.870, 750.726] | 730.380 [722.301, 738.458] | 123.271 [84.660, 161.881] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.225 [26.036, 26.415] |
| BC_MPC_student_L1 | 713.173 [702.764, 723.583] | 0.344 [-1.110, 1.798] | 744.914 [738.981, 750.847] | 726.777 [719.468, 734.085] | 104.667 [68.617, 140.716] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.305 [26.153, 26.457] |
| ArchB_L0 | 713.139 [702.508, 723.769] | 0.309 [-2.656, 3.275] | 760.094 [750.498, 769.690] | 733.262 [724.100, 742.424] | 111.354 [74.663, 148.046] | 1.00000 [1.00000, 1.00000] | 0.99046 [0.98839, 0.99253] | 27.144 [27.027, 27.260] |
| ArchB_L1 | 712.993 [703.389, 722.597] | 0.164 [-2.077, 2.405] | 762.897 [754.849, 770.946] | 734.380 [726.204, 742.557] | 103.042 [68.371, 137.712] | 1.00000 [1.00000, 1.00000] | 0.99046 [0.98839, 0.99254] | 27.165 [27.015, 27.315] |
| ArchB_plain | 712.569 [702.452, 722.686] | -0.260 [-3.065, 2.544] | 771.683 [760.118, 783.247] | 737.903 [728.113, 747.693] | 133.771 [90.260, 177.282] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 27.145 [27.007, 27.282] |
| ArchB_drop_L0 | 713.341 [702.286, 724.397] | 0.512 [-2.414, 3.439] | 758.833 [749.454, 768.212] | 732.838 [723.289, 742.387] | 111.438 [72.922, 149.953] | 1.00000 [1.00000, 1.00000] | 0.99052 [0.98843, 0.99261] | 27.146 [27.027, 27.264] |
| ArchB_drop_L1 | 712.129 [701.913, 722.346] | -0.700 [-2.961, 1.561] | 759.066 [749.636, 768.497] | 732.245 [723.167, 741.323] | 98.958 [61.560, 136.357] | 1.00000 [1.00000, 1.00000] | 0.99051 [0.98843, 0.99258] | 27.279 [27.137, 27.422] |
| RL0_hybrid | 748.515 [740.404, 756.627] | 35.686 [31.195, 40.177] | 788.521 [779.780, 797.261] | 765.660 [758.838, 772.483] | 190.854 [148.174, 233.534] | 1.00000 [1.00000, 1.00000] | 0.99051 [0.98843, 0.99258] | 27.576 [27.375, 27.777] |
| RL1_hybrid | 753.631 [742.954, 764.307] | 40.801 [36.455, 45.148] | 786.618 [780.812, 792.424] | 767.768 [761.137, 774.399] | 193.354 [147.407, 239.301] | 1.00000 [1.00000, 1.00000] | 0.99046 [0.98838, 0.99255] | 27.639 [27.456, 27.822] |
| BC_no_load | 712.399 [701.877, 722.920] | -0.431 [-1.451, 0.589] | 745.237 [738.892, 751.581] | 726.472 [719.003, 733.941] | 104.479 [66.052, 142.907] | 1.00000 [1.00000, 1.00000] | 0.99042 [0.98834, 0.99250] | 26.436 [26.300, 26.573] |
| BC_no_age | 711.963 [701.702, 722.225] | -0.866 [-1.598, -0.135] | 745.293 [738.762, 751.824] | 726.247 [718.976, 733.519] | 101.125 [63.988, 138.262] | 1.00000 [1.00000, 1.00000] | 0.99043 [0.98837, 0.99250] | 26.411 [26.270, 26.552] |
| BC_ETA_only | 711.974 [701.789, 722.159] | -0.856 [-1.862, 0.150] | 745.912 [739.440, 752.384] | 726.519 [719.241, 733.796] | 102.021 [63.702, 140.340] | 1.00000 [1.00000, 1.00000] | 0.99041 [0.98835, 0.99246] | 26.459 [26.325, 26.593] |
| BC_MPC_student_L1_shuffled | 721.867 [709.398, 734.335] | 9.037 [5.531, 12.544] | 745.667 [739.760, 751.573] | 732.067 [723.612, 740.522] | 127.312 [87.666, 166.959] | 1.00000 [1.00000, 1.00000] | 0.99041 [0.98835, 0.99246] | 26.382 [26.249, 26.514] |
| BC_insupport_L0 | 719.192 [707.026, 731.357] | 6.362 [4.007, 8.717] | 745.172 [739.986, 750.358] | 730.326 [722.308, 738.344] | 121.625 [82.539, 160.711] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.215 [26.032, 26.397] |
| BC_insupport_L1 | 713.301 [702.812, 723.790] | 0.471 [-0.230, 1.173] | 745.460 [739.841, 751.079] | 727.083 [720.099, 734.068] | 106.125 [68.789, 143.461] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.264 [26.103, 26.425] |
| BC_drop_insupport_L0 | 717.315 [705.695, 728.935] | 4.486 [2.201, 6.771] | 744.384 [738.766, 750.003] | 728.916 [720.822, 737.010] | 117.000 [78.132, 155.868] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.275 [26.099, 26.450] |
| BC_drop_insupport_L1 | 713.883 [703.850, 723.915] | 1.053 [0.338, 1.768] | 745.363 [739.577, 751.148] | 727.374 [720.447, 734.301] | 109.250 [72.268, 146.232] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.258 [26.091, 26.425] |
| BC_insupport_L1_shuffled | 722.477 [710.049, 734.905] | 9.648 [5.612, 13.684] | 746.583 [740.734, 752.433] | 732.808 [724.618, 740.998] | 127.750 [88.489, 167.011] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.331 [26.167, 26.496] |
| BC_drop_insupport_L1_shuffled | 721.665 [710.001, 733.329] | 8.836 [6.120, 11.552] | 745.884 [740.439, 751.330] | 732.045 [724.219, 739.870] | 126.688 [87.549, 165.826] | 1.00000 [1.00000, 1.00000] | 0.99039 [0.98832, 0.99246] | 26.308 [26.135, 26.481] |

### Block 2 · Broad

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 790.693 [784.963, 796.424] | 13.135 [9.311, 16.960] | 820.922 [814.826, 827.018] | 803.648 [800.023, 807.274] | 38.125 [24.858, 51.392] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.186 [24.039, 24.333] |
| own_skip6 | 793.755 [789.170, 798.341] | 16.197 [13.352, 19.042] | 832.292 [823.709, 840.876] | 810.271 [804.460, 816.083] | 23.109 [11.827, 34.391] | 1.00000 [1.00000, 1.00000] | 0.98422 [0.97976, 0.98867] | 25.292 [25.189, 25.395] |
| own_line_h_H (historical, stop 6) | 798.401 [793.827, 802.975] | 20.843 [18.047, 23.638] | 836.689 [828.237, 845.141] | 814.810 [809.070, 820.550] | 23.109 [11.827, 34.391] | 1.00000 [1.00000, 1.00000] | 0.98422 [0.97976, 0.98867] | 25.617 [25.509, 25.724] |
| schedule_adherence | 791.044 [786.740, 795.347] | 13.485 [11.021, 15.950] | 832.787 [824.267, 841.307] | 808.934 [803.313, 814.555] | 25.375 [14.020, 36.730] | 1.00000 [1.00000, 1.00000] | 0.98422 [0.97976, 0.98867] | 25.157 [25.077, 25.237] |
| dispatch_stagger_static | 794.447 [789.178, 799.716] | 16.889 [13.772, 20.005] | 826.751 [819.953, 833.549] | 808.291 [804.572, 812.011] | 39.078 [25.603, 52.553] | 1.00000 [1.00000, 1.00000] | 0.98419 [0.97971, 0.98867] | 24.566 [24.421, 24.712] |
| stop_phase_table | 794.118 [789.539, 798.697] | 16.560 [14.639, 18.480] | 827.576 [817.519, 837.633] | 808.457 [803.281, 813.634] | 40.062 [28.025, 52.100] | 1.00000 [1.00000, 1.00000] | 0.98417 [0.97968, 0.98867] | 24.609 [24.493, 24.725] |
| phase_only_student | 790.711 [786.050, 795.373] | 13.153 [11.279, 15.027] | 823.692 [814.962, 832.422] | 804.846 [800.431, 809.261] | 40.812 [28.658, 52.967] | 1.00000 [1.00000, 1.00000] | 0.98421 [0.97975, 0.98867] | 24.567 [24.457, 24.678] |
| analytic_optimal_hold | 784.574 [780.235, 788.913] | 7.016 [4.293, 9.738] | 820.074 [813.685, 826.463] | 799.788 [796.438, 803.139] | 30.750 [18.362, 43.138] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.288 [24.151, 24.426] |
| corridor_merge_pacing | 824.108 [819.210, 829.005] | 46.549 [41.203, 51.895] | 866.593 [862.396, 870.789] | 842.315 [839.082, 845.549] | 18.656 [6.027, 31.286] | 1.00000 [1.00000, 1.00000] | 0.98437 [0.98002, 0.98872] | 27.326 [27.067, 27.584] |
| L0_MPC_p4 | 779.950 [775.579, 784.322] | 2.392 [1.695, 3.090] | 821.002 [813.625, 828.380] | 797.544 [793.304, 801.785] | 27.031 [15.330, 38.733] | 1.00000 [1.00000, 1.00000] | 0.98416 [0.97966, 0.98865] | 24.602 [24.486, 24.717] |
| L_MPC_p4 | 777.558 [773.710, 781.407] | 0.000 [0.000, 0.000] | 820.807 [813.224, 828.391] | 796.094 [791.925, 800.262] | 24.148 [12.852, 35.445] | 1.00000 [1.00000, 1.00000] | 0.98414 [0.97960, 0.98867] | 24.598 [24.479, 24.717] |
| L0_MPC_p8 | 779.957 [775.574, 784.340] | 2.399 [1.679, 3.119] | 821.024 [813.565, 828.484] | 797.557 [793.269, 801.846] | 26.477 [14.704, 38.249] | 1.00000 [1.00000, 1.00000] | 0.98416 [0.97966, 0.98865] | 24.632 [24.516, 24.747] |
| one_move_MPC_p4 | 779.434 [775.560, 783.308] | 1.876 [0.965, 2.787] | 821.620 [814.372, 828.869] | 797.514 [793.195, 801.833] | 23.516 [12.377, 34.654] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.595 [24.457, 24.732] |
| one_move_MPC_p8 | 779.573 [775.932, 783.215] | 2.015 [1.189, 2.842] | 821.913 [814.605, 829.221] | 797.719 [793.522, 801.916] | 22.883 [11.570, 34.196] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.643 [24.508, 24.778] |
| L0_MPC_s5fix | 779.950 [775.579, 784.322] | 2.392 [1.695, 3.090] | 821.014 [813.652, 828.375] | 797.549 [793.310, 801.788] | 27.031 [15.330, 38.733] | 1.00000 [1.00000, 1.00000] | 0.98416 [0.97966, 0.98865] | 24.602 [24.486, 24.718] |
| L_MPC_s5fix | 777.552 [773.690, 781.413] | -0.007 [-0.020, 0.007] | 821.289 [813.666, 828.913] | 796.296 [792.113, 800.480] | 24.141 [12.853, 35.429] | 1.00000 [1.00000, 1.00000] | 0.98414 [0.97960, 0.98867] | 24.612 [24.492, 24.732] |
| one_move_MPC_nonzero_cont | 785.272 [781.824, 788.719] | 7.714 [6.140, 9.287] | 826.511 [818.839, 834.182] | 802.946 [798.400, 807.491] | 22.039 [10.249, 33.829] | 1.00000 [1.00000, 1.00000] | 0.98421 [0.97975, 0.98867] | 25.118 [25.009, 25.228] |
| beam_mpc_follower | 778.942 [774.864, 783.020] | 1.384 [0.488, 2.279] | 820.766 [813.199, 828.332] | 796.866 [792.366, 801.367] | 24.398 [13.223, 35.574] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.521 [24.383, 24.659] |
| L_MPC_p4_shuffled | 780.653 [776.283, 785.023] | 3.094 [2.264, 3.924] | 821.374 [813.629, 829.119] | 798.105 [793.892, 802.317] | 27.055 [15.780, 38.329] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97962, 0.98867] | 24.633 [24.518, 24.747] |
| Daganzo_2009 | 791.049 [786.180, 795.918] | 13.491 [10.775, 16.207] | 820.937 [814.288, 827.587] | 803.858 [799.947, 807.769] | 31.750 [20.130, 43.370] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.449 [24.304, 24.593] |
| Bartholdi_Eisenstein_2012 | 790.215 [785.084, 795.346] | 12.657 [9.442, 15.871] | 823.747 [817.315, 830.179] | 804.586 [800.963, 808.209] | 37.836 [24.438, 51.233] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.297 [24.158, 24.436] |
| Laskaris_2018_merge | 783.159 [779.162, 787.156] | 5.601 [3.931, 7.271] | 819.728 [813.045, 826.412] | 798.832 [794.825, 802.838] | 25.836 [14.241, 37.431] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.421 [24.291, 24.551] |
| Laskaris_2021_diverge | 783.587 [779.610, 787.565] | 6.029 [4.161, 7.897] | 819.477 [812.372, 826.581] | 798.968 [794.563, 803.373] | 23.602 [12.440, 34.764] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.538 [24.416, 24.661] |
| Heterogeneous_2025 (adapted) | 784.536 [780.692, 788.379] | 6.977 [5.549, 8.406] | 820.127 [813.036, 827.218] | 799.789 [795.509, 804.069] | 25.227 [14.007, 36.446] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.633 [24.484, 24.782] |
| Daganzo_2009_continuous | 791.406 [786.580, 796.232] | 13.848 [11.268, 16.428] | 821.640 [815.402, 827.877] | 804.363 [800.595, 808.131] | 31.859 [20.136, 43.583] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.466 [24.322, 24.610] |
| Bartholdi_Eisenstein_2012_continuous | 795.517 [790.251, 800.783] | 17.959 [14.914, 21.003] | 828.016 [821.108, 834.925] | 809.445 [805.615, 813.276] | 36.859 [23.491, 50.228] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.565 [24.426, 24.705] |
| Laskaris_2018_merge_continuous | 783.186 [779.305, 787.068] | 5.628 [3.933, 7.324] | 819.714 [813.003, 826.426] | 798.841 [794.922, 802.761] | 26.062 [14.384, 37.741] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.421 [24.292, 24.550] |
| Laskaris_2021_diverge_continuous | 783.523 [779.505, 787.540] | 5.964 [4.099, 7.830] | 819.579 [812.558, 826.601] | 798.976 [794.544, 803.407] | 23.617 [12.628, 34.607] | 1.00000 [1.00000, 1.00000] | 0.98411 [0.97957, 0.98866] | 24.536 [24.414, 24.658] |
| Heterogeneous_2025_continuous (adapted) | 784.772 [780.923, 788.620] | 7.213 [5.683, 8.743] | 820.470 [813.427, 827.513] | 800.071 [795.810, 804.332] | 25.172 [13.906, 36.438] | 1.00000 [1.00000, 1.00000] | 0.98412 [0.97959, 0.98866] | 24.642 [24.493, 24.791] |
| GBDT_MPC_student_L0 | 781.547 [776.967, 786.127] | 3.989 [2.679, 5.298] | 821.366 [813.146, 829.586] | 798.612 [793.659, 803.566] | 27.414 [15.511, 39.317] | 1.00000 [1.00000, 1.00000] | 0.98416 [0.97966, 0.98865] | 24.531 [24.414, 24.648] |
| GBDT_MPC_student_L1 | 780.280 [776.207, 784.352] | 2.721 [1.598, 3.845] | 820.464 [812.687, 828.240] | 797.501 [793.027, 801.975] | 27.094 [15.155, 39.033] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97965, 0.98865] | 24.487 [24.358, 24.616] |
| BC_MPC_student_L0 | 779.886 [775.669, 784.103] | 2.328 [1.746, 2.909] | 820.807 [813.219, 828.395] | 797.423 [793.138, 801.709] | 26.849 [15.346, 38.351] | 1.00000 [1.00000, 1.00000] | 0.98416 [0.97967, 0.98865] | 24.593 [24.478, 24.708] |
| BC_MPC_student_L1 | 777.849 [774.075, 781.622] | 0.290 [0.056, 0.524] | 820.676 [812.869, 828.484] | 796.203 [791.983, 800.424] | 24.091 [12.883, 35.299] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97963, 0.98866] | 24.595 [24.475, 24.716] |
| ArchB_L0 | 781.260 [777.490, 785.029] | 3.702 [2.826, 4.577] | 830.059 [823.753, 836.365] | 802.174 [798.588, 805.759] | 25.385 [12.983, 37.788] | 1.00000 [1.00000, 1.00000] | 0.98419 [0.97970, 0.98868] | 25.033 [24.953, 25.114] |
| ArchB_L1 | 781.521 [777.872, 785.171] | 3.963 [2.691, 5.236] | 835.389 [829.576, 841.202] | 804.608 [801.382, 807.833] | 24.940 [12.009, 37.871] | 1.00000 [1.00000, 1.00000] | 0.98418 [0.97969, 0.98867] | 25.207 [25.119, 25.296] |
| ArchB_plain | 780.840 [777.136, 784.544] | 3.282 [2.384, 4.181] | 837.724 [833.956, 841.492] | 805.219 [802.281, 808.158] | 32.544 [17.395, 47.694] | 1.00000 [1.00000, 1.00000] | 0.98414 [0.97961, 0.98866] | 25.158 [25.053, 25.263] |
| ArchB_drop_L0 | 781.468 [777.458, 785.477] | 3.910 [2.436, 5.383] | 831.755 [824.903, 838.606] | 803.019 [799.105, 806.933] | 25.823 [13.608, 38.037] | 1.00000 [1.00000, 1.00000] | 0.98421 [0.97974, 0.98867] | 25.187 [25.107, 25.266] |
| ArchB_drop_L1 | 780.132 [776.273, 783.992] | 2.574 [1.163, 3.985] | 830.917 [824.211, 837.623] | 801.897 [798.246, 805.548] | 23.023 [10.504, 35.543] | 1.00000 [1.00000, 1.00000] | 0.98421 [0.97975, 0.98867] | 25.202 [25.112, 25.293] |
| RL0_hybrid | 806.935 [803.251, 810.620] | 29.377 [28.024, 30.730] | 860.145 [855.158, 865.132] | 829.739 [826.243, 833.235] | 40.578 [26.004, 55.152] | 1.00000 [1.00000, 1.00000] | 0.98435 [0.97998, 0.98872] | 26.036 [25.929, 26.143] |
| RL1_hybrid | 804.654 [800.903, 808.405] | 27.096 [25.855, 28.336] | 852.881 [846.114, 859.648] | 825.323 [821.082, 829.563] | 41.672 [28.029, 55.315] | 1.00000 [1.00000, 1.00000] | 0.98426 [0.97982, 0.98869] | 25.802 [25.692, 25.912] |
| BC_no_load | 777.674 [773.895, 781.453] | 0.116 [-0.107, 0.338] | 821.328 [813.482, 829.174] | 796.383 [792.151, 800.615] | 24.419 [13.072, 35.766] | 1.00000 [1.00000, 1.00000] | 0.98419 [0.97971, 0.98867] | 24.682 [24.574, 24.790] |
| BC_no_age | 777.595 [773.840, 781.350] | 0.037 [-0.188, 0.261] | 821.265 [813.387, 829.142] | 796.311 [792.117, 800.504] | 23.289 [11.832, 34.746] | 1.00000 [1.00000, 1.00000] | 0.98419 [0.97971, 0.98867] | 24.677 [24.565, 24.790] |
| BC_ETA_only | 777.616 [773.851, 781.381] | 0.058 [-0.260, 0.376] | 822.010 [814.020, 830.000] | 796.642 [792.377, 800.907] | 23.747 [12.187, 35.308] | 1.00000 [1.00000, 1.00000] | 0.98419 [0.97971, 0.98867] | 24.737 [24.627, 24.846] |
| BC_MPC_student_L1_shuffled | 780.687 [776.409, 784.965] | 3.129 [2.461, 3.797] | 821.221 [813.231, 829.211] | 798.059 [793.825, 802.292] | 27.107 [15.951, 38.262] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97963, 0.98866] | 24.621 [24.506, 24.736] |
| BC_insupport_L0 | 780.191 [775.906, 784.477] | 2.633 [2.028, 3.239] | 820.389 [812.593, 828.186] | 797.419 [793.062, 801.777] | 27.266 [15.812, 38.719] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97964, 0.98866] | 24.567 [24.450, 24.685] |
| BC_insupport_L1 | 777.978 [774.089, 781.867] | 0.420 [0.073, 0.767] | 820.336 [812.690, 827.981] | 796.132 [791.893, 800.370] | 24.648 [13.395, 35.902] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97964, 0.98866] | 24.557 [24.433, 24.680] |
| BC_drop_insupport_L0 | 779.881 [775.512, 784.250] | 2.323 [1.729, 2.917] | 821.140 [813.248, 829.033] | 797.564 [793.156, 801.972] | 27.078 [15.654, 38.502] | 1.00000 [1.00000, 1.00000] | 0.98415 [0.97965, 0.98864] | 24.551 [24.438, 24.664] |
| BC_drop_insupport_L1 | 778.153 [774.182, 782.125] | 0.595 [0.300, 0.890] | 820.483 [812.688, 828.277] | 796.295 [792.014, 800.575] | 24.922 [13.889, 35.955] | 1.00000 [1.00000, 1.00000] | 0.98418 [0.97970, 0.98866] | 24.555 [24.441, 24.669] |
| BC_insupport_L1_shuffled | 780.548 [776.172, 784.925] | 2.990 [2.269, 3.711] | 820.921 [812.940, 828.903] | 797.851 [793.453, 802.249] | 27.227 [15.839, 38.614] | 1.00000 [1.00000, 1.00000] | 0.98413 [0.97961, 0.98865] | 24.572 [24.456, 24.688] |
| BC_drop_insupport_L1_shuffled | 780.475 [775.955, 784.995] | 2.917 [2.076, 3.758] | 820.956 [812.914, 828.998] | 797.824 [793.400, 802.248] | 27.141 [15.970, 38.312] | 1.00000 [1.00000, 1.00000] | 0.98417 [0.97968, 0.98866] | 24.559 [24.444, 24.675] |

### Block 2 · Stressed

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 748.183 [740.028, 756.337] | 33.746 [27.036, 40.457] | 752.118 [748.272, 755.963] | 749.869 [744.543, 755.195] | 169.812 [121.103, 218.522] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.636 [25.467, 25.806] |
| own_skip6 | 725.507 [719.034, 731.980] | 11.071 [7.718, 14.423] | 753.414 [751.090, 755.738] | 737.467 [734.198, 740.736] | 97.625 [59.242, 136.008] | 1.00000 [1.00000, 1.00000] | 0.98839 [0.98479, 0.99199] | 26.518 [26.381, 26.655] |
| own_line_h_H (historical, stop 6) | 728.307 [721.835, 734.778] | 13.870 [10.571, 17.169] | 755.746 [753.440, 758.053] | 740.067 [736.784, 743.349] | 97.625 [59.242, 136.008] | 1.00000 [1.00000, 1.00000] | 0.98839 [0.98479, 0.99199] | 26.775 [26.632, 26.918] |
| schedule_adherence | 724.590 [717.043, 732.136] | 10.154 [7.380, 12.927] | 752.532 [751.324, 753.741] | 736.565 [732.254, 740.876] | 108.625 [69.711, 147.539] | 1.00000 [1.00000, 1.00000] | 0.98839 [0.98479, 0.99199] | 26.217 [26.103, 26.331] |
| dispatch_stagger_static | 748.888 [740.681, 757.094] | 34.452 [28.462, 40.441] | 754.736 [752.151, 757.320] | 751.394 [746.710, 756.079] | 172.938 [124.113, 221.762] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 25.971 [25.804, 26.139] |
| stop_phase_table | 747.115 [738.974, 755.257] | 32.679 [26.713, 38.646] | 754.717 [752.399, 757.034] | 750.373 [745.627, 755.119] | 177.000 [133.273, 220.727] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 26.024 [25.877, 26.170] |
| phase_only_student | 747.451 [740.455, 754.447] | 33.015 [28.656, 37.374] | 756.883 [755.034, 758.731] | 751.493 [747.517, 755.469] | 178.625 [132.684, 224.566] | 1.00000 [1.00000, 1.00000] | 0.98852 [0.98500, 0.99205] | 26.261 [26.130, 26.392] |
| analytic_optimal_hold | 731.739 [725.849, 737.629] | 17.303 [12.006, 22.599] | 749.879 [747.062, 752.696] | 739.513 [735.504, 743.523] | 131.562 [88.686, 174.439] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.739 [25.585, 25.894] |
| corridor_merge_pacing | 739.033 [733.606, 744.459] | 24.597 [18.911, 30.282] | 782.773 [772.527, 793.019] | 757.779 [752.859, 762.698] | 73.812 [30.822, 116.803] | 1.00000 [1.00000, 1.00000] | 0.98874 [0.98542, 0.99206] | 28.725 [28.479, 28.972] |
| L0_MPC_p4 | 721.912 [714.898, 728.927] | 7.476 [5.492, 9.460] | 748.633 [746.616, 750.649] | 733.364 [729.107, 737.621] | 113.750 [72.108, 155.392] | 1.00000 [1.00000, 1.00000] | 0.98831 [0.98467, 0.99194] | 26.095 [25.965, 26.224] |
| L_MPC_p4 | 714.436 [709.005, 719.867] | 0.000 [0.000, 0.000] | 747.494 [744.323, 750.665] | 728.604 [725.364, 731.843] | 95.812 [56.032, 135.593] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 26.201 [26.080, 26.323] |
| L0_MPC_p8 | 721.882 [714.537, 729.227] | 7.446 [5.207, 9.685] | 748.739 [746.877, 750.601] | 733.392 [729.044, 737.740] | 111.625 [69.416, 153.834] | 1.00000 [1.00000, 1.00000] | 0.98831 [0.98467, 0.99194] | 26.107 [25.972, 26.242] |
| one_move_MPC_p4 | 716.856 [711.034, 722.677] | 2.420 [0.070, 4.769] | 750.515 [748.677, 752.353] | 731.281 [728.185, 734.378] | 92.062 [52.955, 131.170] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.222 [26.104, 26.339] |
| one_move_MPC_p8 | 716.609 [711.299, 721.918] | 2.172 [0.463, 3.882] | 750.188 [748.146, 752.229] | 731.000 [728.097, 733.902] | 89.625 [49.546, 129.704] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.286 [26.172, 26.400] |
| L0_MPC_s5fix | 721.912 [714.898, 728.927] | 7.476 [5.492, 9.460] | 748.647 [746.608, 750.686] | 733.370 [729.100, 737.640] | 113.750 [72.108, 155.392] | 1.00000 [1.00000, 1.00000] | 0.98831 [0.98467, 0.99194] | 26.094 [25.964, 26.225] |
| L_MPC_s5fix | 714.445 [709.002, 719.888] | 0.009 [-0.012, 0.029] | 748.483 [745.419, 751.547] | 729.033 [725.787, 732.278] | 95.750 [56.045, 135.455] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 26.230 [26.106, 26.354] |
| one_move_MPC_nonzero_cont | 714.876 [709.849, 719.903] | 0.440 [-1.228, 2.108] | 751.392 [748.177, 754.607] | 730.526 [728.120, 732.932] | 90.875 [48.624, 133.126] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 26.480 [26.335, 26.626] |
| beam_mpc_follower | 717.146 [710.697, 723.594] | 2.710 [-0.071, 5.490] | 749.644 [747.743, 751.544] | 731.073 [727.409, 734.738] | 97.938 [59.120, 136.755] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.106 [25.981, 26.230] |
| L_MPC_p4_shuffled | 723.872 [716.690, 731.053] | 9.436 [6.380, 12.492] | 749.756 [746.896, 752.616] | 734.965 [730.391, 739.539] | 114.812 [75.336, 154.289] | 1.00000 [1.00000, 1.00000] | 0.98848 [0.98491, 0.99205] | 26.304 [26.182, 26.427] |
| Daganzo_2009 | 742.023 [734.733, 749.314] | 27.587 [23.534, 31.641] | 751.038 [748.417, 753.660] | 745.887 [741.916, 749.858] | 140.625 [99.949, 181.301] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.953 [25.791, 26.115] |
| Bartholdi_Eisenstein_2012 | 746.414 [738.431, 754.398] | 31.978 [25.847, 38.110] | 753.235 [749.869, 756.601] | 749.338 [744.407, 754.269] | 167.000 [118.510, 215.490] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.714 [25.552, 25.875] |
| Laskaris_2018_merge | 724.731 [718.102, 731.360] | 10.295 [6.512, 14.079] | 748.804 [746.296, 751.311] | 735.048 [731.415, 738.681] | 105.250 [65.546, 144.954] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.921 [25.775, 26.067] |
| Laskaris_2021_diverge | 722.014 [715.334, 728.694] | 7.578 [3.601, 11.554] | 748.211 [745.883, 750.540] | 733.242 [729.480, 737.003] | 93.625 [54.459, 132.791] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.034 [25.902, 26.166] |
| Heterogeneous_2025 (adapted) | 722.762 [716.572, 728.952] | 8.326 [3.803, 12.849] | 748.850 [746.868, 750.831] | 733.942 [730.677, 737.208] | 105.875 [66.259, 145.491] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.129 [25.968, 26.291] |
| Daganzo_2009_continuous | 741.767 [734.435, 749.098] | 27.331 [22.968, 31.693] | 751.863 [748.138, 755.588] | 746.094 [742.107, 750.080] | 142.938 [102.462, 183.413] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.948 [25.785, 26.111] |
| Bartholdi_Eisenstein_2012_continuous | 747.930 [739.275, 756.585] | 33.494 [26.906, 40.082] | 755.359 [751.896, 758.821] | 751.114 [745.942, 756.285] | 164.312 [116.421, 212.204] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.913 [25.748, 26.079] |
| Laskaris_2018_merge_continuous | 724.651 [717.688, 731.615] | 10.215 [6.501, 13.930] | 748.607 [746.352, 750.862] | 734.918 [731.047, 738.789] | 106.125 [66.795, 145.455] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 25.920 [25.777, 26.064] |
| Laskaris_2021_diverge_continuous | 721.728 [714.704, 728.751] | 7.291 [3.155, 11.427] | 748.499 [746.245, 750.754] | 733.201 [729.322, 737.081] | 94.000 [55.683, 132.317] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.031 [25.898, 26.163] |
| Heterogeneous_2025_continuous (adapted) | 722.794 [716.946, 728.643] | 8.358 [4.217, 12.500] | 748.810 [746.509, 751.111] | 733.944 [730.775, 737.113] | 105.500 [65.234, 145.766] | 1.00000 [1.00000, 1.00000] | 0.98839 [0.98479, 0.99199] | 26.115 [25.953, 26.277] |
| GBDT_MPC_student_L0 | 726.554 [719.053, 734.056] | 12.118 [7.813, 16.423] | 749.020 [747.061, 750.978] | 736.182 [731.474, 740.891] | 115.938 [74.212, 157.663] | 1.00000 [1.00000, 1.00000] | 0.98831 [0.98467, 0.99194] | 26.008 [25.871, 26.145] |
| GBDT_MPC_student_L1 | 721.064 [715.142, 726.986] | 6.628 [3.951, 9.304] | 750.392 [748.484, 752.300] | 733.633 [730.016, 737.249] | 112.938 [71.119, 154.756] | 1.00000 [1.00000, 1.00000] | 0.98831 [0.98467, 0.99194] | 26.024 [25.879, 26.169] |
| BC_MPC_student_L0 | 721.855 [714.998, 728.712] | 7.419 [5.508, 9.330] | 748.510 [746.498, 750.521] | 733.279 [729.044, 737.514] | 112.792 [71.929, 153.654] | 1.00000 [1.00000, 1.00000] | 0.98834 [0.98471, 0.99196] | 26.077 [25.945, 26.210] |
| BC_MPC_student_L1 | 715.322 [709.889, 720.755] | 0.886 [-0.828, 2.600] | 747.427 [744.801, 750.053] | 729.081 [726.175, 731.987] | 96.646 [57.391, 135.901] | 1.00000 [1.00000, 1.00000] | 0.98841 [0.98481, 0.99200] | 26.179 [26.043, 26.316] |
| ArchB_L0 | 714.155 [708.672, 719.639] | -0.281 [-3.537, 2.975] | 765.178 [759.065, 771.292] | 736.022 [731.312, 740.733] | 98.750 [56.662, 140.838] | 1.00000 [1.00000, 1.00000] | 0.98842 [0.98483, 0.99201] | 27.158 [27.070, 27.246] |
| ArchB_L1 | 713.935 [709.093, 718.778] | -0.501 [-3.940, 2.939] | 766.290 [760.237, 772.343] | 736.373 [732.137, 740.609] | 92.875 [49.465, 136.285] | 1.00000 [1.00000, 1.00000] | 0.98848 [0.98494, 0.99202] | 27.139 [27.057, 27.221] |
| ArchB_plain | 713.185 [708.571, 717.799] | -1.251 [-4.196, 1.694] | 775.070 [766.480, 783.661] | 739.707 [734.985, 744.430] | 119.417 [71.883, 166.950] | 1.00000 [1.00000, 1.00000] | 0.98837 [0.98475, 0.99198] | 27.134 [27.053, 27.215] |
| ArchB_drop_L0 | 714.621 [708.262, 720.981] | 0.185 [-4.239, 4.610] | 763.714 [757.812, 769.616] | 735.661 [730.383, 740.940] | 100.875 [59.179, 142.571] | 1.00000 [1.00000, 1.00000] | 0.98848 [0.98493, 0.99203] | 27.161 [27.053, 27.269] |
| ArchB_drop_L1 | 711.820 [706.866, 716.773] | -2.616 [-6.395, 1.163] | 763.292 [757.030, 769.554] | 733.880 [729.249, 738.510] | 86.792 [43.307, 130.276] | 1.00000 [1.00000, 1.00000] | 0.98850 [0.98495, 0.99204] | 27.310 [27.213, 27.408] |
| RL0_hybrid | 745.462 [740.872, 750.053] | 31.026 [28.363, 33.689] | 786.695 [778.461, 794.929] | 763.133 [759.359, 766.908] | 165.062 [113.505, 216.620] | 1.00000 [1.00000, 1.00000] | 0.98873 [0.98537, 0.99208] | 27.568 [27.434, 27.702] |
| RL1_hybrid | 750.244 [744.748, 755.740] | 35.808 [33.185, 38.431] | 786.927 [782.758, 791.096] | 765.966 [762.103, 769.828] | 174.521 [127.726, 221.315] | 1.00000 [1.00000, 1.00000] | 0.98854 [0.98505, 0.99202] | 27.569 [27.444, 27.694] |
| BC_no_load | 713.941 [708.911, 718.970] | -0.495 [-1.652, 0.661] | 748.437 [745.986, 750.888] | 728.725 [725.850, 731.600] | 96.708 [56.299, 137.117] | 1.00000 [1.00000, 1.00000] | 0.98842 [0.98483, 0.99201] | 26.319 [26.188, 26.450] |
| BC_no_age | 713.515 [708.318, 718.712] | -0.921 [-2.203, 0.361] | 747.675 [745.132, 750.217] | 728.155 [725.267, 731.042] | 91.979 [51.779, 132.179] | 1.00000 [1.00000, 1.00000] | 0.98842 [0.98483, 0.99201] | 26.300 [26.176, 26.424] |
| BC_ETA_only | 713.111 [708.124, 718.098] | -1.325 [-2.763, 0.113] | 748.776 [746.467, 751.085] | 728.396 [725.538, 731.254] | 93.792 [53.078, 134.506] | 1.00000 [1.00000, 1.00000] | 0.98844 [0.98485, 0.99202] | 26.355 [26.240, 26.471] |
| BC_MPC_student_L1_shuffled | 724.053 [717.090, 731.016] | 9.617 [6.973, 12.260] | 749.765 [747.237, 752.293] | 735.072 [730.887, 739.258] | 116.354 [76.360, 156.348] | 1.00000 [1.00000, 1.00000] | 0.98841 [0.98481, 0.99200] | 26.264 [26.133, 26.395] |
| BC_insupport_L0 | 723.026 [716.463, 729.589] | 8.590 [6.872, 10.307] | 748.285 [746.441, 750.129] | 733.851 [729.693, 738.010] | 115.438 [75.053, 155.822] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.068 [25.940, 26.195] |
| BC_insupport_L1 | 715.698 [710.126, 721.270] | 1.262 [-0.206, 2.729] | 748.575 [746.797, 750.352] | 729.788 [726.721, 732.855] | 99.250 [59.243, 139.257] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.128 [25.995, 26.260] |
| BC_drop_insupport_L0 | 721.990 [714.855, 729.124] | 7.554 [4.983, 10.125] | 748.740 [746.523, 750.957] | 733.454 [728.958, 737.951] | 113.125 [71.908, 154.342] | 1.00000 [1.00000, 1.00000] | 0.98826 [0.98461, 0.99192] | 26.129 [26.012, 26.246] |
| BC_drop_insupport_L1 | 716.164 [710.201, 722.128] | 1.728 [0.239, 3.217] | 747.902 [745.365, 750.438] | 729.766 [726.309, 733.223] | 100.000 [61.500, 138.500] | 1.00000 [1.00000, 1.00000] | 0.98839 [0.98479, 0.99200] | 26.162 [26.045, 26.279] |
| BC_insupport_L1_shuffled | 723.756 [716.838, 730.675] | 9.320 [6.648, 11.992] | 750.373 [748.379, 752.367] | 735.163 [730.998, 739.329] | 116.188 [76.079, 156.296] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.200 [26.085, 26.315] |
| BC_drop_insupport_L1_shuffled | 722.780 [715.978, 729.583] | 8.344 [5.379, 11.309] | 750.128 [748.312, 751.945] | 734.501 [730.434, 738.568] | 115.375 [75.795, 154.955] | 1.00000 [1.00000, 1.00000] | 0.98835 [0.98473, 0.99197] | 26.201 [26.090, 26.312] |

### Pooled · Broad

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 793.247 [788.535, 797.960] | 15.694 [12.493, 18.895] | 820.103 [816.107, 824.099] | 804.757 [802.281, 807.233] | 41.852 [33.721, 49.982] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.187 [24.086, 24.287] |
| own_skip6 | 794.832 [792.457, 797.207] | 17.278 [14.622, 19.935] | 830.242 [825.027, 835.457] | 810.008 [806.949, 813.066] | 24.480 [17.988, 30.973] | 1.00000 [1.00000, 1.00000] | 0.98527 [0.98284, 0.98770] | 25.311 [25.227, 25.396] |
| own_line_h_H (historical, stop 6) | 799.469 [797.070, 801.868] | 21.915 [19.298, 24.533] | 834.703 [829.576, 839.830] | 814.569 [811.543, 817.596] | 24.480 [17.988, 30.973] | 1.00000 [1.00000, 1.00000] | 0.98527 [0.98284, 0.98770] | 25.637 [25.547, 25.726] |
| schedule_adherence | 792.547 [790.176, 794.919] | 14.994 [12.129, 17.859] | 830.864 [825.458, 836.270] | 808.969 [805.886, 812.051] | 27.195 [20.713, 33.678] | 1.00000 [1.00000, 1.00000] | 0.98529 [0.98286, 0.98771] | 25.169 [25.108, 25.230] |
| dispatch_stagger_static | 796.900 [792.440, 801.359] | 19.346 [16.423, 22.270] | 825.610 [821.301, 829.918] | 809.204 [806.976, 811.432] | 42.621 [34.415, 50.827] | 1.00000 [1.00000, 1.00000] | 0.98526 [0.98282, 0.98770] | 24.567 [24.467, 24.667] |
| stop_phase_table | 796.107 [792.345, 799.870] | 18.554 [16.413, 20.695] | 825.709 [819.579, 831.839] | 808.794 [806.198, 811.390] | 43.480 [35.602, 51.359] | 1.00000 [1.00000, 1.00000] | 0.98525 [0.98280, 0.98770] | 24.638 [24.555, 24.721] |
| phase_only_student | 792.117 [788.128, 796.107] | 14.564 [12.368, 16.759] | 821.860 [816.511, 827.209] | 804.864 [802.620, 807.108] | 43.977 [36.153, 51.800] | 1.00000 [1.00000, 1.00000] | 0.98527 [0.98284, 0.98770] | 24.593 [24.514, 24.672] |
| analytic_optimal_hold | 787.111 [783.362, 790.860] | 9.557 [7.207, 11.908] | 819.163 [814.979, 823.348] | 800.848 [798.775, 802.921] | 34.117 [26.558, 41.676] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.291 [24.195, 24.388] |
| corridor_merge_pacing | 823.550 [819.259, 827.840] | 45.996 [42.345, 49.647] | 863.976 [860.309, 867.643] | 840.875 [837.562, 844.188] | 19.797 [12.674, 26.920] | 1.00000 [1.00000, 1.00000] | 0.98541 [0.98303, 0.98779] | 27.326 [27.133, 27.519] |
| L0_MPC_p4 | 779.719 [776.904, 782.533] | 2.165 [1.779, 2.551] | 818.967 [814.243, 823.691] | 796.540 [794.314, 798.765] | 28.230 [21.493, 34.968] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98278, 0.98766] | 24.662 [24.579, 24.746] |
| L_MPC_p4 | 777.554 [774.893, 780.214] | 0.000 [0.000, 0.000] | 818.476 [813.706, 823.245] | 795.092 [792.911, 797.273] | 25.469 [18.895, 32.042] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98277, 0.98768] | 24.656 [24.568, 24.745] |
| L0_MPC_p8 | 779.867 [777.194, 782.541] | 2.314 [1.864, 2.763] | 818.844 [814.120, 823.569] | 796.572 [794.335, 798.809] | 27.535 [20.791, 34.279] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98279, 0.98767] | 24.691 [24.604, 24.779] |
| one_move_MPC_p4 | 779.444 [776.845, 782.043] | 1.890 [1.277, 2.503] | 820.007 [815.426, 824.588] | 796.828 [794.510, 799.146] | 24.746 [18.243, 31.250] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98276, 0.98768] | 24.663 [24.559, 24.767] |
| one_move_MPC_p8 | 779.526 [777.004, 782.048] | 1.972 [1.391, 2.553] | 820.283 [815.655, 824.911] | 796.993 [794.723, 799.263] | 24.062 [17.548, 30.577] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98276, 0.98768] | 24.706 [24.601, 24.810] |
| L0_MPC_s5fix | 779.716 [776.903, 782.529] | 2.162 [1.776, 2.549] | 818.968 [814.247, 823.690] | 796.538 [794.313, 798.764] | 28.223 [21.487, 34.958] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98278, 0.98766] | 24.662 [24.578, 24.745] |
| L_MPC_s5fix | 777.543 [774.883, 780.203] | -0.011 [-0.021, -0.000] | 818.978 [814.185, 823.772] | 795.301 [793.117, 797.485] | 25.453 [18.876, 32.030] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98277, 0.98768] | 24.671 [24.582, 24.759] |
| one_move_MPC_nonzero_cont | 784.939 [782.781, 787.097] | 7.385 [6.170, 8.600] | 824.139 [819.367, 828.911] | 801.739 [799.298, 804.179] | 23.465 [16.645, 30.285] | 1.00000 [1.00000, 1.00000] | 0.98528 [0.98285, 0.98770] | 25.186 [25.113, 25.260] |
| beam_mpc_follower | 778.954 [776.410, 781.498] | 1.400 [0.837, 1.964] | 818.663 [813.772, 823.555] | 795.972 [793.559, 798.385] | 25.570 [19.093, 32.047] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.569 [24.467, 24.671] |
| L_MPC_p4_shuffled | 780.661 [777.728, 783.594] | 3.107 [2.523, 3.692] | 818.866 [814.014, 823.718] | 797.035 [794.787, 799.282] | 28.566 [21.955, 35.178] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98278, 0.98768] | 24.690 [24.602, 24.779] |
| Daganzo_2009 | 794.216 [789.624, 798.808] | 16.662 [13.603, 19.721] | 819.739 [815.487, 823.991] | 805.154 [802.689, 807.620] | 34.754 [27.559, 41.949] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.460 [24.349, 24.571] |
| Bartholdi_Eisenstein_2012 | 792.603 [788.281, 796.926] | 15.050 [12.226, 17.874] | 822.310 [818.070, 826.550] | 805.335 [803.183, 807.486] | 41.434 [33.305, 49.562] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.300 [24.203, 24.398] |
| Laskaris_2018_merge | 785.567 [782.436, 788.699] | 8.013 [6.091, 9.936] | 818.840 [814.530, 823.151] | 799.827 [797.604, 802.050] | 28.258 [21.377, 35.138] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.426 [24.331, 24.521] |
| Laskaris_2021_diverge | 785.631 [782.901, 788.360] | 8.077 [6.361, 9.793] | 818.541 [814.108, 822.974] | 799.735 [797.451, 802.020] | 25.355 [18.779, 31.932] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.545 [24.453, 24.637] |
| Heterogeneous_2025 (adapted) | 786.740 [783.661, 789.819] | 9.186 [7.408, 10.964] | 818.762 [814.221, 823.303] | 800.464 [798.219, 802.709] | 27.637 [20.970, 34.304] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.640 [24.526, 24.753] |
| Daganzo_2009_continuous | 794.423 [789.935, 798.910] | 16.869 [13.912, 19.826] | 820.466 [816.439, 824.493] | 805.584 [803.207, 807.961] | 34.641 [27.483, 41.799] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.476 [24.366, 24.586] |
| Bartholdi_Eisenstein_2012_continuous | 797.809 [793.556, 802.062] | 20.256 [17.506, 23.005] | 826.747 [822.447, 831.048] | 810.211 [808.004, 812.418] | 40.426 [32.264, 48.588] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.565 [24.468, 24.662] |
| Laskaris_2018_merge_continuous | 785.563 [782.468, 788.657] | 8.009 [6.078, 9.941] | 818.804 [814.492, 823.115] | 799.809 [797.615, 802.003] | 28.410 [21.552, 35.268] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.426 [24.331, 24.520] |
| Laskaris_2021_diverge_continuous | 785.585 [782.818, 788.352] | 8.032 [6.299, 9.765] | 818.548 [814.135, 822.962] | 799.712 [797.409, 802.016] | 25.430 [18.915, 31.945] | 1.00000 [1.00000, 1.00000] | 0.98520 [0.98274, 0.98766] | 24.543 [24.450, 24.635] |
| Heterogeneous_2025_continuous (adapted) | 787.058 [783.938, 790.179] | 9.505 [7.641, 11.369] | 819.108 [814.599, 823.617] | 800.794 [798.528, 803.059] | 27.613 [20.950, 34.277] | 1.00000 [1.00000, 1.00000] | 0.98521 [0.98275, 0.98766] | 24.649 [24.536, 24.761] |
| GBDT_MPC_student_L0 | 782.254 [779.492, 785.015] | 4.700 [3.706, 5.694] | 819.278 [814.003, 824.552] | 798.121 [795.600, 800.642] | 29.562 [22.821, 36.304] | 1.00000 [1.00000, 1.00000] | 0.98521 [0.98277, 0.98765] | 24.571 [24.487, 24.655] |
| GBDT_MPC_student_L1 | 781.057 [778.443, 783.670] | 3.503 [2.734, 4.272] | 818.592 [813.617, 823.568] | 797.143 [794.875, 799.412] | 29.219 [22.226, 36.212] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98277, 0.98766] | 24.524 [24.427, 24.621] |
| BC_MPC_student_L0 | 779.879 [777.234, 782.525] | 2.326 [1.864, 2.788] | 818.578 [813.791, 823.366] | 796.465 [794.236, 798.693] | 28.204 [21.626, 34.782] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98278, 0.98766] | 24.657 [24.569, 24.745] |
| BC_MPC_student_L1 | 777.902 [775.307, 780.498] | 0.349 [0.167, 0.531] | 818.286 [813.338, 823.235] | 795.210 [792.992, 797.428] | 25.388 [18.904, 31.872] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98277, 0.98767] | 24.646 [24.558, 24.734] |
| ArchB_L0 | 781.608 [779.019, 784.198] | 4.055 [3.487, 4.623] | 827.529 [823.392, 831.665] | 801.289 [799.334, 803.244] | 26.783 [19.746, 33.819] | 1.00000 [1.00000, 1.00000] | 0.98526 [0.98283, 0.98770] | 25.043 [24.982, 25.103] |
| ArchB_L1 | 781.791 [779.219, 784.364] | 4.238 [3.549, 4.927] | 832.843 [829.017, 836.670] | 803.671 [801.853, 805.489] | 26.145 [19.003, 33.286] | 1.00000 [1.00000, 1.00000] | 0.98525 [0.98281, 0.98769] | 25.230 [25.160, 25.300] |
| ArchB_plain | 781.143 [778.543, 783.744] | 3.590 [3.036, 4.143] | 835.690 [832.750, 838.629] | 804.520 [802.823, 806.217] | 34.151 [25.468, 42.834] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98276, 0.98767] | 25.172 [25.093, 25.250] |
| ArchB_drop_L0 | 781.606 [778.842, 784.370] | 4.052 [3.238, 4.866] | 828.728 [824.327, 833.128] | 801.801 [799.668, 803.934] | 26.887 [19.805, 33.969] | 1.00000 [1.00000, 1.00000] | 0.98527 [0.98284, 0.98770] | 25.198 [25.136, 25.259] |
| ArchB_drop_L1 | 780.534 [777.796, 783.273] | 2.981 [2.185, 3.776] | 828.011 [823.687, 832.334] | 800.881 [798.912, 802.851] | 24.358 [17.270, 31.446] | 1.00000 [1.00000, 1.00000] | 0.98530 [0.98287, 0.98773] | 25.213 [25.144, 25.282] |
| RL0_hybrid | 808.029 [805.704, 810.353] | 30.475 [29.366, 31.584] | 858.165 [854.744, 861.587] | 829.516 [827.697, 831.335] | 43.285 [35.002, 51.569] | 1.00000 [1.00000, 1.00000] | 0.98538 [0.98300, 0.98777] | 26.040 [25.962, 26.117] |
| RL1_hybrid | 806.031 [803.647, 808.416] | 28.478 [27.277, 29.679] | 850.915 [846.623, 855.208] | 825.267 [823.188, 827.347] | 43.809 [35.882, 51.735] | 1.00000 [1.00000, 1.00000] | 0.98531 [0.98290, 0.98772] | 25.820 [25.742, 25.898] |
| BC_no_load | 777.732 [775.103, 780.361] | 0.178 [-0.021, 0.377] | 818.934 [814.005, 823.863] | 795.390 [793.187, 797.592] | 25.561 [18.921, 32.201] | 1.00000 [1.00000, 1.00000] | 0.98525 [0.98282, 0.98769] | 24.737 [24.661, 24.814] |
| BC_no_age | 777.624 [775.013, 780.234] | 0.070 [-0.090, 0.230] | 818.793 [813.835, 823.751] | 795.268 [793.069, 797.467] | 24.586 [17.962, 31.210] | 1.00000 [1.00000, 1.00000] | 0.98525 [0.98282, 0.98769] | 24.725 [24.645, 24.805] |
| BC_ETA_only | 777.654 [775.049, 780.259] | 0.100 [-0.095, 0.295] | 819.462 [814.408, 824.516] | 795.572 [793.318, 797.825] | 24.923 [18.201, 31.645] | 1.00000 [1.00000, 1.00000] | 0.98526 [0.98283, 0.98769] | 24.785 [24.710, 24.860] |
| BC_MPC_student_L1_shuffled | 780.854 [777.971, 783.737] | 3.301 [2.784, 3.817] | 818.660 [813.658, 823.662] | 797.057 [794.789, 799.324] | 28.564 [22.004, 35.124] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98278, 0.98767] | 24.671 [24.586, 24.755] |
| BC_insupport_L0 | 780.015 [777.204, 782.825] | 2.461 [2.008, 2.914] | 818.332 [813.447, 823.217] | 796.436 [794.145, 798.727] | 28.352 [21.756, 34.947] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98277, 0.98766] | 24.625 [24.537, 24.713] |
| BC_insupport_L1 | 778.060 [775.454, 780.665] | 0.506 [0.260, 0.752] | 818.209 [813.286, 823.132] | 795.266 [793.089, 797.443] | 25.875 [19.331, 32.419] | 1.00000 [1.00000, 1.00000] | 0.98523 [0.98278, 0.98767] | 24.605 [24.514, 24.695] |
| BC_drop_insupport_L0 | 779.844 [777.009, 782.679] | 2.290 [1.905, 2.676] | 818.666 [813.685, 823.648] | 796.482 [794.153, 798.811] | 28.117 [21.528, 34.706] | 1.00000 [1.00000, 1.00000] | 0.98524 [0.98280, 0.98769] | 24.600 [24.513, 24.687] |
| BC_drop_insupport_L1 | 778.302 [775.670, 780.933] | 0.748 [0.483, 1.013] | 818.293 [813.266, 823.319] | 795.441 [793.207, 797.674] | 26.344 [19.897, 32.790] | 1.00000 [1.00000, 1.00000] | 0.98526 [0.98283, 0.98769] | 24.595 [24.508, 24.683] |
| BC_insupport_L1_shuffled | 780.857 [777.971, 783.744] | 3.304 [2.698, 3.909] | 818.505 [813.491, 823.519] | 796.992 [794.690, 799.294] | 28.629 [22.017, 35.240] | 1.00000 [1.00000, 1.00000] | 0.98522 [0.98277, 0.98767] | 24.624 [24.534, 24.714] |
| BC_drop_insupport_L1_shuffled | 780.701 [777.828, 783.574] | 3.147 [2.569, 3.726] | 818.576 [813.503, 823.649] | 796.933 [794.635, 799.231] | 28.617 [22.072, 35.162] | 1.00000 [1.00000, 1.00000] | 0.98525 [0.98282, 0.98769] | 24.606 [24.515, 24.696] |

### Pooled · Stressed

| Method | Core | Δ vs MPC | Background | All | Denials | R core | R bg | Bus-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 752.587 [744.008, 761.165] | 38.954 [32.850, 45.058] | 753.417 [751.164, 755.670] | 752.943 [747.602, 758.283] | 184.906 [154.141, 215.672] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.642 [25.519, 25.765] |
| own_skip6 | 726.714 [722.624, 730.804] | 13.081 [9.727, 16.435] | 753.429 [750.530, 756.327] | 738.163 [735.446, 740.880] | 104.375 [81.484, 127.266] | 1.00000 [1.00000, 1.00000] | 0.98939 [0.98750, 0.99128] | 26.552 [26.433, 26.671] |
| own_line_h_H (historical, stop 6) | 729.463 [725.351, 733.575] | 15.830 [12.582, 19.079] | 755.790 [752.860, 758.719] | 740.746 [737.999, 743.493] | 104.375 [81.484, 127.266] | 1.00000 [1.00000, 1.00000] | 0.98939 [0.98750, 0.99128] | 26.809 [26.682, 26.937] |
| schedule_adherence | 727.456 [722.337, 732.575] | 13.823 [9.696, 17.950] | 753.523 [751.306, 755.740] | 738.627 [735.508, 741.746] | 118.000 [94.605, 141.395] | 1.00000 [1.00000, 1.00000] | 0.98939 [0.98750, 0.99128] | 26.238 [26.142, 26.334] |
| dispatch_stagger_static | 752.943 [744.494, 761.392] | 39.310 [33.364, 45.257] | 755.658 [753.474, 757.842] | 754.106 [749.215, 758.997] | 187.719 [156.366, 219.071] | 1.00000 [1.00000, 1.00000] | 0.98946 [0.98756, 0.99135] | 25.977 [25.853, 26.101] |
| stop_phase_table | 750.922 [742.362, 759.483] | 37.289 [31.569, 43.010] | 754.274 [752.340, 756.209] | 752.359 [747.507, 757.210] | 192.281 [160.598, 223.964] | 1.00000 [1.00000, 1.00000] | 0.98946 [0.98756, 0.99135] | 26.050 [25.938, 26.162] |
| phase_only_student | 750.190 [741.779, 758.600] | 36.557 [31.312, 41.802] | 755.423 [752.956, 757.891] | 752.433 [747.718, 757.148] | 192.906 [161.057, 224.755] | 1.00000 [1.00000, 1.00000] | 0.98950 [0.98763, 0.99137] | 26.296 [26.194, 26.397] |
| analytic_optimal_hold | 735.703 [728.801, 742.605] | 22.071 [17.548, 26.593] | 751.202 [749.313, 753.091] | 742.346 [738.088, 746.603] | 144.062 [116.333, 171.792] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.747 [25.628, 25.867] |
| corridor_merge_pacing | 738.387 [733.663, 743.111] | 24.754 [21.308, 28.200] | 781.233 [774.068, 788.398] | 756.749 [751.743, 761.756] | 79.156 [54.291, 104.022] | 1.00000 [1.00000, 1.00000] | 0.98965 [0.98787, 0.99143] | 28.728 [28.562, 28.895] |
| L0_MPC_p4 | 720.424 [714.428, 726.419] | 6.791 [5.490, 8.092] | 747.514 [744.923, 750.105] | 732.034 [728.035, 736.033] | 118.094 [92.716, 143.472] | 1.00000 [1.00000, 1.00000] | 0.98935 [0.98744, 0.99126] | 26.174 [26.070, 26.278] |
| L_MPC_p4 | 713.633 [708.545, 718.721] | 0.000 [0.000, 0.000] | 746.380 [743.488, 749.273] | 727.667 [724.159, 731.176] | 100.625 [76.687, 124.563] | 1.00000 [1.00000, 1.00000] | 0.98944 [0.98756, 0.99131] | 26.275 [26.182, 26.368] |
| L0_MPC_p8 | 720.484 [714.840, 726.128] | 6.851 [5.390, 8.312] | 747.330 [744.690, 749.969] | 731.989 [728.156, 735.823] | 115.906 [90.562, 141.250] | 1.00000 [1.00000, 1.00000] | 0.98935 [0.98744, 0.99126] | 26.173 [26.061, 26.284] |
| one_move_MPC_p4 | 715.247 [710.176, 720.318] | 1.614 [-0.267, 3.496] | 749.749 [747.575, 751.924] | 730.034 [726.683, 733.384] | 95.406 [71.946, 118.867] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.320 [26.206, 26.434] |
| one_move_MPC_p8 | 715.123 [710.165, 720.082] | 1.491 [-0.235, 3.216] | 749.552 [747.424, 751.679] | 729.878 [726.617, 733.139] | 93.188 [69.570, 116.805] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.363 [26.249, 26.476] |
| L0_MPC_s5fix | 720.402 [714.429, 726.375] | 6.769 [5.482, 8.057] | 747.520 [744.920, 750.119] | 732.024 [728.032, 736.016] | 118.031 [92.672, 143.390] | 1.00000 [1.00000, 1.00000] | 0.98935 [0.98744, 0.99126] | 26.173 [26.070, 26.277] |
| L_MPC_s5fix | 713.617 [708.536, 718.698] | -0.016 [-0.050, 0.019] | 747.355 [744.524, 750.185] | 728.076 [724.595, 731.558] | 100.500 [76.538, 124.462] | 1.00000 [1.00000, 1.00000] | 0.98944 [0.98756, 0.99131] | 26.302 [26.211, 26.393] |
| one_move_MPC_nonzero_cont | 714.356 [709.524, 719.187] | 0.723 [-0.388, 1.834] | 750.871 [748.049, 753.694] | 730.005 [726.757, 733.254] | 97.688 [72.619, 122.756] | 1.00000 [1.00000, 1.00000] | 0.98946 [0.98758, 0.99134] | 26.566 [26.468, 26.665] |
| beam_mpc_follower | 715.765 [710.736, 720.793] | 2.132 [0.496, 3.768] | 748.241 [745.827, 750.654] | 729.683 [726.365, 733.001] | 100.844 [77.566, 124.121] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.172 [26.064, 26.279] |
| L_MPC_p4_shuffled | 722.928 [716.683, 729.174] | 9.296 [7.384, 11.207] | 748.184 [745.274, 751.094] | 733.752 [729.575, 737.930] | 121.406 [96.635, 146.177] | 1.00000 [1.00000, 1.00000] | 0.98946 [0.98759, 0.99132] | 26.375 [26.276, 26.474] |
| Daganzo_2009 | 746.784 [738.139, 755.429] | 33.151 [27.279, 39.023] | 752.129 [750.359, 753.900] | 749.075 [744.084, 754.065] | 153.156 [125.871, 180.441] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.977 [25.838, 26.115] |
| Bartholdi_Eisenstein_2012 | 750.535 [742.252, 758.818] | 36.902 [31.141, 42.664] | 753.620 [751.489, 755.751] | 751.857 [747.203, 756.511] | 182.125 [151.330, 212.920] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.719 [25.598, 25.841] |
| Laskaris_2018_merge | 727.914 [722.156, 733.672] | 14.281 [10.549, 18.013] | 749.816 [748.251, 751.381] | 737.300 [733.841, 740.760] | 113.906 [89.293, 138.519] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.928 [25.810, 26.046] |
| Laskaris_2021_diverge | 723.702 [719.221, 728.183] | 10.069 [6.997, 13.142] | 749.202 [747.601, 750.803] | 734.631 [731.898, 737.363] | 99.812 [76.326, 123.299] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.046 [25.933, 26.158] |
| Heterogeneous_2025 (adapted) | 726.143 [720.501, 731.785] | 12.510 [8.554, 16.466] | 749.650 [747.691, 751.608] | 736.217 [733.086, 739.348] | 116.438 [92.153, 140.722] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.142 [26.010, 26.275] |
| Daganzo_2009_continuous | 746.285 [737.989, 754.582] | 32.653 [27.053, 38.253] | 752.737 [750.560, 754.914] | 749.050 [744.138, 753.962] | 153.406 [126.708, 180.105] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.971 [25.831, 26.111] |
| Bartholdi_Eisenstein_2012_continuous | 751.621 [743.108, 760.134] | 37.988 [31.986, 43.991] | 756.048 [753.525, 758.571] | 753.518 [748.620, 758.416] | 179.094 [147.767, 210.420] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.919 [25.797, 26.041] |
| Laskaris_2018_merge_continuous | 727.844 [722.068, 733.619] | 14.211 [10.503, 17.919] | 749.736 [748.250, 751.221] | 737.226 [733.768, 740.683] | 114.438 [90.327, 138.548] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 25.927 [25.811, 26.044] |
| Laskaris_2021_diverge_continuous | 723.736 [719.059, 728.412] | 10.103 [6.971, 13.235] | 749.337 [747.809, 750.865] | 734.708 [731.899, 737.516] | 100.375 [77.451, 123.299] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.042 [25.928, 26.157] |
| Heterogeneous_2025_continuous (adapted) | 726.488 [720.833, 732.143] | 12.855 [8.834, 16.876] | 749.605 [747.733, 751.477] | 736.395 [733.191, 739.599] | 116.750 [92.007, 141.493] | 1.00000 [1.00000, 1.00000] | 0.98939 [0.98750, 0.99128] | 26.126 [25.992, 26.259] |
| GBDT_MPC_student_L0 | 725.976 [719.971, 731.980] | 12.343 [9.427, 15.259] | 747.970 [745.283, 750.656] | 735.402 [731.800, 739.003] | 123.375 [98.629, 148.121] | 1.00000 [1.00000, 1.00000] | 0.98935 [0.98744, 0.99126] | 26.079 [25.972, 26.186] |
| GBDT_MPC_student_L1 | 720.561 [715.174, 725.948] | 6.928 [5.461, 8.396] | 748.748 [746.554, 750.943] | 732.641 [729.228, 736.055] | 119.438 [93.846, 145.029] | 1.00000 [1.00000, 1.00000] | 0.98935 [0.98744, 0.99126] | 26.096 [25.992, 26.200] |
| BC_MPC_student_L0 | 720.523 [714.634, 726.412] | 6.890 [5.323, 8.458] | 746.904 [744.233, 749.575] | 731.829 [727.778, 735.880] | 118.031 [93.384, 142.679] | 1.00000 [1.00000, 1.00000] | 0.98936 [0.98746, 0.99127] | 26.151 [26.042, 26.260] |
| BC_MPC_student_L1 | 714.248 [709.101, 719.394] | 0.615 [-0.375, 1.605] | 746.170 [743.262, 749.079] | 727.929 [724.446, 731.412] | 100.656 [77.346, 123.967] | 1.00000 [1.00000, 1.00000] | 0.98940 [0.98751, 0.99129] | 26.242 [26.147, 26.337] |
| ArchB_L0 | 713.647 [708.431, 718.863] | 0.014 [-1.910, 1.939] | 762.636 [757.488, 767.784] | 734.642 [730.093, 739.192] | 105.052 [80.494, 129.610] | 1.00000 [1.00000, 1.00000] | 0.98944 [0.98755, 0.99133] | 27.151 [27.087, 27.214] |
| ArchB_L1 | 713.464 [708.774, 718.155] | -0.169 [-1.965, 1.628] | 764.594 [760.110, 769.077] | 735.377 [731.330, 739.424] | 97.958 [73.608, 122.309] | 1.00000 [1.00000, 1.00000] | 0.98947 [0.98760, 0.99134] | 27.152 [27.078, 27.227] |
| ArchB_plain | 712.877 [708.033, 717.721] | -0.756 [-2.547, 1.036] | 773.376 [767.035, 779.718] | 738.805 [734.047, 743.564] | 126.594 [98.259, 154.929] | 1.00000 [1.00000, 1.00000] | 0.98938 [0.98748, 0.99127] | 27.139 [27.070, 27.209] |
| ArchB_drop_L0 | 713.981 [708.417, 719.546] | 0.349 [-1.963, 2.660] | 761.274 [756.265, 766.282] | 734.249 [729.436, 739.063] | 106.156 [81.271, 131.042] | 1.00000 [1.00000, 1.00000] | 0.98950 [0.98762, 0.99138] | 27.153 [27.083, 27.223] |
| ArchB_drop_L1 | 711.975 [707.030, 716.919] | -1.658 [-3.647, 0.331] | 761.179 [756.115, 766.243] | 733.062 [728.602, 737.522] | 92.875 [67.679, 118.071] | 1.00000 [1.00000, 1.00000] | 0.98950 [0.98763, 0.99137] | 27.295 [27.219, 27.371] |
| RL0_hybrid | 746.989 [742.845, 751.133] | 33.356 [30.746, 35.966] | 787.608 [782.355, 792.860] | 764.397 [760.931, 767.862] | 177.958 [147.964, 207.953] | 1.00000 [1.00000, 1.00000] | 0.98962 [0.98783, 0.99140] | 27.572 [27.467, 27.678] |
| RL1_hybrid | 751.937 [746.626, 757.248] | 38.305 [35.702, 40.907] | 786.773 [783.659, 789.886] | 766.867 [763.489, 770.245] | 183.938 [154.916, 212.959] | 1.00000 [1.00000, 1.00000] | 0.98950 [0.98766, 0.99135] | 27.604 [27.505, 27.702] |
| BC_no_load | 713.170 [708.074, 718.265] | -0.463 [-1.135, 0.209] | 746.837 [743.747, 749.926] | 727.598 [724.059, 731.138] | 100.594 [76.220, 124.968] | 1.00000 [1.00000, 1.00000] | 0.98942 [0.98753, 0.99131] | 26.378 [26.289, 26.466] |
| BC_no_age | 712.739 [707.713, 717.766] | -0.894 [-1.536, -0.251] | 746.484 [743.363, 749.605] | 727.201 [723.754, 730.648] | 96.552 [72.590, 120.514] | 1.00000 [1.00000, 1.00000] | 0.98943 [0.98754, 0.99131] | 26.356 [26.268, 26.443] |
| BC_ETA_only | 712.542 [707.595, 717.490] | -1.090 [-1.865, -0.315] | 747.344 [744.250, 750.438] | 727.457 [724.014, 730.901] | 97.906 [73.457, 122.355] | 1.00000 [1.00000, 1.00000] | 0.98942 [0.98754, 0.99130] | 26.407 [26.325, 26.489] |
| BC_MPC_student_L1_shuffled | 722.960 [716.713, 729.207] | 9.327 [7.408, 11.246] | 747.716 [744.700, 750.732] | 733.570 [729.379, 737.760] | 121.833 [97.128, 146.538] | 1.00000 [1.00000, 1.00000] | 0.98941 [0.98752, 0.99129] | 26.323 [26.235, 26.410] |
| BC_insupport_L0 | 721.109 [714.998, 727.219] | 7.476 [6.067, 8.885] | 746.729 [744.184, 749.273] | 732.089 [728.038, 736.139] | 118.531 [94.001, 143.062] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.141 [26.036, 26.246] |
| BC_insupport_L1 | 714.499 [709.286, 719.713] | 0.867 [0.126, 1.607] | 747.017 [744.312, 749.723] | 728.436 [725.032, 731.839] | 102.688 [78.786, 126.589] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.196 [26.097, 26.294] |
| BC_drop_insupport_L0 | 719.652 [713.578, 725.727] | 6.020 [4.301, 7.739] | 746.562 [743.672, 749.452] | 731.185 [726.965, 735.406] | 115.062 [90.372, 139.753] | 1.00000 [1.00000, 1.00000] | 0.98933 [0.98741, 0.99125] | 26.202 [26.102, 26.302] |
| BC_drop_insupport_L1 | 715.023 [709.903, 720.144] | 1.391 [0.648, 2.133] | 746.632 [743.794, 749.470] | 728.570 [725.136, 732.004] | 104.625 [81.242, 128.008] | 1.00000 [1.00000, 1.00000] | 0.98939 [0.98750, 0.99128] | 26.210 [26.117, 26.302] |
| BC_insupport_L1_shuffled | 723.117 [716.913, 729.320] | 9.484 [7.375, 11.593] | 748.478 [745.592, 751.364] | 733.986 [729.933, 738.039] | 121.969 [97.325, 146.613] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.266 [26.171, 26.361] |
| BC_drop_insupport_L1_shuffled | 722.223 [716.335, 728.110] | 8.590 [6.834, 10.346] | 748.006 [745.247, 750.765] | 733.273 [729.374, 737.172] | 121.031 [96.596, 145.467] | 1.00000 [1.00000, 1.00000] | 0.98937 [0.98747, 0.99127] | 26.255 [26.160, 26.349] |

### All passengers pooled across day-cells

These ratios sum both cohorts' passenger-seconds and counts across the indicated panel before division. High-demand cells receive greater weight here. The release comparisons above give each cell equal weight.

| Method | Block 1 | Block 2 | Pooled | Stressed |
| --- | ---: | ---: | ---: | ---: |
| zero | 784.42707 | 781.88012 | 783.15360 | 729.38871 |
| own_skip6 | 786.50736 | 786.28560 | 786.39648 | 714.34274 |
| own_line_h_H (historical, stop 6) | 790.73993 | 790.46368 | 790.60180 | 717.06136 |
| schedule_adherence | 785.69399 | 784.86712 | 785.28055 | 714.56346 |
| dispatch_stagger_static | 788.64042 | 786.43465 | 787.53754 | 730.81408 |
| stop_phase_table | 788.03907 | 786.59080 | 787.31494 | 729.61297 |
| phase_only_student | 784.04095 | 783.15862 | 783.59978 | 729.89000 |
| analytic_optimal_hold | 780.26560 | 777.72183 | 778.99372 | 718.35709 |
| corridor_merge_pacing | 817.42250 | 819.31064 | 818.36657 | 733.32035 |
| L0_MPC_p4 | 774.24030 | 775.42460 | 774.83245 | 708.94773 |
| L_MPC_p4 | 772.65275 | 773.72649 | 773.18962 | 704.34043 |
| L0_MPC_p8 | 774.26812 | 775.43347 | 774.85080 | 708.85291 |
| one_move_MPC_p4 | 774.40862 | 774.94324 | 774.67593 | 706.24633 |
| one_move_MPC_p8 | 774.46322 | 775.10229 | 774.78276 | 706.07884 |
| L0_MPC_s5fix | 774.23190 | 775.42742 | 774.82966 | 708.93280 |
| L_MPC_s5fix | 772.83743 | 773.91105 | 773.37424 | 704.69675 |
| one_move_MPC_nonzero_cont | 778.20985 | 779.57157 | 778.89071 | 706.49030 |
| beam_mpc_follower | 773.44895 | 774.43163 | 773.94029 | 705.96731 |
| L_MPC_p4_shuffled | 774.84122 | 776.02745 | 775.43434 | 711.14701 |
| Daganzo_2009 | 784.61223 | 781.70275 | 783.15749 | 725.31166 |
| Bartholdi_Eisenstein_2012 | 784.55652 | 782.51345 | 783.53498 | 728.50594 |
| Laskaris_2018_merge | 778.70188 | 776.45898 | 777.58043 | 713.01853 |
| Laskaris_2021_diverge | 778.05464 | 776.36250 | 777.20857 | 710.34351 |
| Heterogeneous_2025 (adapted) | 778.88754 | 777.14930 | 778.01842 | 712.29227 |
| Daganzo_2009_continuous | 784.92156 | 782.17778 | 783.54967 | 725.27983 |
| Bartholdi_Eisenstein_2012_continuous | 788.77504 | 786.78863 | 787.78183 | 729.79429 |
| Laskaris_2018_merge_continuous | 778.65258 | 776.47474 | 777.56366 | 712.98180 |
| Laskaris_2021_diverge_continuous | 778.02071 | 776.35553 | 777.18812 | 710.40992 |
| Heterogeneous_2025_continuous (adapted) | 779.22394 | 777.43067 | 778.32731 | 712.42176 |
| GBDT_MPC_student_L0 | 776.25833 | 776.42754 | 776.34294 | 711.89754 |
| GBDT_MPC_student_L1 | 775.30569 | 775.38394 | 775.34481 | 709.19603 |
| BC_MPC_student_L0 | 774.19178 | 775.27569 | 774.73373 | 708.77370 |
| BC_MPC_student_L1 | 772.75392 | 773.79679 | 773.27536 | 704.52244 |
| ArchB_L0 | 778.40778 | 779.66399 | 779.03589 | 711.27059 |
| ArchB_L1 | 780.55068 | 781.59280 | 781.07174 | 711.67822 |
| ArchB_plain | 781.89346 | 782.67282 | 782.28314 | 715.07168 |
| ArchB_drop_L0 | 778.72951 | 780.50109 | 779.61530 | 711.02690 |
| ArchB_drop_L1 | 777.93281 | 779.19189 | 778.56235 | 709.58364 |
| RL0_hybrid | 808.11453 | 807.93685 | 808.02569 | 741.64552 |
| RL1_hybrid | 805.59442 | 804.98407 | 805.28924 | 746.38330 |
| BC_no_load | 772.94157 | 774.00336 | 773.47247 | 704.27955 |
| BC_no_age | 772.69938 | 773.81876 | 773.25907 | 703.79995 |
| BC_ETA_only | 773.00375 | 774.18535 | 773.59455 | 704.07992 |
| BC_MPC_student_L1_shuffled | 774.91440 | 775.98754 | 775.45097 | 710.95279 |
| BC_insupport_L0 | 774.11611 | 775.26436 | 774.69023 | 708.92901 |
| BC_insupport_L1 | 772.87632 | 773.75878 | 773.31755 | 704.86335 |
| BC_drop_insupport_L0 | 774.10048 | 775.29395 | 774.69721 | 708.14191 |
| BC_drop_insupport_L1 | 773.12695 | 773.94804 | 773.53750 | 705.17047 |
| BC_insupport_L1_shuffled | 774.95005 | 775.73611 | 775.34308 | 711.04934 |
| BC_drop_insupport_L1_shuffled | 774.83675 | 775.67194 | 775.25435 | 710.38838 |

### Frozen replicates

| Seed | Method | Block 1 core | Block 2 core | Pooled core | Stress core | Pooled all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | BC_MPC_student_L0 | 779.780 [775.347, 784.214] | 779.962 [775.704, 784.220] | 779.871 [777.194, 782.548] | 721.050 [715.204, 726.897] | 796.414 [794.110, 798.717] |
| 42 | BC_MPC_student_L1 | 777.749 [773.098, 782.401] | 777.629 [773.734, 781.523] | 777.689 [775.047, 780.331] | 713.686 [708.423, 718.950] | 794.975 [792.760, 797.190] |
| 42 | ArchB_L0 | 781.276 [776.866, 785.685] | 780.444 [776.655, 784.233] | 780.860 [778.318, 783.402] | 712.766 [707.274, 718.258] | 801.320 [799.323, 803.317] |
| 42 | ArchB_L1 | 780.422 [775.683, 785.161] | 780.016 [776.253, 783.780] | 780.219 [777.582, 782.856] | 710.674 [705.961, 715.387] | 801.359 [799.317, 803.400] |
| 42 | ArchB_plain | 783.011 [778.227, 787.795] | 781.753 [777.828, 785.679] | 782.382 [779.666, 785.099] | 714.776 [709.980, 719.571] | 803.344 [801.655, 805.034] |
| 42 | ArchB_drop_L0 | 781.764 [776.613, 786.915] | 780.283 [776.175, 784.391] | 781.023 [778.126, 783.921] | 711.708 [706.100, 717.316] | 799.866 [797.903, 801.829] |
| 42 | ArchB_drop_L1 | 781.020 [775.805, 786.235] | 779.160 [775.096, 783.223] | 780.090 [777.166, 783.014] | 710.475 [705.292, 715.657] | 799.730 [797.875, 801.585] |
| 42 | RL0_hybrid | 802.401 [795.627, 809.174] | 797.567 [792.651, 802.483] | 799.984 [796.104, 803.863] | 747.566 [740.658, 754.474] | 814.237 [812.046, 816.428] |
| 42 | RL1_hybrid | 810.054 [804.858, 815.250] | 805.884 [802.332, 809.435] | 807.969 [804.998, 810.940] | 762.056 [755.774, 768.337] | 825.622 [823.666, 827.578] |
| 42 | BC_no_load | 777.551 [772.883, 782.219] | 777.333 [773.551, 781.116] | 777.442 [774.825, 780.059] | 712.413 [707.282, 717.543] | 795.251 [793.008, 797.494] |
| 42 | BC_no_age | 777.751 [773.146, 782.355] | 777.529 [773.682, 781.376] | 777.640 [775.026, 780.253] | 712.770 [707.601, 717.939] | 794.983 [792.789, 797.177] |
| 42 | BC_ETA_only | 777.634 [773.153, 782.115] | 777.054 [773.244, 780.864] | 777.344 [774.778, 779.910] | 711.832 [706.755, 716.909] | 795.210 [793.024, 797.395] |
| 42 | BC_MPC_student_L1_shuffled | 780.836 [775.653, 786.019] | 780.674 [776.387, 784.962] | 780.755 [777.826, 783.685] | 722.533 [716.276, 728.789] | 796.878 [794.646, 799.111] |
| 43 | BC_MPC_student_L0 | 780.018 [775.703, 784.333] | 779.812 [775.622, 784.001] | 779.915 [777.296, 782.534] | 720.718 [714.764, 726.672] | 796.556 [794.362, 798.749] |
| 43 | BC_MPC_student_L1 | 778.034 [773.474, 782.595] | 777.921 [774.163, 781.678] | 777.978 [775.405, 780.551] | 714.500 [709.335, 719.665] | 795.312 [793.077, 797.547] |
| 43 | ArchB_L0 | 784.384 [779.915, 788.854] | 783.702 [780.161, 787.244] | 784.043 [781.553, 786.533] | 716.103 [710.616, 721.589] | 801.817 [799.612, 804.021] |
| 43 | ArchB_L1 | 783.758 [779.350, 788.166] | 782.589 [779.055, 786.123] | 783.174 [780.693, 785.655] | 716.512 [711.683, 721.341] | 807.348 [805.806, 808.890] |
| 43 | ArchB_plain | 781.630 [777.379, 785.880] | 780.768 [777.316, 784.220] | 781.199 [778.803, 783.595] | 714.050 [709.010, 719.090] | 805.264 [803.502, 807.025] |
| 43 | ArchB_drop_L0 | 781.426 [776.573, 786.279] | 782.119 [778.261, 785.977] | 781.772 [779.066, 784.479] | 714.585 [709.150, 720.020] | 804.451 [802.303, 806.599] |
| 43 | ArchB_drop_L1 | 780.786 [776.074, 785.498] | 780.948 [777.134, 784.762] | 780.867 [778.227, 783.507] | 713.139 [708.642, 717.637] | 802.652 [800.636, 804.668] |
| 43 | RL0_hybrid | 804.888 [801.744, 808.032] | 804.548 [801.903, 807.193] | 804.718 [802.926, 806.509] | 736.789 [733.785, 739.792] | 832.981 [831.247, 834.715] |
| 43 | RL1_hybrid | 809.687 [807.025, 812.350] | 808.242 [804.199, 812.285] | 808.965 [806.820, 811.110] | 750.208 [745.282, 755.134] | 829.093 [826.504, 831.682] |
| 43 | BC_no_load | 777.932 [773.247, 782.617] | 777.879 [774.076, 781.681] | 777.905 [775.278, 780.533] | 713.579 [708.440, 718.719] | 795.413 [793.173, 797.654] |
| 43 | BC_no_age | 777.565 [772.919, 782.212] | 777.651 [773.901, 781.400] | 777.608 [775.008, 780.208] | 712.713 [707.585, 717.840] | 795.464 [793.239, 797.689] |
| 43 | BC_ETA_only | 777.738 [773.123, 782.353] | 777.961 [774.118, 781.805] | 777.850 [775.234, 780.466] | 713.330 [708.199, 718.460] | 795.726 [793.387, 798.064] |
| 43 | BC_MPC_student_L1_shuffled | 781.158 [776.133, 786.184] | 780.807 [776.514, 785.099] | 780.982 [778.103, 783.862] | 723.341 [717.027, 729.654] | 797.171 [794.880, 799.462] |
| 44 | BC_MPC_student_L0 | 779.820 [775.428, 784.213] | 779.883 [775.673, 784.094] | 779.852 [777.202, 782.501] | 719.801 [713.890, 725.712] | 796.425 [794.231, 798.619] |
| 44 | BC_MPC_student_L1 | 778.085 [773.449, 782.721] | 777.996 [774.323, 781.670] | 778.041 [775.465, 780.616] | 714.557 [709.477, 719.637] | 795.343 [793.135, 797.550] |
| 44 | ArchB_L0 | 780.212 [775.251, 785.172] | 779.633 [775.456, 783.810] | 779.922 [777.094, 782.751] | 712.072 [707.085, 717.059] | 800.729 [798.927, 802.531] |
| 44 | ArchB_L1 | 782.005 [777.160, 786.849] | 781.959 [778.147, 785.771] | 781.982 [779.298, 784.666] | 713.207 [708.412, 718.001] | 802.305 [800.253, 804.357] |
| 44 | ArchB_plain | 779.699 [774.585, 784.813] | 779.999 [776.113, 783.885] | 779.849 [777.051, 782.647] | 709.805 [704.669, 714.941] | 804.953 [803.074, 806.832] |
| 44 | ArchB_drop_L0 | 782.043 [777.162, 786.923] | 782.001 [777.907, 786.095] | 782.022 [779.248, 784.796] | 715.651 [709.910, 721.392] | 801.086 [798.687, 803.485] |
| 44 | ArchB_drop_L1 | 781.001 [775.929, 786.074] | 780.290 [776.511, 784.070] | 780.646 [777.884, 783.407] | 712.310 [706.984, 717.636] | 800.262 [798.166, 802.359] |
| 44 | RL0_hybrid | 820.078 [817.340, 822.816] | 818.691 [814.327, 823.055] | 819.384 [817.109, 821.660] | 756.612 [752.091, 761.133] | 841.329 [838.773, 843.885] |
| 44 | RL1_hybrid | 802.486 [798.927, 806.045] | 799.836 [795.527, 804.144] | 801.161 [798.621, 803.701] | 743.549 [737.923, 749.174] | 821.087 [818.975, 823.200] |
| 44 | BC_no_load | 777.887 [773.105, 782.669] | 777.809 [774.037, 781.582] | 777.848 [775.196, 780.500] | 713.517 [708.402, 718.632] | 795.505 [793.371, 797.638] |
| 44 | BC_no_age | 777.642 [772.862, 782.422] | 777.606 [773.928, 781.283] | 777.624 [774.998, 780.249] | 712.735 [707.904, 717.565] | 795.356 [793.168, 797.544] |
| 44 | BC_ETA_only | 777.703 [772.832, 782.573] | 777.833 [774.175, 781.491] | 777.768 [775.115, 780.420] | 712.465 [707.692, 717.238] | 795.779 [793.531, 798.027] |
| 44 | BC_MPC_student_L1_shuffled | 781.070 [776.112, 786.029] | 780.579 [776.313, 784.846] | 780.825 [777.974, 783.676] | 723.006 [716.764, 729.247] | 797.121 [794.837, 799.405] |

## Executive results

The first four costs are Y_core. Block 1, Block 2 and Pooled cover all 16 cells. Stressed pools the two highlighted cells over all 16 days. Y_bg and Y_all average the background and all-passenger costs across all 256 day-cells. Units are seconds per passenger.

| Package | Method | Block 1 | Block 2 | Pooled | Stressed | Y_bg | Y_all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | zero | 795.801 | 790.693 | 793.247 | 752.587 | 820.103 | 804.757 |
| D0 | own_skip6 | 795.908 | 793.755 | 794.832 | 726.714 | 830.242 | 810.008 |
| D0 | own_line_h_H (historical, stop 6) | 800.537 | 798.401 | 799.469 | 729.463 | 834.703 | 814.569 |
| D0 | schedule_adherence | 794.051 | 791.044 | 792.547 | 727.456 | 830.864 | 808.969 |
| D0 | dispatch_stagger_static | 799.352 | 794.447 | 796.900 | 752.943 | 825.610 | 809.204 |
| D0 | stop_phase_table | 798.097 | 794.118 | 796.107 | 750.922 | 825.709 | 808.794 |
| D0 | phase_only_student | 793.523 | 790.711 | 792.117 | 750.190 | 821.860 | 804.864 |
| D0 | analytic_optimal_hold | 789.648 | 784.574 | 787.111 | 735.703 | 819.163 | 800.848 |
| D0 | corridor_merge_pacing | 822.992 | 824.108 | 823.550 | 738.387 | 863.976 | 840.875 |
| D1 | L0_MPC_p4 | 779.487 | 779.950 | 779.719 | 720.424 | 818.967 | 796.540 |
| D1 | L_MPC_p4 | 777.549 | 777.558 | 777.554 | 713.633 | 818.476 | 795.092 |
| D1 | L0_MPC_p8 | 779.778 | 779.957 | 779.867 | 720.484 | 818.844 | 796.572 |
| D1 | one_move_MPC_p4 | 779.453 | 779.434 | 779.444 | 715.247 | 820.007 | 796.828 |
| D1 | one_move_MPC_p8 | 779.478 | 779.573 | 779.526 | 715.123 | 820.283 | 796.993 |
| D1 | L0_MPC_s5fix | 779.482 | 779.950 | 779.716 | 720.402 | 818.968 | 796.538 |
| D1 | L_MPC_s5fix | 777.535 | 777.552 | 777.543 | 713.617 | 818.978 | 795.301 |
| D1 | one_move_MPC_nonzero_cont | 784.606 | 785.272 | 784.939 | 714.356 | 824.139 | 801.739 |
| D1 | beam_mpc_follower | 778.966 | 778.942 | 778.954 | 715.765 | 818.663 | 795.972 |
| D2 | Daganzo_2009 | 797.383 | 791.049 | 794.216 | 746.784 | 819.739 | 805.154 |
| D2 | Bartholdi_Eisenstein_2012 | 794.992 | 790.215 | 792.603 | 750.535 | 822.310 | 805.335 |
| D2 | Laskaris_2018_merge | 787.975 | 783.159 | 785.567 | 727.914 | 818.840 | 799.827 |
| D2 | Laskaris_2021_diverge | 787.674 | 783.587 | 785.631 | 723.702 | 818.541 | 799.735 |
| D2 | Heterogeneous_2025 (adapted) | 788.944 | 784.536 | 786.740 | 726.143 | 818.762 | 800.464 |
| D2 | Daganzo_2009_continuous | 797.440 | 791.406 | 794.423 | 746.285 | 820.466 | 805.584 |
| D2 | Bartholdi_Eisenstein_2012_continuous | 800.102 | 795.517 | 797.809 | 751.621 | 826.747 | 810.211 |
| D2 | Laskaris_2018_merge_continuous | 787.939 | 783.186 | 785.563 | 727.844 | 818.804 | 799.809 |
| D2 | Laskaris_2021_diverge_continuous | 787.648 | 783.523 | 785.585 | 723.736 | 818.548 | 799.712 |
| D2 | Heterogeneous_2025_continuous (adapted) | 789.345 | 784.772 | 787.058 | 726.488 | 819.108 | 800.794 |
| D5 | GBDT_MPC_student_L0 | 782.960 | 781.547 | 782.254 | 725.976 | 819.278 | 798.121 |
| D5 | GBDT_MPC_student_L1 | 781.834 | 780.280 | 781.057 | 720.561 | 818.592 | 797.143 |
| D5 | BC_MPC_student_L0 | 779.873 | 779.886 | 779.879 | 720.523 | 818.578 | 796.465 |
| D5 | BC_MPC_student_L1 | 777.956 | 777.849 | 777.902 | 714.248 | 818.286 | 795.210 |
| D5 | ArchB_L0 | 781.957 | 781.260 | 781.608 | 713.647 | 827.529 | 801.289 |
| D5 | ArchB_L1 | 782.062 | 781.521 | 781.791 | 713.464 | 832.843 | 803.671 |
| D5 | ArchB_plain | 781.447 | 780.840 | 781.143 | 712.877 | 835.690 | 804.520 |
| D5 | ArchB_drop_L0 | 781.744 | 781.468 | 781.606 | 713.981 | 828.728 | 801.801 |
| D5 | ArchB_drop_L1 | 780.936 | 780.132 | 780.534 | 711.975 | 828.011 | 800.881 |
| D5 | RL0_hybrid | 809.122 | 806.935 | 808.029 | 746.989 | 858.165 | 829.516 |
| D5 | RL1_hybrid | 807.409 | 804.654 | 806.031 | 751.937 | 850.915 | 825.267 |
| D5 | BC_insupport_L0 | 779.838 | 780.191 | 780.015 | 721.109 | 818.332 | 796.436 |
| D5 | BC_insupport_L1 | 778.141 | 777.978 | 778.060 | 714.499 | 818.209 | 795.266 |
| D5 | BC_drop_insupport_L0 | 779.807 | 779.881 | 779.844 | 719.652 | 818.666 | 796.482 |
| D5 | BC_drop_insupport_L1 | 778.450 | 778.153 | 778.302 | 715.023 | 818.293 | 795.441 |

| Check | Result | Evidence |
| --- | ---: | ---: |
| P2-3E-01 | PASS | 60 unchanged checkpoints and unchanged Pilot report, exact encoder contract verified. Seven compatibility cases cover the valid round trip, mixed slots, field order, normalization, menu, missing fingerprint and changed digest. |
| Mechanism | PASS | PASS / PASS across blocks |
| BC deployment · seed mean | PASS | PASS / PASS across blocks |
| BC deployment · individual seeds | 2/3 | 42 PASS, 43 PASS, 44 HOLD |
| BC matched-origin · Broad | 95% CI | Shuffled − live 2.952 [2.438, 3.466], restricted − shuffled -0.975 [-1.493, -0.457] |
| BC channel ablations · Broad | 95% CI | BC_no_load − live -0.171 [-0.348, 0.007], BC_no_age − live -0.279 [-0.407, -0.150], BC_ETA_only − live -0.249 [-0.443, -0.054] |
| BC matched-origin · Stressed | 95% CI | Shuffled − live 8.712 [6.880, 10.544], restricted − shuffled -2.437 [-3.786, -1.087] |
| BC channel ablations · Stressed | 95% CI | BC_no_load − live -1.078 [-1.809, -0.348], BC_no_age − live -1.509 [-2.216, -0.801], BC_ETA_only − live -1.705 [-2.567, -0.844] |
| captive_four · BC_insupport_L1 · Broad | Gain PASS, shuffle PASS | Live gain (90%) -0.312 [-0.499, -0.126], shuffle − live (90%) -0.042 [-0.103, 0.019] |
| captive_four · BC_insupport_L1 · Stressed | Gain HOLD, shuffle PASS | Live gain (90%) -0.846 [-1.891, 0.198], shuffle − live (90%) -0.275 [-0.730, 0.179] |
| captive_four · BC_drop_insupport_L1 · Broad | Gain PASS, shuffle PASS | Live gain (90%) -0.049 [-0.157, 0.058], shuffle − live (90%) 0.030 [-0.035, 0.095] |
| captive_four · BC_drop_insupport_L1 · Stressed | Gain PASS, shuffle PASS | Live gain (90%) 0.083 [-0.179, 0.346], shuffle − live (90%) 0.013 [-0.206, 0.231] |
| split_lanes · BC_insupport_L1 · Broad | Gain PASS, shuffle PASS | Live gain (90%) -0.312 [-0.499, -0.126], shuffle − live (90%) -0.042 [-0.103, 0.019] |
| split_lanes · BC_insupport_L1 · Stressed | Gain HOLD, shuffle PASS | Live gain (90%) -0.846 [-1.891, 0.198], shuffle − live (90%) -0.275 [-0.730, 0.179] |
| split_lanes · BC_drop_insupport_L1 · Broad | Gain PASS, shuffle PASS | Live gain (90%) -0.049 [-0.157, 0.058], shuffle − live (90%) 0.030 [-0.035, 0.095] |
| split_lanes · BC_drop_insupport_L1 · Stressed | Gain PASS, shuffle PASS | Live gain (90%) 0.083 [-0.179, 0.346], shuffle − live (90%) 0.013 [-0.206, 0.231] |
| Pinned CPU latency | Live p4 p99 1.1574 ms | All 30 starts met the CPU activity limits. Each required two seconds with at most 1% activity on the target CPU. Both before and during sampling, its sibling had to stay at or below 1% and the other logical CPUs at or below 1.5% on average. We repeated 30 whole starts due to external activity, keeping the day and randomization fixed. No timing value entered that decision. No other Track 1 worker ran during this series. The speed checks below test whether the ratio CI lies below one on this run. |
| L_MPC_s5fix latency | HOLD | p99 1.1666 ms, 30-start paired ratio vs live p4 1.0104 [0.9975, 1.0234] (95%) |
| one_move_MPC_p8 latency | PASS | p99 0.4245 ms, 30-start paired ratio vs live p4 0.3685 [0.3624, 0.3747] (95%) |
| BC_MPC_student_L1 latency | PASS | p99 0.7728 ms, 30-start paired ratio vs live p4 0.6570 [0.6368, 0.6771] (95%) |
| GBDT_MPC_student_L1 latency | PASS | p99 0.2554 ms, 30-start paired ratio vs live p4 0.2188 [0.2153, 0.2223] (95%) |
| Laskaris_2018_merge latency | PASS | p99 0.0642 ms, 30-start paired ratio vs live p4 0.0555 [0.0547, 0.0564] (95%) |
| Native SUMO 1.25.0 | PASS | 32/32 exact, 0 visit and 0 passenger differences, max absolute ΔY 0.000000000 |
