# Stage 4.3 · Berth mechanisms and forecast uncertainty

**Development only.** The confirmation bank remains sealed. The 16 fresh days are 14001–14016 and paired donors are 14901–14916. Each interval is an exploratory two-sided 95% Student interval over paired whole days, conditional on the fitted policies, with no multiplicity correction. The chronological blocks contain eight days each.

Costs are accrued seconds per entrant, 2W + V at 14,400 s. Lower is better. Core, BG and All weight cells equally. All is the primary all-passenger companion. Pooled weights by entrant count as a sensitivity. R is the completion fraction. The analysis averages the three fits 42–44 inside each day-cell before aggregating cells and days. Every difference uses matched traffic and demand. Counts and active bus hours are episode means.

The [JSON report](panel4b_4c_report.json) contains the per-seed results, all paired estimates and compressed audit ledgers. No confirmation traffic was generated.

## 4B · Flexibility and shared berths

**The interaction depends on the controller.** The pooled core estimates are +3.404 [+2.448, +4.360] for frozen MPC and +2.441 [+1.623, +3.260] for replicated dropout BC. The original BC pair changes from +2.776 [+1.272, +4.281] at H360 to -1.902 [-4.478, +0.674] at H600. Its pooled interval +0.437 [-1.169, +2.043] includes zero. The original pair uses separately trained masks. The shared-weight and same-policy shuffle comparisons help distinguish this fit sensitivity from a response to rival forecasts.

The 1,792 recipient tapes supplied 48,896 scores and 5,888 additional same-policy donor runs. Both H360/σ75 and H600/σ120 use shared parking with one lane across B=1, 2 and 4. All three flexibility levels threshold one rider rank. The ρ=0.5 grid covers p=0.60, 0.85, 1.00 and 1.15. The ρ=2 sentinels use f=0 and 0.70 at p=0.60 and 1.00. The frozen p4 and student encoders distinguish only single versus multiple berths. The capacity challenger uses a first-free-berth queue with approximate dwell and the corrected stop-5 composition. It changes both those modeling choices.

All 13,824 two-berth recipient and donor runs passed the Stage 4.1 half-open occupancy check. Peak occupancy was 2. 27 arrivals queued at a full pair in 27 runs. An excess admission aborts scoring. The prior native saturation counterexample remains outside the validated domain. All factorial estimates use fast simulation. The four-day native qualification below includes unqueued B=2 and B=4 discrepancies.

### Interaction

G is restricted minus live cost. I = [G(0.70,1) − G(0.70,4)] − [G(0,1) − G(0,4)]. Positive I means flexibility increases the value of sensing more at one berth. The placebo substitutes shuffled minus live on dispatch-aligned, same-policy donor days. The main shuffle excludes p=0.85 by design. The high-through-demand shuffle covers both sentinel pressures.
#### Through-to-local demand ratio 0.5

| Contrast | Live policy | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| restricted | L_MPC_p4 | +3.404 [+2.448, +4.360] | +0.070 [-0.052, +0.192] | +1.975 [+1.416, +2.534] | +2.237 [+1.652, +2.823] |
| restricted | L_MPC_cap | +3.155 [+2.357, +3.953] | +0.072 [-0.085, +0.228] | +1.834 [+1.367, +2.301] | +2.069 [+1.560, +2.578] |
| restricted | BC_MPC_student_L1 | +0.437 [-1.169, +2.043] | +1.424 [+0.171, +2.677] | +0.860 [-0.451, +2.171] | +0.889 [-0.428, +2.206] |
| restricted | BC_drop_insupport_L1 | +2.441 [+1.623, +3.260] | +0.061 [-0.236, +0.358] | +1.421 [+0.894, +1.949] | +1.593 [+1.062, +2.125] |
| restricted on shuffle pressures | L_MPC_p4 | +3.381 [+2.408, +4.353] | +0.054 [-0.099, +0.208] | +1.955 [+1.389, +2.522] | +2.267 [+1.656, +2.878] |
| restricted on shuffle pressures | L_MPC_cap | +3.177 [+2.340, +4.013] | +0.069 [-0.145, +0.282] | +1.845 [+1.350, +2.339] | +2.130 [+1.571, +2.690] |
| restricted on shuffle pressures | BC_MPC_student_L1 | +0.407 [-1.206, +2.020] | +1.180 [-0.174, +2.534] | +0.739 [-0.652, +2.129] | +0.635 [-0.815, +2.085] |
| restricted on shuffle pressures | BC_drop_insupport_L1 | +2.436 [+1.593, +3.279] | +0.062 [-0.303, +0.428] | +1.419 [+0.879, +1.958] | +1.629 [+1.076, +2.182] |
| shuffle | L_MPC_p4 | +2.810 [+1.531, +4.089] | -0.321 [-0.607, -0.034] | +1.468 [+0.681, +2.256] | +1.621 [+0.742, +2.500] |
| shuffle | L_MPC_cap | +2.545 [+1.369, +3.721] | -0.324 [-0.667, +0.018] | +1.315 [+0.573, +2.057] | +1.463 [+0.641, +2.286] |
| shuffle | BC_MPC_student_L1 | +4.180 [+2.550, +5.810] | -0.182 [-0.692, +0.328] | +2.310 [+1.351, +3.270] | +2.806 [+1.705, +3.907] |
| shuffle | BC_drop_insupport_L1 | +2.458 [+1.693, +3.222] | +0.048 [-0.274, +0.371] | +1.425 [+0.929, +1.921] | +1.512 [+0.958, +2.067] |

#### Through-to-local demand ratio 2

| Contrast | Live policy | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| restricted | L_MPC_p4 | +0.657 [+0.412, +0.903] | +0.106 [+0.026, +0.187] | +0.421 [+0.264, +0.579] | +0.529 [+0.329, +0.728] |
| restricted | L_MPC_cap | +0.660 [+0.409, +0.911] | +0.106 [+0.026, +0.187] | +0.422 [+0.264, +0.581] | +0.535 [+0.334, +0.736] |
| restricted | BC_MPC_student_L1 | +1.435 [+0.500, +2.371] | +1.600 [+0.888, +2.311] | +1.506 [+0.783, +2.228] | +1.651 [+1.068, +2.234] |
| restricted | BC_drop_insupport_L1 | +0.519 [+0.241, +0.797] | +0.328 [+0.133, +0.523] | +0.437 [+0.264, +0.611] | +0.490 [+0.338, +0.643] |
| shuffle | L_MPC_p4 | +0.765 [+0.452, +1.077] | +0.086 [-0.025, +0.198] | +0.474 [+0.286, +0.662] | +0.553 [+0.356, +0.749] |
| shuffle | L_MPC_cap | +0.722 [+0.406, +1.038] | +0.086 [-0.025, +0.198] | +0.450 [+0.261, +0.638] | +0.532 [+0.332, +0.733] |
| shuffle | BC_MPC_student_L1 | +1.093 [+0.663, +1.523] | +0.190 [-0.056, +0.437] | +0.706 [+0.428, +0.984] | +0.787 [+0.497, +1.078] |
| shuffle | BC_drop_insupport_L1 | +0.382 [+0.091, +0.672] | +0.087 [-0.048, +0.222] | +0.255 [+0.062, +0.449] | +0.323 [+0.119, +0.527] |

#### Headway, pressure and block checks

Each pressure row pools the two anchors. Each headway row pools the four pressures. The JSON also crosses headway with pressure and reports both blocks and individual fits for each restricted and placebo contrast.

| Subset | Live policy | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| H360/pooled | L_MPC_p4 | +4.490 [+3.212, +5.769] | +0.107 [-0.107, +0.321] | +2.612 [+1.896, +3.328] | +2.768 [+2.025, +3.511] |
| H360/pooled | L_MPC_cap | +3.985 [+2.873, +5.096] | +0.144 [-0.156, +0.445] | +2.339 [+1.707, +2.971] | +2.511 [+1.823, +3.198] |
| H360/pooled | BC_MPC_student_L1 | +2.776 [+1.272, +4.281] | +1.292 [+0.176, +2.407] | +2.140 [+0.977, +3.303] | +1.694 [+0.419, +2.969] |
| H360/pooled | BC_drop_insupport_L1 | +3.224 [+2.380, +4.067] | +0.269 [+0.022, +0.516] | +1.957 [+1.453, +2.462] | +2.021 [+1.479, +2.563] |
| H600/pooled | L_MPC_p4 | +2.317 [+1.084, +3.551] | +0.033 [-0.057, +0.123] | +1.338 [+0.608, +2.068] | +1.354 [+0.621, +2.086] |
| H600/pooled | L_MPC_cap | +2.326 [+1.122, +3.529] | -0.001 [-0.048, +0.045] | +1.329 [+0.640, +2.017] | +1.333 [+0.639, +2.027] |
| H600/pooled | BC_MPC_student_L1 | -1.902 [-4.478, +0.674] | +1.557 [-0.034, +3.148] | -0.420 [-2.338, +1.499] | -0.453 [-2.398, +1.492] |
| H600/pooled | BC_drop_insupport_L1 | +1.659 [+0.581, +2.737] | -0.147 [-0.633, +0.339] | +0.885 [+0.177, +1.593] | +0.881 [+0.151, +1.611] |
| both/p0.6 | L_MPC_p4 | +2.160 [+1.174, +3.147] | +0.055 [-0.001, +0.111] | +1.258 [+0.695, +1.821] | +1.338 [+0.767, +1.909] |
| both/p0.6 | L_MPC_cap | +1.975 [+1.118, +2.832] | +0.041 [-0.012, +0.095] | +1.146 [+0.664, +1.628] | +1.173 [+0.711, +1.635] |
| both/p0.6 | BC_MPC_student_L1 | +2.361 [+0.551, +4.171] | +2.626 [+0.778, +4.474] | +2.474 [+1.127, +3.821] | +3.024 [+1.839, +4.209] |
| both/p0.6 | BC_drop_insupport_L1 | +1.991 [+1.250, +2.733] | -0.055 [-0.864, +0.755] | +1.115 [+0.537, +1.692] | +1.244 [+0.691, +1.797] |
| both/p0.85 | L_MPC_p4 | +3.473 [+2.491, +4.455] | +0.116 [-0.047, +0.279] | +2.034 [+1.440, +2.629] | +2.143 [+1.561, +2.725] |
| both/p0.85 | L_MPC_cap | +3.091 [+2.344, +3.837] | +0.080 [-0.031, +0.191] | +1.801 [+1.368, +2.233] | +1.870 [+1.452, +2.288] |
| both/p0.85 | BC_MPC_student_L1 | +0.526 [-1.357, +2.409] | +2.156 [+0.386, +3.926] | +1.225 [-0.162, +2.611] | +1.710 [+0.519, +2.901] |
| both/p0.85 | BC_drop_insupport_L1 | +2.457 [+1.527, +3.387] | +0.057 [-0.259, +0.374] | +1.429 [+0.869, +1.989] | +1.478 [+0.915, +2.040] |
| both/p1 | L_MPC_p4 | +4.223 [+2.997, +5.450] | +0.039 [-0.119, +0.197] | +2.430 [+1.722, +3.139] | +2.560 [+1.847, +3.274] |
| both/p1 | L_MPC_cap | +4.001 [+2.872, +5.130] | +0.041 [-0.137, +0.218] | +2.304 [+1.649, +2.958] | +2.407 [+1.779, +3.034] |
| both/p1 | BC_MPC_student_L1 | -0.796 [-2.847, +1.255] | +0.973 [-0.538, +2.484] | -0.038 [-1.524, +1.448] | +0.349 [-1.055, +1.753] |
| both/p1 | BC_drop_insupport_L1 | +3.080 [+2.242, +3.918] | +0.143 [-0.240, +0.527] | +1.821 [+1.295, +2.347] | +1.941 [+1.450, +2.433] |
| both/p1.15 | L_MPC_p4 | +3.759 [+2.636, +4.881] | +0.070 [-0.254, +0.394] | +2.178 [+1.482, +2.874] | +2.496 [+1.749, +3.242] |
| both/p1.15 | L_MPC_cap | +3.554 [+2.398, +4.710] | +0.124 [-0.337, +0.585] | +2.084 [+1.364, +2.804] | +2.390 [+1.587, +3.193] |
| both/p1.15 | BC_MPC_student_L1 | -0.342 [-3.137, +2.453] | -0.058 [-2.251, +2.135] | -0.221 [-2.604, +2.163] | -0.362 [-2.618, +1.894] |
| both/p1.15 | BC_drop_insupport_L1 | +2.237 [+0.729, +3.745] | +0.098 [-0.277, +0.474] | +1.320 [+0.463, +2.177] | +1.558 [+0.707, +2.409] |
| Block 1 | L_MPC_p4 | +3.948 [+2.493, +5.402] | +0.189 [+0.030, +0.349] | +2.337 [+1.456, +3.218] | +2.658 [+1.793, +3.523] |
| Block 1 | L_MPC_cap | +3.704 [+2.492, +4.917] | +0.199 [-0.041, +0.439] | +2.202 [+1.481, +2.923] | +2.535 [+1.813, +3.257] |
| Block 1 | BC_MPC_student_L1 | +1.072 [-1.578, +3.722] | +1.496 [-0.542, +3.534] | +1.254 [-0.888, +3.395] | +1.310 [-0.857, +3.478] |
| Block 1 | BC_drop_insupport_L1 | +2.877 [+1.877, +3.877] | +0.100 [-0.474, +0.674] | +1.687 [+0.895, +2.478] | +1.951 [+1.190, +2.712] |
| Block 2 | L_MPC_p4 | +2.860 [+1.366, +4.353] | -0.050 [-0.223, +0.123] | +1.613 [+0.799, +2.427] | +1.817 [+0.935, +2.699] |
| Block 2 | L_MPC_cap | +2.606 [+1.420, +3.792] | -0.056 [-0.270, +0.158] | +1.465 [+0.822, +2.109] | +1.603 [+0.899, +2.307] |
| Block 2 | BC_MPC_student_L1 | -0.198 [-2.634, +2.238] | +1.353 [-0.677, +3.382] | +0.467 [-1.591, +2.524] | +0.468 [-1.574, +2.509] |
| Block 2 | BC_drop_insupport_L1 | +2.006 [+0.512, +3.500] | +0.022 [-0.342, +0.387] | +1.156 [+0.302, +2.009] | +1.235 [+0.396, +2.075] |

### Intermediate steps

At f=0.35 and B=2 the core gains are +0.294 [-0.393, +0.981] for p4 MPC, +0.293 [-0.394, +0.981] for capacity MPC, -2.256 [-3.477, -1.035] for frozen BC and +0.009 [-0.549, +0.567] for dropout BC. Moving from one to two berths accounts for almost the entire drop in live gain at f=0.70.

B12 and B24 are successive falls in G at f=0.70. B step difference is B12 minus B24. The low and high f steps at B=2 are successive increases in G from 0 to 0.35 to 0.70. The f step difference subtracts low from high. Berth increments have unequal widths. The center comparison subtracts the mean G of the four corners.

| Live policy | Contrast | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| L_MPC_p4 | B12 | +2.496 [+2.030, +2.962] | +0.050 [-0.035, +0.135] | +1.448 [+1.189, +1.707] | +1.676 [+1.386, +1.965] |
| L_MPC_p4 | B24 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| L_MPC_p4 | B_step_difference | +2.496 [+2.030, +2.962] | +0.050 [-0.035, +0.135] | +1.448 [+1.189, +1.707] | +1.676 [+1.386, +1.965] |
| L_MPC_p4 | B2_f_low | +0.294 [-0.393, +0.981] | -0.499 [-0.976, -0.023] | -0.046 [-0.454, +0.362] | +0.169 [-0.236, +0.573] |
| L_MPC_p4 | B2_f_high | +2.862 [+1.592, +4.133] | +0.939 [+0.324, +1.555] | +2.038 [+1.260, +2.817] | +2.001 [+1.177, +2.826] |
| L_MPC_p4 | B2_f_step_difference | +2.568 [+1.107, +4.029] | +1.439 [+0.638, +2.239] | +2.084 [+1.294, +2.874] | +1.833 [+0.998, +2.667] |
| L_MPC_p4 | center_minus_corner_mean | -1.681 [-2.346, -1.016] | -0.727 [-1.128, -0.327] | -1.272 [-1.617, -0.927] | -1.195 [-1.566, -0.824] |
| L_MPC_cap | B12 | +2.499 [+2.032, +2.965] | +0.050 [-0.035, +0.135] | +1.449 [+1.191, +1.708] | +1.677 [+1.387, +1.967] |
| L_MPC_cap | B24 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| L_MPC_cap | B_step_difference | +2.499 [+2.032, +2.965] | +0.050 [-0.035, +0.135] | +1.449 [+1.191, +1.708] | +1.677 [+1.387, +1.967] |
| L_MPC_cap | B2_f_low | +0.293 [-0.394, +0.981] | -1.103 [-1.557, -0.649] | -0.305 [-0.726, +0.116] | -0.081 [-0.496, +0.333] |
| L_MPC_cap | B2_f_high | +2.868 [+1.601, +4.135] | +0.650 [+0.059, +1.242] | +1.918 [+1.174, +2.661] | +1.911 [+1.118, +2.704] |
| L_MPC_cap | B2_f_step_difference | +2.574 [+1.113, +4.036] | +1.753 [+0.976, +2.531] | +2.223 [+1.452, +2.993] | +1.992 [+1.175, +2.810] |
| L_MPC_cap | center_minus_corner_mean | -1.748 [-2.424, -1.071] | -0.884 [-1.272, -0.495] | -1.378 [-1.719, -1.036] | -1.318 [-1.685, -0.950] |
| BC_MPC_student_L1 | B12 | +5.377 [+3.544, +7.210] | +2.819 [+2.059, +3.578] | +4.280 [+3.163, +5.398] | +4.748 [+3.643, +5.853] |
| BC_MPC_student_L1 | B24 | -0.002 [-0.005, +0.001] | +0.000 [+0.000, +0.000] | -0.001 [-0.003, +0.001] | -0.001 [-0.003, +0.001] |
| BC_MPC_student_L1 | B_step_difference | +5.378 [+3.546, +7.211] | +2.819 [+2.059, +3.578] | +4.281 [+3.164, +5.399] | +4.749 [+3.644, +5.854] |
| BC_MPC_student_L1 | B2_f_low | +0.340 [-0.803, +1.482] | +0.145 [-0.774, +1.063] | +0.256 [-0.618, +1.130] | +0.209 [-0.581, +0.998] |
| BC_MPC_student_L1 | B2_f_high | +2.359 [+1.663, +3.056] | +0.692 [+0.223, +1.161] | +1.645 [+1.169, +2.120] | +1.663 [+1.237, +2.089] |
| BC_MPC_student_L1 | B2_f_step_difference | +2.020 [+0.587, +3.452] | +0.547 [-0.638, +1.731] | +1.389 [+0.246, +2.531] | +1.454 [+0.455, +2.454] |
| BC_MPC_student_L1 | center_minus_corner_mean | -3.589 [-5.235, -1.943] | -1.327 [-2.175, -0.478] | -2.619 [-3.817, -1.422] | -2.879 [-3.993, -1.765] |
| BC_drop_insupport_L1 | B12 | +2.278 [+1.662, +2.894] | +0.173 [-0.111, +0.457] | +1.376 [+0.969, +1.783] | +1.550 [+1.134, +1.966] |
| BC_drop_insupport_L1 | B24 | -0.001 [-0.002, +0.001] | +0.000 [+0.000, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.002, +0.001] |
| BC_drop_insupport_L1 | B_step_difference | +2.279 [+1.663, +2.895] | +0.173 [-0.111, +0.457] | +1.377 [+0.969, +1.784] | +1.550 [+1.134, +1.967] |
| BC_drop_insupport_L1 | B2_f_low | +0.121 [-0.527, +0.769] | -0.462 [-0.860, -0.063] | -0.129 [-0.581, +0.323] | -0.077 [-0.495, +0.342] |
| BC_drop_insupport_L1 | B2_f_high | +1.707 [+0.899, +2.514] | +0.280 [-0.013, +0.572] | +1.095 [+0.688, +1.503] | +1.115 [+0.643, +1.587] |
| BC_drop_insupport_L1 | B2_f_step_difference | +1.586 [+0.809, +2.363] | +0.741 [+0.236, +1.247] | +1.224 [+0.750, +1.697] | +1.192 [+0.725, +1.658] |
| BC_drop_insupport_L1 | center_minus_corner_mean | -1.322 [-1.678, -0.965] | -0.442 [-0.687, -0.197] | -0.945 [-1.174, -0.716] | -0.972 [-1.186, -0.759] |

### Parking and separation controls

The bridge compares parked minus inline at B=1. The split check compares separate inline lanes minus shared parking at f=0, B=4, so it changes both parking and lane geometry. ΔG is the corresponding change in restricted-minus-live gain. The JSON gives every arm and pressure.

| Comparison | Live policy | Core cost change | All cost change | ΔG core | ΔG all |
|---|---|---|---|---|---|
| bridge/f0.7 | L_MPC_p4 | +1.805 [+1.087, +2.523] | +2.091 [+1.395, +2.787] | +0.610 [-0.057, +1.277] | +0.174 [-0.184, +0.531] |
| bridge/f0.7 | L_MPC_cap | +1.804 [+1.087, +2.520] | +2.081 [+1.386, +2.776] | +0.611 [-0.053, +1.276] | +0.181 [-0.177, +0.539] |
| bridge/f0.7 | BC_MPC_student_L1 | +1.709 [+0.998, +2.420] | +1.993 [+1.290, +2.695] | +0.524 [+0.209, +0.840] | +0.081 [-0.196, +0.358] |
| bridge/f0.7 | BC_drop_insupport_L1 | +1.791 [+1.026, +2.557] | +1.843 [+1.040, +2.645] | +0.228 [-0.142, +0.597] | +0.052 [-0.165, +0.269] |
| bridge/f0 | L_MPC_p4 | +2.559 [+1.413, +3.704] | +2.553 [+1.723, +3.383] | -0.135 [-0.446, +0.177] | -0.061 [-0.227, +0.106] |
| bridge/f0 | L_MPC_cap | +2.579 [+1.532, +3.627] | +2.565 [+1.780, +3.351] | -0.183 [-0.475, +0.110] | -0.089 [-0.245, +0.066] |
| bridge/f0 | BC_MPC_student_L1 | +2.190 [+1.443, +2.938] | +2.177 [+1.517, +2.837] | +0.017 [-0.382, +0.416] | +0.131 [-0.270, +0.532] |
| bridge/f0 | BC_drop_insupport_L1 | +2.122 [+1.098, +3.146] | +2.222 [+1.492, +2.952] | +0.115 [-0.110, +0.341] | +0.055 [-0.177, +0.287] |
| split_lanes/f0 | L_MPC_p4 | -2.296 [-3.010, -1.582] | -2.351 [-2.941, -1.762] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| split_lanes/f0 | L_MPC_cap | -2.296 [-3.010, -1.582] | -2.351 [-2.941, -1.762] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| split_lanes/f0 | BC_MPC_student_L1 | -2.206 [-2.729, -1.684] | -2.201 [-2.638, -1.764] | +0.308 [-0.083, +0.699] | +0.125 [-0.149, +0.398] |
| split_lanes/f0 | BC_drop_insupport_L1 | -2.126 [-2.765, -1.486] | -2.174 [-2.698, -1.651] | -0.001 [-0.107, +0.106] | -0.008 [-0.081, +0.066] |

### Mechanism and welfare ledger

At f=0.70 and B=1, live p4 MPC gains +5.653 [+4.232, +7.074] core seconds. Berth waiting falls from 225.03 to 43.91 bus seconds and core denials from 77.30 to 62.09. Average reassignments change from 942.01 to 941.65. The totals alone cannot identify which riders switched.

Legacy `berth_delay_s` accumulates approach delays charged by the motion engine, including clearance. Some parking paths bypass this counter. Mechanism `berth_wait_s` (Wait, stored as `berth_wait_bus_s` and exported as `berth_wait_seconds`) integrates full occupancy from projected free approach to admission in bus-seconds. Blocked counts visits with positive wait. `queued_at_full_pair` is an event captured in `saturation_events` when a new B=2 arrival joins a queue behind two admitted buses. Its trigger can precede the projected free approach. For zero on day 14012 at H360, ρ=0.5, p=1, f=0.35, B=2 the legacy counter is zero and Wait is 38. Two triggered recipient runs have zero Wait.

Order counts reversals from arrival to departure. Schedule counts launch-to-arrival inversions. Reassigned counts flexible riders boarding a different carrier from their captive assignment. These are trajectory diagnostics. They do not estimate causal mediation. The JSON includes paired differences, sentinel ledgers and every controller.
#### L_MPC_p4

| Layout | View | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h | Wait | Blocked | Order | Schedule | Reassigned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0.35/B1 | L0 | 761.537 | 793.711 | 775.326 | 754.950 | 43.90 / 55.42 | 1.00000 / 0.98974 | 25.999 | 171.54 | 6.65 | 0.00 | 3.12 | 470.99 |
| f0.35/B1 | L | 759.972 | 794.167 | 774.627 | 753.920 | 40.41 / 54.95 | 1.00000 / 0.98975 | 26.018 | 77.63 | 3.96 | 0.00 | 5.34 | 471.27 |
| f0.35/B2 | L0 | 759.098 | 793.574 | 773.874 | 753.238 | 43.00 / 55.23 | 1.00000 / 0.98974 | 25.942 | 0.00 | 0.00 | 2.02 | 1.23 | 470.19 |
| f0.35/B2 | L | 758.804 | 794.074 | 773.920 | 753.069 | 40.55 / 54.81 | 1.00000 / 0.98975 | 25.996 | 0.00 | 0.00 | 1.12 | 4.21 | 470.96 |
| f0.35/B4 | L0 | 759.098 | 793.574 | 773.874 | 753.238 | 43.00 / 55.23 | 1.00000 / 0.98974 | 25.942 | 0.00 | 0.00 | 2.02 | 1.23 | 470.19 |
| f0.35/B4 | L | 758.804 | 794.074 | 773.920 | 753.069 | 40.55 / 54.81 | 1.00000 / 0.98975 | 25.996 | 0.00 | 0.00 | 1.12 | 4.21 | 470.96 |
| f0.7/B1 | L0 | 715.042 | 744.900 | 727.838 | 711.776 | 77.30 / 95.22 | 1.00000 / 0.99015 | 25.982 | 225.03 | 8.06 | 0.00 | 3.62 | 942.01 |
| f0.7/B1 | L | 709.389 | 744.410 | 724.398 | 707.930 | 62.09 / 93.97 | 1.00000 / 0.99018 | 26.055 | 43.91 | 2.23 | 0.00 | 5.38 | 941.65 |
| f0.7/B2 | L0 | 712.236 | 744.776 | 726.182 | 709.846 | 70.38 / 95.01 | 1.00000 / 0.99015 | 25.907 | 0.00 | 0.00 | 3.00 | 1.48 | 940.47 |
| f0.7/B2 | L | 709.080 | 744.336 | 724.190 | 707.676 | 61.05 / 93.61 | 1.00000 / 0.99018 | 26.033 | 0.00 | 0.00 | 0.80 | 5.36 | 941.30 |
| f0.7/B4 | L0 | 712.236 | 744.776 | 726.182 | 709.846 | 70.38 / 95.01 | 1.00000 / 0.99015 | 25.907 | 0.00 | 0.00 | 3.00 | 1.48 | 940.47 |
| f0.7/B4 | L | 709.080 | 744.336 | 724.190 | 707.676 | 61.05 / 93.61 | 1.00000 / 0.99018 | 26.033 | 0.00 | 0.00 | 0.80 | 5.36 | 941.30 |
| f0/B1 | L0 | 813.715 | 850.274 | 829.383 | 805.191 | 38.41 / 43.32 | 1.00000 / 0.98934 | 26.060 | 94.81 | 4.40 | 0.00 | 2.78 | 0.00 |
| f0/B1 | L | 814.623 | 850.294 | 829.910 | 805.753 | 39.27 / 43.45 | 1.00000 / 0.98934 | 26.053 | 103.46 | 5.37 | 0.00 | 5.12 | 0.00 |
| f0/B2 | L0 | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B2 | L | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B4 | L0 | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B4 | L | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |

#### L_MPC_cap

| Layout | View | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h | Wait | Blocked | Order | Schedule | Reassigned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0.35/B1 | L0 | 761.537 | 793.710 | 775.325 | 754.951 | 43.90 / 55.42 | 1.00000 / 0.98974 | 25.999 | 171.54 | 6.65 | 0.00 | 3.12 | 470.99 |
| f0.35/B1 | L | 759.945 | 794.774 | 774.872 | 754.147 | 40.39 / 54.95 | 1.00000 / 0.98975 | 26.034 | 73.11 | 3.67 | 0.00 | 5.34 | 471.27 |
| f0.35/B2 | L0 | 759.098 | 793.573 | 773.873 | 753.238 | 43.00 / 55.23 | 1.00000 / 0.98974 | 25.942 | 0.00 | 0.00 | 2.02 | 1.23 | 470.19 |
| f0.35/B2 | L | 758.805 | 794.676 | 774.178 | 753.320 | 40.55 / 54.81 | 1.00000 / 0.98975 | 26.015 | 0.00 | 0.00 | 1.12 | 4.22 | 470.96 |
| f0.35/B4 | L0 | 759.098 | 793.573 | 773.873 | 753.238 | 43.00 / 55.23 | 1.00000 / 0.98974 | 25.942 | 0.00 | 0.00 | 2.02 | 1.23 | 470.19 |
| f0.35/B4 | L | 758.805 | 794.676 | 774.178 | 753.320 | 40.55 / 54.81 | 1.00000 / 0.98975 | 26.015 | 0.00 | 0.00 | 1.12 | 4.22 | 470.96 |
| f0.7/B1 | L0 | 715.042 | 744.898 | 727.837 | 711.773 | 77.30 / 95.22 | 1.00000 / 0.99015 | 25.981 | 225.03 | 8.06 | 0.00 | 3.62 | 942.01 |
| f0.7/B1 | L | 709.382 | 745.300 | 724.775 | 708.265 | 62.09 / 93.97 | 1.00000 / 0.99018 | 26.081 | 43.93 | 2.22 | 0.00 | 5.38 | 941.67 |
| f0.7/B2 | L0 | 712.236 | 744.774 | 726.181 | 709.843 | 70.38 / 95.01 | 1.00000 / 0.99015 | 25.906 | 0.00 | 0.00 | 3.00 | 1.48 | 940.47 |
| f0.7/B2 | L | 709.075 | 745.227 | 724.569 | 708.013 | 61.04 / 93.61 | 1.00000 / 0.99018 | 26.060 | 0.00 | 0.00 | 0.80 | 5.36 | 941.35 |
| f0.7/B4 | L0 | 712.236 | 744.774 | 726.181 | 709.843 | 70.38 / 95.01 | 1.00000 / 0.99015 | 25.906 | 0.00 | 0.00 | 3.00 | 1.48 | 940.47 |
| f0.7/B4 | L | 709.075 | 745.227 | 724.569 | 708.013 | 61.04 / 93.61 | 1.00000 / 0.99018 | 26.060 | 0.00 | 0.00 | 0.80 | 5.36 | 941.35 |
| f0/B1 | L0 | 813.701 | 850.274 | 829.375 | 805.187 | 38.41 / 43.32 | 1.00000 / 0.98934 | 26.059 | 94.75 | 4.39 | 0.00 | 2.78 | 0.00 |
| f0/B1 | L | 814.358 | 850.295 | 829.760 | 805.578 | 39.03 / 43.51 | 1.00000 / 0.98934 | 26.032 | 74.27 | 4.45 | 0.00 | 5.03 | 0.00 |
| f0/B2 | L0 | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B2 | L | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B4 | L0 | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |
| f0/B4 | L | 812.065 | 850.221 | 828.417 | 804.017 | 37.58 / 43.38 | 1.00000 / 0.98934 | 26.026 | 0.00 | 0.00 | 1.09 | 1.36 | 0.00 |

#### BC_MPC_student_L1

| Layout | View | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h | Wait | Blocked | Order | Schedule | Reassigned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0.35/B1 | L0 | 764.342 | 794.397 | 777.223 | 756.628 | 46.62 / 54.54 | 1.00000 / 0.98974 | 25.936 | 183.99 | 7.19 | 0.00 | 3.38 | 470.82 |
| f0.35/B1 | L | 761.885 | 794.805 | 775.993 | 755.170 | 42.10 / 55.13 | 1.00000 / 0.98975 | 25.943 | 59.42 | 3.13 | 0.00 | 5.36 | 471.12 |
| f0.35/B2 | L0 | 766.062 | 795.045 | 778.483 | 757.611 | 50.78 / 54.01 | 1.00000 / 0.98975 | 25.747 | 0.00 | 0.00 | 2.83 | 2.47 | 470.21 |
| f0.35/B2 | L | 768.318 | 798.408 | 781.213 | 760.476 | 54.49 / 53.54 | 1.00000 / 0.98972 | 25.584 | 0.01 | 0.01 | 2.18 | 5.88 | 470.33 |
| f0.35/B4 | L0 | 766.062 | 795.045 | 778.483 | 757.611 | 50.78 / 54.01 | 1.00000 / 0.98975 | 25.747 | 0.00 | 0.00 | 2.83 | 2.47 | 470.21 |
| f0.35/B4 | L | 768.317 | 798.408 | 781.213 | 760.476 | 54.49 / 53.54 | 1.00000 / 0.98972 | 25.584 | 0.00 | 0.00 | 2.18 | 5.88 | 470.33 |
| f0.7/B1 | L0 | 714.856 | 744.389 | 727.513 | 711.369 | 76.48 / 95.21 | 1.00000 / 0.99016 | 25.979 | 213.61 | 7.78 | 0.00 | 3.26 | 942.64 |
| f0.7/B1 | L | 709.376 | 744.241 | 724.318 | 707.823 | 62.43 / 94.81 | 1.00000 / 0.99018 | 26.049 | 43.37 | 2.10 | 0.00 | 5.38 | 943.05 |
| f0.7/B2 | L0 | 718.113 | 745.538 | 729.866 | 713.375 | 78.95 / 94.22 | 1.00000 / 0.99017 | 25.764 | 0.00 | 0.00 | 3.88 | 2.23 | 941.47 |
| f0.7/B2 | L | 718.009 | 748.208 | 730.952 | 714.576 | 82.29 / 93.71 | 1.00000 / 0.99016 | 25.668 | 0.13 | 0.02 | 2.68 | 5.55 | 941.74 |
| f0.7/B4 | L0 | 718.113 | 745.538 | 729.866 | 713.375 | 78.95 / 94.22 | 1.00000 / 0.99017 | 25.764 | 0.00 | 0.00 | 3.88 | 2.23 | 941.47 |
| f0.7/B4 | L | 718.008 | 748.208 | 730.951 | 714.575 | 82.29 / 93.71 | 1.00000 / 0.99016 | 25.668 | 0.00 | 0.00 | 2.69 | 5.57 | 941.74 |
| f0/B1 | L0 | 821.574 | 852.600 | 834.871 | 810.882 | 46.41 / 42.52 | 1.00000 / 0.98934 | 25.750 | 152.26 | 6.59 | 0.00 | 3.43 | 0.00 |
| f0/B1 | L | 819.231 | 854.712 | 834.437 | 810.097 | 41.63 / 42.60 | 1.00000 / 0.98939 | 26.113 | 89.87 | 4.43 | 0.00 | 4.23 | 0.00 |
| f0/B2 | L0 | 819.881 | 852.541 | 833.878 | 809.753 | 46.95 / 42.59 | 1.00000 / 0.98935 | 25.616 | 0.00 | 0.00 | 1.70 | 2.85 | 0.00 |
| f0/B2 | L | 822.476 | 856.048 | 836.864 | 812.826 | 50.00 / 42.91 | 1.00000 / 0.98940 | 25.572 | 0.00 | 0.00 | 1.29 | 4.85 | 0.00 |
| f0/B4 | L0 | 819.881 | 852.541 | 833.878 | 809.753 | 46.95 / 42.59 | 1.00000 / 0.98935 | 25.616 | 0.00 | 0.00 | 1.70 | 2.85 | 0.00 |
| f0/B4 | L | 822.476 | 856.048 | 836.864 | 812.826 | 50.00 / 42.91 | 1.00000 / 0.98940 | 25.572 | 0.00 | 0.00 | 1.29 | 4.85 | 0.00 |

#### BC_drop_insupport_L1

| Layout | View | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h | Wait | Blocked | Order | Schedule | Reassigned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0.35/B1 | L0 | 762.735 | 793.722 | 776.015 | 755.344 | 44.46 / 54.42 | 1.00000 / 0.98974 | 25.975 | 176.44 | 6.94 | 0.00 | 2.76 | 471.30 |
| f0.35/B1 | L | 761.584 | 794.137 | 775.535 | 754.761 | 41.80 / 54.91 | 1.00000 / 0.98973 | 25.960 | 97.93 | 4.73 | 0.00 | 5.38 | 471.10 |
| f0.35/B2 | L0 | 760.316 | 793.484 | 774.531 | 753.648 | 43.11 / 54.26 | 1.00000 / 0.98974 | 25.908 | 0.00 | 0.00 | 2.09 | 1.15 | 470.41 |
| f0.35/B2 | L | 760.308 | 794.019 | 774.755 | 753.835 | 40.73 / 54.45 | 1.00000 / 0.98973 | 25.912 | 0.00 | 0.00 | 1.81 | 4.94 | 470.09 |
| f0.35/B4 | L0 | 760.316 | 793.484 | 774.531 | 753.648 | 43.11 / 54.26 | 1.00000 / 0.98974 | 25.908 | 0.00 | 0.00 | 2.09 | 1.15 | 470.41 |
| f0.35/B4 | L | 760.308 | 794.019 | 774.755 | 753.835 | 40.73 / 54.45 | 1.00000 / 0.98973 | 25.912 | 0.00 | 0.00 | 1.81 | 4.94 | 470.09 |
| f0.7/B1 | L0 | 714.802 | 744.454 | 727.510 | 711.209 | 74.46 / 94.32 | 1.00000 / 0.99018 | 25.980 | 231.94 | 8.31 | 0.00 | 2.81 | 942.32 |
| f0.7/B1 | L | 710.808 | 744.536 | 725.263 | 708.732 | 65.33 / 94.24 | 1.00000 / 0.99017 | 25.990 | 79.26 | 3.53 | 0.00 | 5.38 | 942.87 |
| f0.7/B2 | L0 | 712.045 | 744.325 | 725.879 | 709.309 | 67.76 / 93.47 | 1.00000 / 0.99018 | 25.902 | 0.00 | 0.00 | 3.13 | 1.31 | 940.65 |
| f0.7/B2 | L | 710.329 | 744.580 | 725.008 | 708.382 | 64.35 / 93.71 | 1.00000 / 0.99016 | 25.943 | 0.04 | 0.00 | 1.52 | 5.26 | 941.43 |
| f0.7/B4 | L0 | 712.045 | 744.325 | 725.879 | 709.309 | 67.76 / 93.47 | 1.00000 / 0.99018 | 25.902 | 0.00 | 0.00 | 3.13 | 1.31 | 940.65 |
| f0.7/B4 | L | 710.329 | 744.580 | 725.008 | 708.381 | 64.35 / 93.71 | 1.00000 / 0.99016 | 25.943 | 0.00 | 0.00 | 1.52 | 5.26 | 941.43 |
| f0/B1 | L0 | 815.758 | 850.653 | 830.713 | 806.494 | 39.30 / 42.31 | 1.00000 / 0.98934 | 26.014 | 109.37 | 4.91 | 0.00 | 2.81 | 0.00 |
| f0/B1 | L | 816.035 | 850.614 | 830.854 | 806.649 | 39.65 / 42.36 | 1.00000 / 0.98934 | 26.006 | 106.40 | 4.93 | 0.00 | 4.38 | 0.00 |
| f0/B2 | L0 | 814.000 | 850.293 | 829.554 | 805.122 | 38.41 / 42.22 | 1.00000 / 0.98934 | 25.969 | 0.00 | 0.00 | 1.22 | 1.43 | 0.00 |
| f0/B2 | L | 814.112 | 850.367 | 829.650 | 805.233 | 38.44 / 42.26 | 1.00000 / 0.98934 | 25.967 | 0.00 | 0.00 | 1.24 | 1.83 | 0.00 |
| f0/B4 | L0 | 814.000 | 850.293 | 829.554 | 805.122 | 38.41 / 42.22 | 1.00000 / 0.98934 | 25.969 | 0.00 | 0.00 | 1.22 | 1.43 | 0.00 |
| f0/B4 | L | 814.112 | 850.367 | 829.650 | 805.233 | 38.44 / 42.26 | 1.00000 / 0.98934 | 25.967 | 0.00 | 0.00 | 1.24 | 1.83 | 0.00 |

### Fast capacity regression

A delayed entry reserves capacity until the atomic admission check, including when the mechanism ledger is disabled. Occupancy uses [arrival, departure). The four-launch 0/20/30/71 s fixture peaks at two in both modes. The separate four-bus SUMO failure at tick 378 remains excluded.

Replays matched 144 B=2 teacher episodes byte-for-byte on features and labels and 1,152 saved validation costs exactly. All 13,056 recipient rows and 768 donor occupancy records matched, with zero cached result changes. The original generations and checksums are preserved in cache_inputs. The verification sources are in inputs.

### Paired native interaction and unqueued parking checks

The 150 Stage 4.1 replays on two development days matched exactly across their mixed regimes. We restrict tick-by-tick identity claims to the tested inline B=1 domain. Shared parking at B=2 and B=4 is a microscopic approximation, even without a full-pair queue. The observed maxima below describe these tapes and policies only.

Both engines independently chose holds in SUMO 1.25.0 and fast replays at H360/σ75, ρ=0.5. The main comparison crosses days 14001–14004 at p=1 with four interaction corners and (f,B) = (0.70,2) and (0.35,2). Six policy executions per cell give 144 runs. Each live policy uses its own matched L0. Δ means native minus fast. The table averages daily I across four days. Maxima use individual executions for Y, paired cells for G and whole days for I. Counts cover both masks and all six cells. All 48 B=1 runs had positive full-occupancy waiting. The B=2 and B=4 runs had zero such waiting.

| Live policy | Outcome | I fast | I native | ΔI | Max abs ΔY | Max abs ΔG | Max abs ΔI | Actions Δ | Carrier switches |
|---|---|---|---|---|---|---|---|---|---|
| L_MPC_p4 | core | +5.646093750000 | +5.646093750000 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |
| L_MPC_p4 | all | +3.442366071429 | +3.442366071429 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |
| BC_MPC_student_L1@42 | core | -1.313515625000 | -1.313515625000 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |
| BC_MPC_student_L1@42 | all | -1.207946428571 | -1.207946428571 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |
| BC_drop_insupport_L1@42 | core | +4.335000000000 | +4.335000000000 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |
| BC_drop_insupport_L1@42 | all | +2.662500000000 | +2.662500000000 | +0.000000000000 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 0 | 0 |

Daily gains at all six designs and the integer cost totals for each execution are in the JSON. Each pair below gives fast / native daily interactions in seconds per entrant.

| Day | Live policy | Core I fast / native | All I fast / native |
|---|---|---|---|
| 14001 | L_MPC_p4 | +3.231250000 / +3.231250000 | +1.806607143 / +1.806607143 |
| 14001 | BC_MPC_student_L1@42 | -8.554375000 / -8.554375000 | -7.093035714 / -7.093035714 |
| 14001 | BC_drop_insupport_L1@42 | +2.874687500 / +2.874687500 | +1.261428571 / +1.261428571 |
| 14002 | L_MPC_p4 | +2.822812500 / +2.822812500 | +1.872321429 / +1.872321429 |
| 14002 | BC_MPC_student_L1@42 | +4.371562500 / +4.371562500 | +2.652142857 / +2.652142857 |
| 14002 | BC_drop_insupport_L1@42 | +4.704687500 / +4.704687500 | +3.203750000 / +3.203750000 |
| 14003 | L_MPC_p4 | +13.236875000 / +13.236875000 | +7.570000000 / +7.570000000 |
| 14003 | BC_MPC_student_L1@42 | +5.920625000 / +5.920625000 | +5.067678571 / +5.067678571 |
| 14003 | BC_drop_insupport_L1@42 | +4.726562500 / +4.726562500 | +2.805357143 / +2.805357143 |
| 14004 | L_MPC_p4 | +3.293437500 / +3.293437500 | +2.520535714 / +2.520535714 |
| 14004 | BC_MPC_student_L1@42 | -6.991875000 / -6.991875000 | -5.458571429 / -5.458571429 |
| 14004 | BC_drop_insupport_L1@42 | +5.034062500 / +5.034062500 | +3.379464286 / +3.379464286 |

#### Unqueued regression sentinels

The additional ten runs use the same headway, noise and ρ. Zero has no paired gain.

| Day | p | f | B | Executed policy | ΔY core | ΔY all | Visits Δ | Riders Δ | Actions Δ | Carrier switches |
|---|---|---|---|---|---|---|---|---|---|---|
| 14003 | 0.85 | 0.7 | 4 | L0_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14003 | 0.85 | 0.7 | 4 | L_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14003 | 0.85 | 0.7 | 4 | BC_MPC_student_L0@44 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14003 | 0.85 | 0.7 | 4 | BC_MPC_student_L1@44 | -0.004411764706 | -0.002521008403 | 3 | 12 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 2 | zero | -0.008750000000 | -0.005000000000 | 25 | 74 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 2 | L0_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 2 | L_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 4 | zero | -0.008125000000 | -0.004642857143 | 21 | 63 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 4 | L0_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |
| 14005 | 1.0 | 0.0 | 4 | L_MPC_p4 | +0.000000000000 | +0.000000000000 | 0 | 0 | 0 | 0 |


| Day | B | Live policy | G core fast | G core native | G all fast | G all native |
|---|---|---|---|---|---|---|
| 14003 | 4 | L_MPC_p4 | +2.712132352941 | +2.712132352941 | +1.500420168067 | +1.500420168067 |
| 14003 | 4 | BC_MPC_student_L1@44 | +2.620220588235 | +2.624632352941 | -1.793277310924 | -1.790756302521 |
| 14005 | 2 | L_MPC_p4 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 |
| 14005 | 4 | L_MPC_p4 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 |

Across 154 runs, 49 visits and 153 passenger records differed, with 0 changed holds and 0 changes of boarding vehicle. The four-day grid had 4 denial differences, 0 boarding and 0 alighting differences. The following maxima include the ten sentinels for Y and their matched pairs for G. Only the four complete days supply I.

| Outcome | Max abs ΔY | Max abs ΔG | Max abs ΔI |
|---|---|---|---|
| core | 0.008750000000 | 0.004411764706 | 0.000000000000 |
| all | 0.005000000000 | 0.002521008403 | 0.000000000000 |

Three parking approximations explain the observed limits. The five-second follower check can defer front-bus reinsertion even when a follower has braked or stopped. A queued refill assumes 29 m and seven seconds, although a rear-first opening can require only 14.5 m and about five seconds. On a shared tick, SUMO can exchange passengers before a neighboring bus departs, while fast service order can count a denial first. The 27 queue-triggered comparisons below measure a separate exposure. Neither sample bounds individual rider errors.

### Native checks at the two-berth boundary

Every fast replay with a full-pair queue triggered an additional native SUMO 1.25.0 check. The stop, second and arriving vehicle identify each event. ΔY is native minus fast core cost. Disagreements limit native interpretation of these cases. Rejected native trajectories have no native score. Donor days run the ordinary live policy to supply the rival history for the recipient shuffle. These diagnostics leave the complete fast factorial intact.

| Day | Role | Design | Executed policy | Recipient day and key | Queued arrival | Peak | Visits Δ | Riders Δ | Actions Δ | ΔY core | ΔY all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 14012 | recipient | H360 ρ0.5 p1 f0 | zero | 14012 zero | WB_trunk3 6160 B_WB_015 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14012 | recipient | H360 ρ0.5 p1.15 f0 | zero | 14012 zero | EB_trunk3 5797 B_EB_014 | 2 | 31 | 117 | 0 | +0.01195652 | +0.00683230 |
| 14012 | recipient | H360 ρ0.5 p0.6 f0.35 | zero | 14012 zero | EB_trunk3 5749 B_EB_014 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14012 | recipient | H360 ρ0.5 p0.85 f0.35 | zero | 14012 zero | EB_trunk3 5764 A_EB_014 | 2 | 18 | 54 | 0 | -0.01433824 | -0.00819328 |
| 14001 | recipient | H360 ρ0.5 p1 f0.35 | zero | 14001 zero | WB_trunk3 6669 B_WB_016 | 2 | 14 | 49 | 0 | -0.04593750 | -0.02625000 |
| 14001 | recipient | H360 ρ0.5 p1 f0.35 | BC_MPC_student_L1@43 | 14001 BC_MPC_student_L1@43 | WB_trunk3 6669 B_WB_016 | 2 | 14 | 49 | 0 | -0.04593750 | -0.02625000 |
| 14001 | recipient | H360 ρ0.5 p1 f0.35 | BC_MPC_student_L1@44 | 14001 BC_MPC_student_L1@44 | WB_trunk3 6669 B_WB_016 | 2 | 14 | 49 | 0 | -0.04593750 | -0.02625000 |
| 14012 | recipient | H360 ρ0.5 p1 f0.35 | zero | 14012 zero | EB_trunk3 5780 B_EB_014 | 2 | 12 | 25 | 0 | +0.00062500 | +0.00035714 |
| 14912 | donor | H360 ρ0.5 p1 f0.35 | BC_MPC_student_L1@42 | 14012 BC_MPC_student_L1_shuffled@42 | WB_trunk3 9427 B_WB_024 | 2 | 12 | 42 | 0 | -0.03750000 | -0.03000000 |
| 14912 | donor | H360 ρ0.5 p1 f0.35 | BC_MPC_student_L1@43 | 14012 BC_MPC_student_L1_shuffled@43 | WB_trunk3 9427 B_WB_024 | 2 | 12 | 42 | 0 | -0.03750000 | -0.03000000 |
| 14001 | recipient | H360 ρ0.5 p0.6 f0.7 | zero | 14001 zero | WB_trunk3 6622 B_WB_016 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p0.6 f0.7 | BC_MPC_student_L1@42 | 14001 BC_MPC_student_L1@42 | WB_trunk3 6622 B_WB_016 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p0.6 f0.7 | BC_MPC_student_L1@43 | 14001 BC_MPC_student_L1@43 | WB_trunk3 6622 B_WB_016 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p0.6 f0.7 | BC_MPC_student_L1@44 | 14001 BC_MPC_student_L1@44 | WB_trunk3 6622 B_WB_016 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14005 | recipient | H360 ρ0.5 p0.6 f0.7 | zero | 14005 zero | WB_trunk3 5426 A_WB_013 | 2 | 17 | 31 | 0 | -0.02604167 | -0.01488095 |
| 14005 | recipient | H360 ρ0.5 p0.6 f0.7 | BC_MPC_student_L1@44 | 14005 BC_MPC_student_L1@44 | WB_trunk3 5426 A_WB_013 | 2 | 17 | 31 | 0 | -0.02604167 | -0.01488095 |
| 14001 | recipient | H360 ρ0.5 p0.85 f0.7 | zero | 14001 zero | WB_trunk3 6642 A_WB_017 | 2 | 5 | 12 | 0 | -0.00882353 | -0.00504202 |
| 14001 | recipient | H360 ρ0.5 p0.85 f0.7 | BC_MPC_student_L1@44 | 14001 BC_MPC_student_L1@44 | WB_trunk3 6642 A_WB_017 | 2 | 5 | 12 | 0 | -0.00882353 | -0.00504202 |
| 14003 | recipient | H360 ρ0.5 p0.85 f0.7 | zero | 14003 zero | WB_trunk3 5411 A_WB_013 | 2 | 16 | 36 | 0 | +0.00514706 | +0.00294118 |
| 14005 | recipient | H360 ρ0.5 p0.85 f0.7 | zero | 14005 zero | EB_trunk3 7612 B_EB_019 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14012 | recipient | H360 ρ0.5 p0.85 f0.7 | zero | 14012 zero | EB_trunk3 5760 A_EB_014 | 2 | 7 | 27 | 0 | -0.01764706 | -0.01008403 |
| 14014 | recipient | H360 ρ0.5 p0.85 f0.7 | zero | 14014 zero | EB_trunk3 4083 A_EB_010 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p1 f0.7 | zero | 14001 zero | WB_trunk3 6654 A_WB_017 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p1 f0.7 | BC_MPC_student_L1@44 | 14001 BC_MPC_student_L1@44 | WB_trunk3 6654 A_WB_017 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14001 | recipient | H360 ρ0.5 p1 f0.7 | BC_drop_insupport_L1@43 | 14001 BC_drop_insupport_L1@43 | WB_trunk3 6651 A_WB_017 | 2 | 0 | 0 | 0 | +0.00000000 | +0.00000000 |
| 14012 | recipient | H360 ρ0.5 p1 f0.7 | zero | 14012 zero | EB_trunk3 5782 A_EB_014 | 2 | 3 | 32 | 0 | -0.02000000 | -0.01142857 |
| 14001 | recipient | H360 ρ0.5 p1.15 f0.7 | BC_drop_insupport_L1@43 | 14001 BC_drop_insupport_L1@43 | WB_trunk3 6672 B_WB_016 | 2 | 14 | 50 | 0 | -0.04076087 | -0.02329193 |

Of 27 admissible runs, 16 differed on visits or passengers. Maximum absolute ΔY was 0.045937500 core and 0.030000000 all. Changed actions totaled 0 and carrier switches totaled 0.

## 4C-1 · Physical correlation

**Calibration recovers part of the lost gain.** At κ=0, the broad core improvement is +0.253 [+0.121, +0.385] for MPC and +0.170 [+0.081, +0.258] for the frozen student. Across the same κ ladder, broad Var(X₁ + X₂) falls from 4572.5 to 2193.0 s². The change in traffic dispersion precludes attributing the entire gain reduction to forecast quality.

Across 960 physical tapes there are 37,120 distinct controller, fit and sensor outcomes in 4C, including 5,120 exact Stage 4.2 ledger matches. Clean sensor scores replay the controllers to recover missing forecast diagnostics and require integer equality against the prior cache. All cells use inline B=1, f=0.70. Broad contains the 16 recurring cells. Stressed takes just H360/σ75 and H600/σ120 at ρ=0.5, p=1. H180 adds four σ36 cells at both ρ and p levels.

Core-launch residuals use a shared first Gaussian draw and an independent second innovation. Each link rounds and clips before scoring. Lower κ changes both physical dispersion and first-link predictability. The frozen predictor extrapolates the first measured residual. Calibrated variants use α + βX₁ from the Stage 4.1 OFFLINE and VAL_P4 fit, frozen before development scoring.

| κ | Training pairs | α | β |
|---|---|---|---|
| 1.0 | 5120 | 0.000000 | 1.000000 |
| 0.5 | 5120 | 1.375093 | 0.492658 |
| 0.0 | 5120 | 2.496927 | 0.013943 |


| Scope | κ | Launch pairs | Corr | Var sum (s²) | Var difference (s²) |
|---|---|---|---|---|---|
| Broad | 1.0 | 16384 | 1.00000 | 4572.48 | 0.00 |
| Broad | 0.5 | 16384 | 0.49710 | 3332.51 | 1119.98 |
| Broad | 0.0 | 16384 | -0.00709 | 2192.99 | 2224.28 |
| Stressed | 1.0 | 2048 | 1.00000 | 6214.09 | 0.00 |
| Stressed | 0.5 | 2048 | 0.49331 | 4521.70 | 1534.92 |
| Stressed | 0.0 | 2048 | -0.00658 | 2988.52 | 3028.08 |
| H180 | 1.0 | 10240 | 1.00000 | 1248.31 | 0.00 |
| H180 | 0.5 | 10240 | 0.49267 | 911.87 | 310.02 |
| H180 | 0.0 | 10240 | -0.02007 | 599.17 | 623.71 |

### Broad

| κ | Contrast | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| 1.0 | L_MPC_p4 gain | +1.996 [+1.534, +2.458] | +0.260 [-0.125, +0.644] | +1.252 [+1.014, +1.490] | +1.469 [+1.168, +1.769] |
| 1.0 | L_MPC_p4_cal gain | +1.996 [+1.534, +2.458] | +0.260 [-0.125, +0.644] | +1.252 [+1.014, +1.490] | +1.469 [+1.168, +1.769] |
| 1.0 | BC_MPC_student_L1 gain | +1.937 [+1.446, +2.429] | +0.142 [-0.222, +0.506] | +1.168 [+0.858, +1.478] | +1.350 [+1.006, +1.694] |
| 1.0 | BC_MPC_student_L1_cal gain | +1.937 [+1.446, +2.429] | +0.142 [-0.222, +0.506] | +1.168 [+0.858, +1.478] | +1.350 [+1.006, +1.694] |
| 1.0 | L_MPC_p4_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 1.0 | BC_MPC_student_L1_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 0.5 | L_MPC_p4 gain | +0.878 [+0.447, +1.310] | +0.186 [-0.158, +0.530] | +0.581 [+0.342, +0.820] | +0.716 [+0.446, +0.986] |
| 0.5 | L_MPC_p4_cal gain | +0.919 [+0.515, +1.323] | +0.157 [-0.198, +0.511] | +0.592 [+0.379, +0.806] | +0.735 [+0.494, +0.976] |
| 0.5 | BC_MPC_student_L1 gain | +0.993 [+0.432, +1.553] | +0.068 [-0.280, +0.416] | +0.596 [+0.285, +0.908] | +0.705 [+0.379, +1.031] |
| 0.5 | BC_MPC_student_L1_cal gain | +1.056 [+0.518, +1.594] | +0.084 [-0.255, +0.422] | +0.639 [+0.343, +0.935] | +0.755 [+0.449, +1.061] |
| 0.5 | L_MPC_p4_cal frozen − cal | +0.041 [-0.058, +0.140] | -0.029 [-0.062, +0.003] | +0.011 [-0.049, +0.070] | +0.019 [-0.044, +0.083] |
| 0.5 | BC_MPC_student_L1_cal frozen − cal | +0.063 [+0.014, +0.112] | +0.016 [-0.021, +0.053] | +0.043 [+0.007, +0.079] | +0.050 [+0.003, +0.097] |
| 0.0 | L_MPC_p4 gain | +0.450 [+0.059, +0.841] | +0.120 [-0.176, +0.417] | +0.308 [+0.072, +0.545] | +0.350 [+0.114, +0.586] |
| 0.0 | L_MPC_p4_cal gain | +0.703 [+0.357, +1.048] | +0.152 [-0.158, +0.463] | +0.467 [+0.258, +0.675] | +0.534 [+0.334, +0.735] |
| 0.0 | BC_MPC_student_L1 gain | +0.475 [+0.059, +0.891] | +0.030 [-0.312, +0.371] | +0.284 [+0.041, +0.527] | +0.336 [+0.110, +0.563] |
| 0.0 | BC_MPC_student_L1_cal gain | +0.645 [+0.247, +1.042] | +0.068 [-0.270, +0.406] | +0.397 [+0.156, +0.638] | +0.462 [+0.239, +0.684] |
| 0.0 | L_MPC_p4_cal frozen − cal | +0.253 [+0.121, +0.385] | +0.032 [-0.044, +0.109] | +0.158 [+0.079, +0.238] | +0.184 [+0.081, +0.288] |
| 0.0 | BC_MPC_student_L1_cal frozen − cal | +0.170 [+0.081, +0.258] | +0.038 [-0.039, +0.115] | +0.113 [+0.047, +0.180] | +0.126 [+0.042, +0.209] |


| κ | Policy | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h |
|---|---|---|---|---|---|---|---|---|
| 1.0 | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| 1.0 | L_MPC_p4 | 774.779 | 816.371 | 792.604 | 771.236 | 7.38 / 18.42 | 1.00000 / 0.98617 | 24.712 |
| 1.0 | L_MPC_p4_cal | 774.779 | 816.371 | 792.604 | 771.236 | 7.38 / 18.42 | 1.00000 / 0.98617 | 24.712 |
| 1.0 | one_move_MPC_p8 | 776.673 | 818.615 | 794.648 | 773.008 | 5.93 / 18.45 | 1.00000 / 0.98617 | 24.782 |
| 1.0 | Laskaris_2018_merge | 783.225 | 818.034 | 798.143 | 776.491 | 11.43 / 17.61 | 1.00000 / 0.98615 | 24.471 |
| 1.0 | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| 1.0 | BC_MPC_student_L1 | 775.061 | 816.113 | 792.655 | 771.233 | 7.37 / 18.07 | 1.00000 / 0.98617 | 24.706 |
| 1.0 | BC_MPC_student_L1_cal | 775.061 | 816.113 | 792.655 | 771.233 | 7.37 / 18.07 | 1.00000 / 0.98617 | 24.706 |
| 1.0 | BC_drop_insupport_L1 | 775.875 | 816.231 | 793.170 | 771.774 | 8.62 / 18.01 | 1.00000 / 0.98617 | 24.643 |
| 1.0 | ArchB_drop_L1 | 778.124 | 826.340 | 798.788 | 776.874 | 3.81 / 20.67 | 1.00000 / 0.98621 | 25.237 |
| 0.5 | L0_MPC_p4 | 770.732 | 816.454 | 790.327 | 769.159 | 6.68 / 18.05 | 1.00000 / 0.98616 | 24.639 |
| 0.5 | L_MPC_p4 | 769.854 | 816.268 | 789.746 | 768.443 | 5.32 / 18.13 | 1.00000 / 0.98617 | 24.643 |
| 0.5 | L_MPC_p4_cal | 769.813 | 816.297 | 789.735 | 768.424 | 5.61 / 18.13 | 1.00000 / 0.98617 | 24.644 |
| 0.5 | one_move_MPC_p8 | 772.490 | 818.420 | 792.174 | 770.640 | 4.90 / 18.19 | 1.00000 / 0.98617 | 24.723 |
| 0.5 | Laskaris_2018_merge | 778.526 | 817.716 | 795.322 | 773.644 | 8.52 / 17.26 | 1.00000 / 0.98615 | 24.401 |
| 0.5 | BC_MPC_student_L0 | 770.944 | 816.119 | 790.305 | 769.069 | 6.61 / 17.98 | 1.00000 / 0.98616 | 24.634 |
| 0.5 | BC_MPC_student_L1 | 769.951 | 816.051 | 789.708 | 768.364 | 5.21 / 17.77 | 1.00000 / 0.98617 | 24.635 |
| 0.5 | BC_MPC_student_L1_cal | 769.888 | 816.035 | 789.665 | 768.314 | 5.38 / 17.80 | 1.00000 / 0.98617 | 24.636 |
| 0.5 | BC_drop_insupport_L1 | 770.728 | 816.041 | 790.148 | 768.790 | 6.23 / 17.70 | 1.00000 / 0.98617 | 24.579 |
| 0.5 | ArchB_drop_L1 | 773.159 | 826.123 | 795.858 | 774.045 | 2.46 / 20.46 | 1.00000 / 0.98621 | 25.165 |
| 0.0 | L0_MPC_p4 | 765.495 | 816.233 | 787.240 | 766.053 | 4.00 / 17.82 | 1.00000 / 0.98616 | 24.569 |
| 0.0 | L_MPC_p4 | 765.045 | 816.113 | 786.931 | 765.703 | 3.09 / 17.89 | 1.00000 / 0.98617 | 24.576 |
| 0.0 | L_MPC_p4_cal | 764.792 | 816.081 | 786.773 | 765.519 | 3.27 / 17.88 | 1.00000 / 0.98617 | 24.579 |
| 0.0 | one_move_MPC_p8 | 767.671 | 818.376 | 789.402 | 767.902 | 2.85 / 18.08 | 1.00000 / 0.98617 | 24.642 |
| 0.0 | Laskaris_2018_merge | 773.162 | 817.486 | 792.158 | 770.403 | 5.29 / 16.93 | 1.00000 / 0.98615 | 24.312 |
| 0.0 | BC_MPC_student_L0 | 765.632 | 815.928 | 787.187 | 765.951 | 3.90 / 17.72 | 1.00000 / 0.98616 | 24.561 |
| 0.0 | BC_MPC_student_L1 | 765.157 | 815.898 | 786.903 | 765.615 | 3.05 / 17.56 | 1.00000 / 0.98617 | 24.568 |
| 0.0 | BC_MPC_student_L1_cal | 764.987 | 815.860 | 786.790 | 765.489 | 3.31 / 17.57 | 1.00000 / 0.98617 | 24.573 |
| 0.0 | BC_drop_insupport_L1 | 765.803 | 815.779 | 787.221 | 765.903 | 3.76 / 17.48 | 1.00000 / 0.98617 | 24.512 |
| 0.0 | ArchB_drop_L1 | 768.782 | 825.891 | 793.258 | 771.556 | 1.25 / 20.36 | 1.00000 / 0.98621 | 25.094 |

### Stressed

| κ | Contrast | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| 1.0 | L_MPC_p4 gain | +6.137 [+4.583, +7.691] | -0.072 [-1.069, +0.926] | +3.476 [+2.363, +4.589] | +3.715 [+2.561, +4.870] |
| 1.0 | L_MPC_p4_cal gain | +6.137 [+4.583, +7.691] | -0.072 [-1.069, +0.926] | +3.476 [+2.363, +4.589] | +3.715 [+2.561, +4.870] |
| 1.0 | BC_MPC_student_L1 gain | +5.706 [+4.325, +7.087] | -0.035 [-1.023, +0.954] | +3.246 [+2.238, +4.253] | +3.571 [+2.562, +4.579] |
| 1.0 | BC_MPC_student_L1_cal gain | +5.706 [+4.325, +7.087] | -0.035 [-1.023, +0.954] | +3.246 [+2.238, +4.253] | +3.571 [+2.562, +4.579] |
| 1.0 | L_MPC_p4_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 1.0 | BC_MPC_student_L1_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 0.5 | L_MPC_p4 gain | +3.172 [+1.520, +4.824] | -0.646 [-1.579, +0.286] | +1.536 [+0.499, +2.573] | +1.785 [+0.668, +2.903] |
| 0.5 | L_MPC_p4_cal gain | +3.118 [+1.521, +4.715] | -0.719 [-1.652, +0.214] | +1.474 [+0.509, +2.438] | +1.738 [+0.701, +2.774] |
| 0.5 | BC_MPC_student_L1 gain | +3.263 [+1.160, +5.366] | -0.457 [-1.205, +0.290] | +1.669 [+0.364, +2.973] | +1.912 [+0.648, +3.176] |
| 0.5 | BC_MPC_student_L1_cal gain | +3.362 [+1.335, +5.388] | -0.389 [-1.105, +0.326] | +1.754 [+0.498, +3.011] | +2.012 [+0.805, +3.219] |
| 0.5 | L_MPC_p4_cal frozen − cal | -0.054 [-0.426, +0.318] | -0.073 [-0.212, +0.066] | -0.062 [-0.275, +0.152] | -0.048 [-0.279, +0.183] |
| 0.5 | BC_MPC_student_L1_cal frozen − cal | +0.099 [-0.099, +0.297] | +0.068 [-0.089, +0.225] | +0.086 [-0.031, +0.202] | +0.100 [-0.037, +0.237] |
| 0.0 | L_MPC_p4 gain | +1.642 [+0.325, +2.959] | -0.425 [-1.323, +0.472] | +0.756 [-0.152, +1.665] | +0.849 [-0.058, +1.756] |
| 0.0 | L_MPC_p4_cal gain | +2.290 [+1.045, +3.536] | -0.238 [-1.058, +0.583] | +1.207 [+0.378, +2.036] | +1.381 [+0.581, +2.181] |
| 0.0 | BC_MPC_student_L1 gain | +2.007 [+0.538, +3.475] | -0.619 [-1.356, +0.118] | +0.881 [-0.040, +1.803] | +0.996 [+0.155, +1.836] |
| 0.0 | BC_MPC_student_L1_cal gain | +2.241 [+0.830, +3.652] | -0.438 [-1.192, +0.317] | +1.093 [+0.189, +1.996] | +1.251 [+0.443, +2.060] |
| 0.0 | L_MPC_p4_cal frozen − cal | +0.648 [+0.257, +1.039] | +0.188 [-0.051, +0.426] | +0.451 [+0.163, +0.739] | +0.532 [+0.184, +0.879] |
| 0.0 | BC_MPC_student_L1_cal frozen − cal | +0.234 [+0.008, +0.461] | +0.181 [-0.054, +0.416] | +0.211 [+0.032, +0.391] | +0.256 [+0.033, +0.478] |


| κ | Policy | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h |
|---|---|---|---|---|---|---|---|---|
| 1.0 | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| 1.0 | L_MPC_p4 | 711.644 | 745.294 | 726.065 | 702.973 | 34.44 / 69.75 | 1.00000 / 0.99034 | 26.297 |
| 1.0 | L_MPC_p4_cal | 711.644 | 745.294 | 726.065 | 702.973 | 34.44 / 69.75 | 1.00000 / 0.99034 | 26.297 |
| 1.0 | one_move_MPC_p8 | 713.239 | 748.580 | 728.385 | 704.840 | 26.84 / 69.41 | 1.00000 / 0.99034 | 26.426 |
| 1.0 | Laskaris_2018_merge | 725.975 | 748.905 | 735.802 | 712.231 | 51.19 / 66.66 | 1.00000 / 0.99034 | 25.975 |
| 1.0 | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| 1.0 | BC_MPC_student_L1 | 711.997 | 744.982 | 726.133 | 702.864 | 33.98 / 68.14 | 1.00000 / 0.99033 | 26.287 |
| 1.0 | BC_MPC_student_L1_cal | 711.997 | 744.982 | 726.133 | 702.864 | 33.98 / 68.14 | 1.00000 / 0.99033 | 26.287 |
| 1.0 | BC_drop_insupport_L1 | 713.576 | 745.732 | 727.357 | 704.113 | 39.53 / 68.11 | 1.00000 / 0.99032 | 26.259 |
| 1.0 | ArchB_drop_L1 | 711.726 | 760.852 | 732.780 | 709.089 | 17.14 / 78.18 | 1.00000 / 0.99038 | 27.274 |
| 0.5 | L0_MPC_p4 | 707.067 | 744.608 | 723.156 | 700.538 | 33.25 / 68.22 | 1.00000 / 0.99032 | 26.063 |
| 0.5 | L_MPC_p4 | 703.895 | 745.254 | 721.620 | 698.753 | 25.59 / 68.44 | 1.00000 / 0.99034 | 26.177 |
| 0.5 | L_MPC_p4_cal | 703.949 | 745.327 | 721.682 | 698.800 | 27.34 / 68.53 | 1.00000 / 0.99034 | 26.182 |
| 0.5 | one_move_MPC_p8 | 707.612 | 747.958 | 724.904 | 701.738 | 23.66 / 68.19 | 1.00000 / 0.99034 | 26.337 |
| 0.5 | Laskaris_2018_merge | 717.822 | 748.277 | 730.874 | 707.692 | 40.41 / 65.00 | 1.00000 / 0.99034 | 25.889 |
| 0.5 | BC_MPC_student_L0 | 707.222 | 744.403 | 723.157 | 700.414 | 32.76 / 67.99 | 1.00000 / 0.99032 | 26.056 |
| 0.5 | BC_MPC_student_L1 | 703.959 | 744.860 | 721.488 | 698.502 | 24.61 / 66.57 | 1.00000 / 0.99033 | 26.167 |
| 0.5 | BC_MPC_student_L1_cal | 703.860 | 744.792 | 721.402 | 698.403 | 25.59 / 66.89 | 1.00000 / 0.99033 | 26.167 |
| 0.5 | BC_drop_insupport_L1 | 705.480 | 745.275 | 722.535 | 699.473 | 29.16 / 66.67 | 1.00000 / 0.99032 | 26.151 |
| 0.5 | ArchB_drop_L1 | 704.363 | 760.475 | 728.411 | 705.068 | 10.40 / 77.40 | 1.00000 / 0.99038 | 27.172 |
| 0.0 | L0_MPC_p4 | 697.410 | 744.481 | 717.583 | 695.125 | 20.41 / 67.09 | 1.00000 / 0.99032 | 25.926 |
| 0.0 | L_MPC_p4 | 695.768 | 744.906 | 716.827 | 694.276 | 15.06 / 67.25 | 1.00000 / 0.99034 | 26.064 |
| 0.0 | L_MPC_p4_cal | 695.119 | 744.718 | 716.376 | 693.744 | 15.91 / 67.09 | 1.00000 / 0.99034 | 26.061 |
| 0.0 | one_move_MPC_p8 | 699.370 | 747.984 | 720.204 | 697.268 | 13.97 / 67.78 | 1.00000 / 0.99034 | 26.193 |
| 0.0 | Laskaris_2018_merge | 708.396 | 747.546 | 725.174 | 702.152 | 25.69 / 63.19 | 1.00000 / 0.99034 | 25.749 |
| 0.0 | BC_MPC_student_L0 | 697.800 | 743.899 | 717.557 | 695.013 | 19.80 / 66.47 | 1.00000 / 0.99032 | 25.925 |
| 0.0 | BC_MPC_student_L1 | 695.793 | 744.518 | 716.675 | 694.017 | 15.04 / 65.88 | 1.00000 / 0.99033 | 26.053 |
| 0.0 | BC_MPC_student_L1_cal | 695.559 | 744.337 | 716.464 | 693.762 | 16.40 / 65.70 | 1.00000 / 0.99033 | 26.056 |
| 0.0 | BC_drop_insupport_L1 | 697.178 | 744.863 | 717.614 | 694.835 | 18.27 / 65.61 | 1.00000 / 0.99032 | 26.026 |
| 0.0 | ArchB_drop_L1 | 698.663 | 760.030 | 724.963 | 701.891 | 4.95 / 76.73 | 1.00000 / 0.99038 | 27.066 |

### H180

| κ | Contrast | Core | BG | All | Pooled |
|---|---|---|---|---|---|
| 1.0 | L_MPC_p4 gain | +6.641 [+5.998, +7.283] | +1.898 [+1.379, +2.418] | +4.608 [+4.111, +5.105] | +4.755 [+4.249, +5.262] |
| 1.0 | L_MPC_p4_cal gain | +6.641 [+5.998, +7.283] | +1.898 [+1.379, +2.418] | +4.608 [+4.111, +5.105] | +4.755 [+4.249, +5.262] |
| 1.0 | BC_MPC_student_L1 gain | +6.084 [+5.100, +7.068] | +1.190 [+0.326, +2.055] | +3.987 [+3.143, +4.831] | +4.147 [+3.347, +4.948] |
| 1.0 | BC_MPC_student_L1_cal gain | +6.084 [+5.100, +7.068] | +1.190 [+0.326, +2.055] | +3.987 [+3.143, +4.831] | +4.147 [+3.347, +4.948] |
| 1.0 | L_MPC_p4_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 1.0 | BC_MPC_student_L1_cal frozen − cal | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 0.5 | L_MPC_p4 gain | +4.741 [+4.200, +5.282] | +1.787 [+1.219, +2.354] | +3.475 [+3.152, +3.797] | +3.578 [+3.223, +3.933] |
| 0.5 | L_MPC_p4_cal gain | +4.706 [+4.129, +5.283] | +1.794 [+1.199, +2.389] | +3.458 [+3.070, +3.847] | +3.543 [+3.121, +3.966] |
| 0.5 | BC_MPC_student_L1 gain | +4.431 [+3.529, +5.333] | +1.158 [+0.309, +2.007] | +3.028 [+2.209, +3.848] | +3.134 [+2.378, +3.889] |
| 0.5 | BC_MPC_student_L1_cal gain | +4.484 [+3.674, +5.293] | +1.012 [+0.073, +1.950] | +2.996 [+2.192, +3.799] | +3.093 [+2.348, +3.838] |
| 0.5 | L_MPC_p4_cal frozen − cal | -0.035 [-0.211, +0.141] | +0.008 [-0.110, +0.125] | -0.017 [-0.140, +0.107] | -0.034 [-0.170, +0.102] |
| 0.5 | BC_MPC_student_L1_cal frozen − cal | +0.053 [-0.077, +0.183] | -0.146 [-0.334, +0.042] | -0.033 [-0.103, +0.038] | -0.041 [-0.114, +0.033] |
| 0.0 | L_MPC_p4 gain | +3.095 [+2.752, +3.437] | +1.711 [+1.120, +2.303] | +2.502 [+2.160, +2.844] | +2.542 [+2.182, +2.902] |
| 0.0 | L_MPC_p4_cal gain | +3.297 [+2.917, +3.676] | +1.632 [+1.016, +2.247] | +2.583 [+2.200, +2.967] | +2.620 [+2.210, +3.030] |
| 0.0 | BC_MPC_student_L1 gain | +3.057 [+2.042, +4.071] | +1.103 [+0.242, +1.964] | +2.219 [+1.317, +3.122] | +2.312 [+1.453, +3.172] |
| 0.0 | BC_MPC_student_L1_cal gain | +3.280 [+2.350, +4.209] | +0.805 [-0.122, +1.731] | +2.219 [+1.325, +3.113] | +2.307 [+1.430, +3.184] |
| 0.0 | L_MPC_p4_cal frozen − cal | +0.202 [+0.034, +0.370] | -0.079 [-0.206, +0.047] | +0.081 [-0.043, +0.206] | +0.078 [-0.055, +0.210] |
| 0.0 | BC_MPC_student_L1_cal frozen − cal | +0.223 [+0.083, +0.363] | -0.298 [-0.512, -0.084] | -0.000 [-0.096, +0.095] | -0.005 [-0.119, +0.109] |


| κ | Policy | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h |
|---|---|---|---|---|---|---|---|---|
| 1.0 | L0_MPC_p4 | 535.014 | 565.380 | 548.028 | 554.698 | 72.70 / 358.55 | 1.00000 / 0.99719 | 61.934 |
| 1.0 | L_MPC_p4 | 528.373 | 563.482 | 543.420 | 549.943 | 43.64 / 360.59 | 1.00000 / 0.99719 | 61.530 |
| 1.0 | L_MPC_p4_cal | 528.373 | 563.482 | 543.420 | 549.943 | 43.64 / 360.59 | 1.00000 / 0.99719 | 61.530 |
| 1.0 | one_move_MPC_p8 | 528.410 | 564.575 | 543.909 | 550.021 | 30.69 / 362.44 | 1.00000 / 0.99719 | 61.789 |
| 1.0 | Laskaris_2018_merge | 533.105 | 564.379 | 546.508 | 553.174 | 50.09 / 355.28 | 1.00000 / 0.99719 | 61.381 |
| 1.0 | BC_MPC_student_L0 | 535.147 | 566.235 | 548.470 | 555.102 | 66.84 / 360.76 | 1.00000 / 0.99719 | 62.039 |
| 1.0 | BC_MPC_student_L1 | 529.063 | 565.044 | 544.483 | 550.955 | 36.98 / 364.21 | 1.00000 / 0.99719 | 61.776 |
| 1.0 | BC_MPC_student_L1_cal | 529.063 | 565.044 | 544.483 | 550.955 | 36.98 / 364.21 | 1.00000 / 0.99719 | 61.776 |
| 1.0 | BC_drop_insupport_L1 | 531.923 | 564.689 | 545.966 | 552.654 | 53.29 / 359.77 | 1.00000 / 0.99719 | 61.574 |
| 1.0 | ArchB_drop_L1 | 532.518 | 569.278 | 548.272 | 554.747 | 32.32 / 371.72 | 1.00000 / 0.99719 | 62.244 |
| 0.5 | L0_MPC_p4 | 530.042 | 565.032 | 545.038 | 551.544 | 54.98 / 357.11 | 1.00000 / 0.99719 | 61.773 |
| 0.5 | L_MPC_p4 | 525.302 | 563.245 | 541.563 | 547.966 | 35.14 / 359.84 | 1.00000 / 0.99719 | 61.433 |
| 0.5 | L_MPC_p4_cal | 525.336 | 563.238 | 541.580 | 548.001 | 36.88 / 359.97 | 1.00000 / 0.99719 | 61.446 |
| 0.5 | one_move_MPC_p8 | 526.863 | 564.416 | 542.957 | 548.983 | 28.78 / 361.73 | 1.00000 / 0.99719 | 61.757 |
| 0.5 | Laskaris_2018_merge | 531.765 | 564.264 | 545.693 | 552.288 | 45.50 / 354.61 | 1.00000 / 0.99719 | 61.374 |
| 0.5 | BC_MPC_student_L0 | 530.540 | 565.945 | 545.714 | 552.190 | 51.38 / 359.78 | 1.00000 / 0.99719 | 61.892 |
| 0.5 | BC_MPC_student_L1 | 526.109 | 564.787 | 542.685 | 549.057 | 29.28 / 363.06 | 1.00000 / 0.99719 | 61.677 |
| 0.5 | BC_MPC_student_L1_cal | 526.057 | 564.933 | 542.718 | 549.097 | 28.93 / 363.78 | 1.00000 / 0.99719 | 61.700 |
| 0.5 | BC_drop_insupport_L1 | 528.546 | 564.385 | 543.905 | 550.478 | 43.48 / 358.74 | 1.00000 / 0.99719 | 61.462 |
| 0.5 | ArchB_drop_L1 | 529.046 | 569.104 | 546.214 | 552.588 | 26.08 / 370.90 | 1.00000 / 0.99719 | 62.072 |
| 0.0 | L0_MPC_p4 | 525.399 | 564.787 | 542.280 | 548.577 | 38.27 / 356.33 | 1.00000 / 0.99719 | 61.595 |
| 0.0 | L_MPC_p4 | 522.304 | 563.076 | 539.778 | 546.034 | 24.69 / 358.41 | 1.00000 / 0.99719 | 61.312 |
| 0.0 | L_MPC_p4_cal | 522.102 | 563.156 | 539.696 | 545.957 | 25.42 / 359.03 | 1.00000 / 0.99719 | 61.315 |
| 0.0 | one_move_MPC_p8 | 524.391 | 564.272 | 541.482 | 547.371 | 21.30 / 361.02 | 1.00000 / 0.99719 | 61.639 |
| 0.0 | Laskaris_2018_merge | 529.593 | 564.157 | 544.406 | 550.912 | 38.31 / 354.53 | 1.00000 / 0.99719 | 61.279 |
| 0.0 | BC_MPC_student_L0 | 526.416 | 565.738 | 543.268 | 549.601 | 37.16 / 358.82 | 1.00000 / 0.99719 | 61.728 |
| 0.0 | BC_MPC_student_L1 | 523.359 | 564.635 | 541.049 | 547.289 | 19.79 / 362.42 | 1.00000 / 0.99719 | 61.562 |
| 0.0 | BC_MPC_student_L1_cal | 523.136 | 564.933 | 541.049 | 547.294 | 19.43 / 363.33 | 1.00000 / 0.99719 | 61.592 |
| 0.0 | BC_drop_insupport_L1 | 525.329 | 564.229 | 542.000 | 548.463 | 32.28 / 357.86 | 1.00000 / 0.99719 | 61.334 |
| 0.0 | ArchB_drop_L1 | 526.132 | 568.969 | 544.491 | 550.792 | 18.98 / 370.53 | 1.00000 / 0.99719 | 61.920 |

## 4C-2 · Forecast-only changes

**Stale or missing rival messages are especially costly for the student.** The event-only student retains 96.6% of its clean broad core gain. The gain reverses to -1.274 [-1.937, -0.612] with 60 s delay and -2.134 [-2.922, -1.346] with 50% dropout. Despite larger arrival-order errors under q=0, that regime keeps a positive broad core gain. Order errors alone do not rank these information losses.

All 20,480 forecast runs share one κ=1 physical tape per day-cell across the eight regimes. Closed-loop service can change. q perturbs the standardized measured first-link residual on both receivers with independent noise per day and vehicle, replacing both time anchor and extrapolation until link two. Event-only uses realized stop messages with zero extrapolation. Delay and dropout affect rival messages only. Decisions use the sanitized snapshot. The original Laskaris factory accepts link_one only. Its event-only adapter calls the same frozen merge rule, 60 s clip and Pilot projection with the event-only view.

Retention divides mean gain by the corresponding positive clean mean gain. Gain loss subtracts the degraded gain from the clean gain. Uncertainty uses the linear contrasts. The two leads score predicted arrivals at stops 2–6 from actual departures with expected dwell removed. For trunk stops the closest predicted approaching other-line arrival gives the comparison. Order errors include unmatched ties. The table averages within-episode scores across fits, cells and days. JSON also gives event-pooled rates, forecast and pair counts, all fits and block checks.
### Broad

| Regime | Live policy | Core | BG | All | Pooled | Retained core / all | Core gain loss |
|---|---|---|---|---|---|---|---|
| clean | L_MPC_p4 | +1.996 [+1.534, +2.458] | +0.260 [-0.125, +0.644] | +1.252 [+1.014, +1.490] | +1.469 [+1.168, +1.769] | 100.0% / 100.0% | +0.000 [+0.000, +0.000] |
| clean | BC_MPC_student_L1 | +1.937 [+1.446, +2.429] | +0.142 [-0.222, +0.506] | +1.168 [+0.858, +1.478] | +1.350 [+1.006, +1.694] | 100.0% / 100.0% | +0.000 [+0.000, +0.000] |
| q05 | L_MPC_p4 | +1.148 [+0.661, +1.635] | -0.830 [-1.332, -0.328] | +0.300 [+0.080, +0.521] | +0.360 [+0.093, +0.628] | 57.5% / 24.0% | +0.848 [+0.610, +1.087] |
| q05 | BC_MPC_student_L1 | +1.472 [+1.013, +1.930] | -0.825 [-1.291, -0.359] | +0.487 [+0.161, +0.813] | +0.505 [+0.153, +0.858] | 76.0% / 41.7% | +0.466 [+0.373, +0.558] |
| q00 | L_MPC_p4 | +0.935 [+0.507, +1.363] | -1.108 [-1.605, -0.611] | +0.059 [-0.150, +0.269] | +0.058 [-0.196, +0.312] | 46.8% / 4.7% | +1.061 [+0.822, +1.300] |
| q00 | BC_MPC_student_L1 | +1.276 [+0.850, +1.701] | -1.093 [-1.575, -0.610] | +0.261 [-0.062, +0.583] | +0.229 [-0.108, +0.566] | 65.8% / 22.3% | +0.662 [+0.553, +0.770] |
| event_only | L_MPC_p4 | +1.665 [+1.214, +2.116] | +0.301 [-0.117, +0.719] | +1.080 [+0.849, +1.312] | +1.296 [+1.021, +1.572] | 83.4% / 86.3% | +0.331 [+0.159, +0.504] |
| event_only | BC_MPC_student_L1 | +1.871 [+1.391, +2.351] | +0.140 [-0.224, +0.505] | +1.129 [+0.819, +1.440] | +1.289 [+0.950, +1.629] | 96.6% / 96.7% | +0.066 [+0.014, +0.118] |
| delayed_30s | L_MPC_p4 | +1.485 [+1.030, +1.941] | -0.004 [-0.445, +0.437] | +0.847 [+0.593, +1.101] | +0.955 [+0.629, +1.280] | 74.4% / 67.7% | +0.511 [+0.273, +0.748] |
| delayed_30s | BC_MPC_student_L1 | +0.551 [+0.057, +1.044] | -0.424 [-0.862, +0.014] | +0.133 [-0.226, +0.492] | +0.151 [-0.248, +0.549] | 28.4% / 11.4% | +1.386 [+1.048, +1.725] |
| delayed_60s | L_MPC_p4 | +0.446 [+0.014, +0.877] | -0.255 [-0.731, +0.221] | +0.146 [-0.104, +0.395] | +0.072 [-0.224, +0.368] | 22.3% / 11.6% | +1.551 [+1.171, +1.930] |
| delayed_60s | BC_MPC_student_L1 | -1.274 [-1.937, -0.612] | -0.971 [-1.391, -0.550] | -1.144 [-1.597, -0.691] | -1.335 [-1.870, -0.799] | -65.8% / -98.0% | +3.212 [+2.547, +3.877] |
| missing_25pct | L_MPC_p4 | +0.688 [+0.205, +1.171] | +0.151 [-0.437, +0.740] | +0.458 [+0.128, +0.789] | +0.690 [+0.410, +0.970] | 34.5% / 36.6% | +1.308 [+0.890, +1.726] |
| missing_25pct | BC_MPC_student_L1 | +0.322 [-0.169, +0.813] | -0.331 [-0.917, +0.255] | +0.042 [-0.306, +0.390] | +0.167 [-0.163, +0.498] | 16.6% / 3.6% | +1.615 [+1.281, +1.949] |
| missing_50pct | L_MPC_p4 | -0.754 [-1.199, -0.309] | -0.064 [-0.762, +0.634] | -0.458 [-0.856, -0.061] | -0.342 [-0.607, -0.077] | -37.8% / -36.6% | +2.750 [+2.178, +3.323] |
| missing_50pct | BC_MPC_student_L1 | -2.134 [-2.922, -1.346] | -0.487 [-1.183, +0.209] | -1.428 [-1.935, -0.921] | -1.488 [-2.023, -0.952] | -110.2% / -122.3% | +4.071 [+3.403, +4.740] |


| Regime | Policy | 1 MAE | 1 RMSE | 1 order error | 2 MAE | 2 RMSE | 2 order error |
|---|---|---|---|---|---|---|---|
| clean | L0_MPC_p4 | 0.182 | 1.800 | 0.156% | 13.048 | 26.633 | 0.307% |
| clean | L_MPC_p4 | 0.058 | 0.745 | 0.021% | 13.036 | 26.623 | 0.176% |
| clean | BC_MPC_student_L0 | 0.178 | 1.775 | 0.158% | 12.952 | 26.584 | 0.309% |
| clean | BC_MPC_student_L1 | 0.059 | 0.748 | 0.022% | 12.959 | 26.602 | 0.177% |
| clean | one_move_MPC_p8 | 0.031 | 0.469 | 0.008% | 13.663 | 27.248 | 0.163% |
| clean | Laskaris_2018_merge | 0.058 | 0.701 | 0.016% | 12.461 | 26.415 | 0.170% |
| q05 | L0_MPC_p4 | 10.595 | 29.104 | 0.393% | 22.828 | 39.161 | 0.674% |
| q05 | L_MPC_p4 | 10.486 | 29.022 | 0.292% | 22.991 | 39.269 | 0.587% |
| q05 | BC_MPC_student_L0 | 10.591 | 29.099 | 0.392% | 22.762 | 39.101 | 0.665% |
| q05 | BC_MPC_student_L1 | 10.473 | 29.015 | 0.289% | 22.993 | 39.250 | 0.635% |
| q05 | one_move_MPC_p8 | 10.479 | 29.023 | 0.280% | 21.899 | 38.662 | 0.603% |
| q05 | Laskaris_2018_merge | 10.501 | 29.036 | 0.292% | 21.192 | 38.101 | 0.599% |
| q00 | L0_MPC_p4 | 13.948 | 38.946 | 0.574% | 26.057 | 46.584 | 0.778% |
| q00 | L_MPC_p4 | 13.838 | 38.885 | 0.467% | 26.267 | 46.653 | 0.700% |
| q00 | BC_MPC_student_L0 | 13.944 | 38.943 | 0.568% | 25.974 | 46.506 | 0.767% |
| q00 | BC_MPC_student_L1 | 13.826 | 38.880 | 0.465% | 26.279 | 46.671 | 0.722% |
| q00 | one_move_MPC_p8 | 13.826 | 38.883 | 0.442% | 24.872 | 45.486 | 0.690% |
| q00 | Laskaris_2018_merge | 13.854 | 38.896 | 0.442% | 24.155 | 44.968 | 0.668% |
| event_only | L0_MPC_p4 | 3.441 | 11.920 | 0.259% | 15.582 | 28.630 | 0.480% |
| event_only | L_MPC_p4 | 3.330 | 11.721 | 0.184% | 15.542 | 28.575 | 0.378% |
| event_only | BC_MPC_student_L0 | 3.437 | 11.908 | 0.257% | 15.454 | 28.539 | 0.467% |
| event_only | BC_MPC_student_L1 | 3.317 | 11.704 | 0.165% | 15.497 | 28.558 | 0.470% |
| event_only | one_move_MPC_p8 | 3.316 | 11.711 | 0.171% | 15.210 | 28.322 | 0.388% |
| event_only | Laskaris_2018_merge | 3.341 | 11.746 | 0.173% | 14.060 | 27.397 | 0.405% |
| delayed_30s | L0_MPC_p4 | 11.635 | 23.000 | 0.177% | 21.988 | 35.716 | 0.367% |
| delayed_30s | L_MPC_p4 | 11.738 | 23.118 | 0.042% | 22.110 | 35.927 | 0.306% |
| delayed_30s | BC_MPC_student_L0 | 11.539 | 22.949 | 0.181% | 21.817 | 35.576 | 0.363% |
| delayed_30s | BC_MPC_student_L1 | 11.611 | 23.046 | 0.073% | 21.967 | 35.799 | 0.332% |
| delayed_30s | one_move_MPC_p8 | 12.373 | 23.780 | 0.009% | 21.601 | 35.633 | 0.273% |
| delayed_30s | Laskaris_2018_merge | 11.094 | 22.710 | 0.021% | 19.611 | 33.371 | 0.285% |
| delayed_60s | L0_MPC_p4 | 13.363 | 26.785 | 0.183% | 23.441 | 37.780 | 0.392% |
| delayed_60s | L_MPC_p4 | 13.533 | 26.969 | 0.047% | 23.564 | 37.950 | 0.323% |
| delayed_60s | BC_MPC_student_L0 | 13.261 | 26.737 | 0.192% | 23.264 | 37.638 | 0.393% |
| delayed_60s | BC_MPC_student_L1 | 13.291 | 26.788 | 0.093% | 23.340 | 37.748 | 0.357% |
| delayed_60s | one_move_MPC_p8 | 14.340 | 27.748 | 0.016% | 23.234 | 37.874 | 0.292% |
| delayed_60s | Laskaris_2018_merge | 13.281 | 27.156 | 0.026% | 21.450 | 35.838 | 0.302% |
| missing_25pct | L0_MPC_p4 | 3.487 | 11.315 | 0.166% | 15.533 | 28.886 | 0.325% |
| missing_25pct | L_MPC_p4 | 3.316 | 10.994 | 0.066% | 15.140 | 28.552 | 0.239% |
| missing_25pct | BC_MPC_student_L0 | 3.450 | 11.254 | 0.170% | 15.402 | 28.793 | 0.329% |
| missing_25pct | BC_MPC_student_L1 | 3.300 | 10.976 | 0.035% | 15.112 | 28.556 | 0.230% |
| missing_25pct | one_move_MPC_p8 | 3.447 | 11.334 | 0.071% | 15.459 | 28.943 | 0.248% |
| missing_25pct | Laskaris_2018_merge | 3.244 | 11.006 | 0.067% | 14.463 | 28.054 | 0.250% |
| missing_50pct | L0_MPC_p4 | 7.996 | 18.968 | 0.191% | 18.742 | 32.282 | 0.378% |
| missing_50pct | L_MPC_p4 | 7.685 | 18.553 | 0.117% | 18.205 | 31.781 | 0.320% |
| missing_50pct | BC_MPC_student_L0 | 7.930 | 18.890 | 0.198% | 18.580 | 32.148 | 0.378% |
| missing_50pct | BC_MPC_student_L1 | 7.627 | 18.489 | 0.086% | 18.116 | 31.734 | 0.332% |
| missing_50pct | one_move_MPC_p8 | 7.880 | 18.834 | 0.120% | 18.421 | 32.016 | 0.279% |
| missing_50pct | Laskaris_2018_merge | 7.592 | 18.510 | 0.124% | 17.761 | 31.364 | 0.284% |


| Regime | Policy | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h |
|---|---|---|---|---|---|---|---|---|
| clean | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| clean | L_MPC_p4 | 774.779 | 816.371 | 792.604 | 771.236 | 7.38 / 18.42 | 1.00000 / 0.98617 | 24.712 |
| clean | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| clean | BC_MPC_student_L1 | 775.061 | 816.113 | 792.655 | 771.233 | 7.37 / 18.07 | 1.00000 / 0.98617 | 24.706 |
| clean | one_move_MPC_p8 | 776.673 | 818.615 | 794.648 | 773.008 | 5.93 / 18.45 | 1.00000 / 0.98617 | 24.782 |
| clean | Laskaris_2018_merge | 783.225 | 818.034 | 798.143 | 776.491 | 11.43 / 17.61 | 1.00000 / 0.98615 | 24.471 |
| q05 | L0_MPC_p4 | 776.780 | 816.631 | 793.859 | 772.708 | 9.76 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| q05 | L_MPC_p4 | 775.632 | 817.461 | 793.559 | 772.348 | 8.05 / 19.17 | 1.00000 / 0.98617 | 24.768 |
| q05 | BC_MPC_student_L0 | 776.998 | 816.254 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| q05 | BC_MPC_student_L1 | 775.527 | 817.079 | 793.335 | 772.078 | 7.95 / 18.83 | 1.00000 / 0.98617 | 24.748 |
| q05 | one_move_MPC_p8 | 778.369 | 819.812 | 796.130 | 774.802 | 7.48 / 19.50 | 1.00000 / 0.98617 | 24.879 |
| q05 | Laskaris_2018_merge | 784.879 | 818.563 | 799.315 | 777.783 | 13.13 / 17.91 | 1.00000 / 0.98615 | 24.542 |
| q00 | L0_MPC_p4 | 776.781 | 816.631 | 793.859 | 772.709 | 9.75 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| q00 | L_MPC_p4 | 775.846 | 817.739 | 793.800 | 772.651 | 8.04 / 19.55 | 1.00000 / 0.98617 | 24.783 |
| q00 | BC_MPC_student_L0 | 777.003 | 816.254 | 793.825 | 772.588 | 9.58 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| q00 | BC_MPC_student_L1 | 775.728 | 817.347 | 793.565 | 772.359 | 8.06 / 19.06 | 1.00000 / 0.98617 | 24.762 |
| q00 | one_move_MPC_p8 | 778.769 | 820.082 | 796.475 | 775.210 | 7.72 / 19.57 | 1.00000 / 0.98617 | 24.911 |
| q00 | Laskaris_2018_merge | 785.186 | 818.885 | 799.628 | 778.151 | 13.43 / 18.21 | 1.00000 / 0.98615 | 24.566 |
| event_only | L0_MPC_p4 | 776.779 | 816.632 | 793.859 | 772.708 | 9.75 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| event_only | L_MPC_p4 | 775.114 | 816.331 | 792.778 | 771.411 | 8.39 / 18.35 | 1.00000 / 0.98617 | 24.722 |
| event_only | BC_MPC_student_L0 | 777.000 | 816.256 | 793.824 | 772.587 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| event_only | BC_MPC_student_L1 | 775.129 | 816.116 | 792.695 | 771.297 | 7.95 / 18.08 | 1.00000 / 0.98617 | 24.703 |
| event_only | one_move_MPC_p8 | 777.408 | 818.638 | 795.078 | 773.498 | 6.91 / 18.46 | 1.00000 / 0.98617 | 24.794 |
| event_only | Laskaris_2018_merge | 784.250 | 818.095 | 798.755 | 777.188 | 12.68 / 17.61 | 1.00000 / 0.98615 | 24.481 |
| delayed_30s | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| delayed_30s | L_MPC_p4 | 775.290 | 816.635 | 793.009 | 771.750 | 7.96 / 18.48 | 1.00000 / 0.98617 | 24.733 |
| delayed_30s | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| delayed_30s | BC_MPC_student_L1 | 776.447 | 816.679 | 793.689 | 772.433 | 8.55 / 18.32 | 1.00000 / 0.98618 | 24.715 |
| delayed_30s | one_move_MPC_p8 | 776.784 | 818.893 | 794.831 | 773.208 | 5.83 / 18.49 | 1.00000 / 0.98617 | 24.806 |
| delayed_30s | Laskaris_2018_merge | 783.351 | 818.024 | 798.211 | 776.583 | 11.69 / 17.59 | 1.00000 / 0.98615 | 24.476 |
| delayed_60s | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| delayed_60s | L_MPC_p4 | 776.329 | 816.886 | 793.711 | 772.633 | 8.84 / 18.74 | 1.00000 / 0.98618 | 24.749 |
| delayed_60s | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| delayed_60s | BC_MPC_student_L1 | 778.273 | 817.225 | 794.967 | 773.918 | 10.64 / 18.61 | 1.00000 / 0.98618 | 24.704 |
| delayed_60s | one_move_MPC_p8 | 776.920 | 819.181 | 795.032 | 773.477 | 5.88 / 18.74 | 1.00000 / 0.98618 | 24.845 |
| delayed_60s | Laskaris_2018_merge | 783.836 | 818.524 | 798.702 | 777.125 | 11.74 / 17.78 | 1.00000 / 0.98615 | 24.510 |
| missing_25pct | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| missing_25pct | L_MPC_p4 | 776.087 | 816.480 | 793.398 | 772.015 | 8.86 / 18.39 | 1.00000 / 0.98615 | 24.640 |
| missing_25pct | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| missing_25pct | BC_MPC_student_L1 | 776.676 | 816.586 | 793.780 | 772.416 | 8.98 / 18.34 | 1.00000 / 0.98616 | 24.627 |
| missing_25pct | one_move_MPC_p8 | 777.411 | 818.063 | 794.833 | 773.310 | 7.45 / 18.61 | 1.00000 / 0.98616 | 24.715 |
| missing_25pct | Laskaris_2018_merge | 784.275 | 818.365 | 798.885 | 777.276 | 12.75 / 17.90 | 1.00000 / 0.98615 | 24.461 |
| missing_50pct | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.77 / 18.41 | 1.00000 / 0.98616 | 24.720 |
| missing_50pct | L_MPC_p4 | 777.529 | 816.695 | 794.315 | 773.046 | 10.46 / 18.48 | 1.00000 / 0.98615 | 24.607 |
| missing_50pct | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.57 / 18.29 | 1.00000 / 0.98616 | 24.715 |
| missing_50pct | BC_MPC_student_L1 | 779.132 | 816.742 | 795.251 | 774.071 | 12.29 / 18.48 | 1.00000 / 0.98617 | 24.552 |
| missing_50pct | one_move_MPC_p8 | 777.867 | 818.269 | 795.182 | 773.783 | 8.46 / 18.83 | 1.00000 / 0.98616 | 24.712 |
| missing_50pct | Laskaris_2018_merge | 785.484 | 820.195 | 800.360 | 778.865 | 13.62 / 18.86 | 1.00000 / 0.98615 | 24.499 |

### Stressed

| Regime | Live policy | Core | BG | All | Pooled | Retained core / all | Core gain loss |
|---|---|---|---|---|---|---|---|
| clean | L_MPC_p4 | +6.137 [+4.583, +7.691] | -0.072 [-1.069, +0.926] | +3.476 [+2.363, +4.589] | +3.715 [+2.561, +4.870] | 100.0% / 100.0% | +0.000 [+0.000, +0.000] |
| clean | BC_MPC_student_L1 | +5.706 [+4.325, +7.087] | -0.035 [-1.023, +0.954] | +3.246 [+2.238, +4.253] | +3.571 [+2.562, +4.579] | 100.0% / 100.0% | +0.000 [+0.000, +0.000] |
| q05 | L_MPC_p4 | +4.365 [+2.768, +5.962] | -2.125 [-3.296, -0.954] | +1.584 [+0.572, +2.595] | +1.615 [+0.589, +2.640] | 71.1% / 45.6% | +1.772 [+0.715, +2.828] |
| q05 | BC_MPC_student_L1 | +4.713 [+3.326, +6.100] | -1.954 [-2.978, -0.930] | +1.856 [+0.842, +2.869] | +1.861 [+0.833, +2.890] | 82.6% / 57.2% | +0.993 [+0.646, +1.340] |
| q00 | L_MPC_p4 | +4.050 [+2.542, +5.558] | -2.730 [-3.852, -1.607] | +1.144 [+0.192, +2.097] | +1.106 [+0.150, +2.062] | 66.0% / 32.9% | +2.087 [+1.026, +3.148] |
| q00 | BC_MPC_student_L1 | +4.335 [+3.053, +5.616] | -2.528 [-3.530, -1.526] | +1.393 [+0.454, +2.333] | +1.323 [+0.391, +2.255] | 76.0% / 42.9% | +1.371 [+1.021, +1.722] |
| event_only | L_MPC_p4 | +4.994 [+3.408, +6.581] | +0.046 [-1.061, +1.153] | +2.873 [+1.771, +3.976] | +3.140 [+2.036, +4.244] | 81.4% / 82.7% | +1.143 [+0.304, +1.982] |
| event_only | BC_MPC_student_L1 | +5.331 [+3.921, +6.740] | -0.068 [-1.059, +0.922] | +3.017 [+1.969, +4.065] | +3.286 [+2.239, +4.333] | 93.4% / 93.0% | +0.375 [+0.134, +0.617] |
| delayed_30s | L_MPC_p4 | +4.064 [+2.393, +5.735] | -0.336 [-1.408, +0.737] | +2.178 [+0.896, +3.461] | +2.158 [+0.788, +3.528] | 66.2% / 62.7% | +2.073 [+1.010, +3.135] |
| delayed_30s | BC_MPC_student_L1 | +1.369 [-0.318, +3.057] | -1.419 [-2.608, -0.230] | +0.174 [-1.140, +1.489] | -0.057 [-1.425, +1.311] | 24.0% / 5.4% | +4.336 [+3.203, +5.470] |
| delayed_60s | L_MPC_p4 | +0.919 [-0.392, +2.230] | -1.128 [-2.033, -0.224] | +0.042 [-0.895, +0.979] | -0.319 [-1.312, +0.674] | 15.0% / 1.2% | +5.218 [+3.803, +6.632] |
| delayed_60s | BC_MPC_student_L1 | -4.687 [-7.125, -2.248] | -2.620 [-3.839, -1.400] | -3.801 [-5.550, -2.051] | -4.355 [-6.107, -2.604] | -82.1% / -117.1% | +10.392 [+8.302, +12.483] |
| missing_25pct | L_MPC_p4 | +2.347 [+0.582, +4.111] | -1.101 [-2.153, -0.048] | +0.869 [-0.065, +1.804] | +1.300 [+0.303, +2.298] | 38.2% / 25.0% | +3.790 [+2.582, +4.998] |
| missing_25pct | BC_MPC_student_L1 | +1.367 [-0.174, +2.907] | -1.637 [-2.514, -0.761] | +0.079 [-0.832, +0.991] | +0.354 [-0.613, +1.321] | 24.0% / 2.4% | +4.339 [+3.441, +5.237] |
| missing_50pct | L_MPC_p4 | -1.555 [-2.898, -0.213] | -2.191 [-3.222, -1.159] | -1.828 [-2.502, -1.153] | -1.523 [-2.311, -0.735] | -25.3% / -52.6% | +7.692 [+6.241, +9.144] |
| missing_50pct | BC_MPC_student_L1 | -5.686 [-8.039, -3.332] | -2.649 [-3.627, -1.672] | -4.384 [-5.736, -3.033] | -4.345 [-5.886, -2.803] | -99.6% / -135.1% | +11.392 [+9.692, +13.092] |


| Regime | Policy | 1 MAE | 1 RMSE | 1 order error | 2 MAE | 2 RMSE | 2 order error |
|---|---|---|---|---|---|---|---|
| clean | L0_MPC_p4 | 0.547 | 4.457 | 0.433% | 15.442 | 31.923 | 0.710% |
| clean | L_MPC_p4 | 0.115 | 1.512 | 0.023% | 15.788 | 32.058 | 0.310% |
| clean | BC_MPC_student_L0 | 0.534 | 4.435 | 0.434% | 15.339 | 31.935 | 0.707% |
| clean | BC_MPC_student_L1 | 0.116 | 1.588 | 0.017% | 15.692 | 32.040 | 0.305% |
| clean | one_move_MPC_p8 | 0.063 | 1.033 | 0.017% | 16.666 | 32.902 | 0.304% |
| clean | Laskaris_2018_merge | 0.117 | 1.429 | 0.017% | 14.712 | 31.726 | 0.305% |
| q05 | L0_MPC_p4 | 11.175 | 30.189 | 0.842% | 25.240 | 43.387 | 1.298% |
| q05 | L_MPC_p4 | 10.805 | 29.886 | 0.545% | 25.772 | 43.503 | 1.007% |
| q05 | BC_MPC_student_L0 | 11.157 | 30.171 | 0.829% | 25.138 | 43.341 | 1.284% |
| q05 | BC_MPC_student_L1 | 10.746 | 29.849 | 0.469% | 25.598 | 43.324 | 1.046% |
| q05 | one_move_MPC_p8 | 10.821 | 29.921 | 0.530% | 24.328 | 43.154 | 1.122% |
| q05 | Laskaris_2018_merge | 10.865 | 29.943 | 0.579% | 23.005 | 42.337 | 1.162% |
| q00 | L0_MPC_p4 | 15.112 | 41.787 | 1.066% | 28.988 | 51.733 | 1.379% |
| q00 | L_MPC_p4 | 14.738 | 41.559 | 0.754% | 29.511 | 51.649 | 1.134% |
| q00 | BC_MPC_student_L0 | 15.094 | 41.775 | 1.059% | 28.851 | 51.650 | 1.362% |
| q00 | BC_MPC_student_L1 | 14.681 | 41.534 | 0.704% | 29.387 | 51.537 | 1.124% |
| q00 | one_move_MPC_p8 | 14.737 | 41.573 | 0.689% | 27.502 | 50.431 | 1.147% |
| q00 | Laskaris_2018_merge | 14.793 | 41.599 | 0.749% | 26.243 | 49.830 | 1.186% |
| event_only | L0_MPC_p4 | 4.455 | 14.791 | 0.609% | 18.232 | 34.284 | 0.990% |
| event_only | L_MPC_p4 | 4.074 | 14.105 | 0.415% | 18.339 | 34.210 | 0.669% |
| event_only | BC_MPC_student_L0 | 4.438 | 14.755 | 0.606% | 18.100 | 34.230 | 0.970% |
| event_only | BC_MPC_student_L1 | 4.015 | 14.020 | 0.276% | 18.154 | 34.071 | 0.841% |
| event_only | one_move_MPC_p8 | 4.066 | 14.149 | 0.331% | 17.736 | 33.949 | 0.895% |
| event_only | Laskaris_2018_merge | 4.119 | 14.201 | 0.346% | 15.989 | 32.804 | 0.911% |
| delayed_30s | L0_MPC_p4 | 15.377 | 31.809 | 0.409% | 26.863 | 44.915 | 0.755% |
| delayed_30s | L_MPC_p4 | 15.898 | 32.214 | 0.096% | 27.544 | 45.434 | 0.604% |
| delayed_30s | BC_MPC_student_L0 | 15.276 | 31.829 | 0.414% | 26.665 | 44.823 | 0.756% |
| delayed_30s | BC_MPC_student_L1 | 15.853 | 32.250 | 0.284% | 27.339 | 45.276 | 0.756% |
| delayed_30s | one_move_MPC_p8 | 16.757 | 32.970 | 0.017% | 26.568 | 45.359 | 0.513% |
| delayed_30s | Laskaris_2018_merge | 14.753 | 31.763 | 0.023% | 22.895 | 41.991 | 0.525% |
| delayed_60s | L0_MPC_p4 | 15.414 | 31.878 | 0.439% | 26.894 | 44.959 | 0.825% |
| delayed_60s | L_MPC_p4 | 16.059 | 32.426 | 0.136% | 27.464 | 45.246 | 0.638% |
| delayed_60s | BC_MPC_student_L0 | 15.314 | 31.896 | 0.451% | 26.696 | 44.868 | 0.819% |
| delayed_60s | BC_MPC_student_L1 | 15.970 | 32.446 | 0.420% | 27.278 | 45.120 | 0.838% |
| delayed_60s | one_move_MPC_p8 | 17.041 | 33.224 | 0.017% | 26.937 | 45.704 | 0.518% |
| delayed_60s | Laskaris_2018_merge | 15.120 | 32.177 | 0.023% | 23.194 | 42.191 | 0.525% |
| missing_25pct | L0_MPC_p4 | 4.277 | 13.955 | 0.470% | 18.040 | 34.515 | 0.767% |
| missing_25pct | L_MPC_p4 | 3.967 | 13.394 | 0.161% | 17.796 | 34.294 | 0.462% |
| missing_25pct | BC_MPC_student_L0 | 4.226 | 13.893 | 0.455% | 17.899 | 34.480 | 0.753% |
| missing_25pct | BC_MPC_student_L1 | 3.967 | 13.364 | 0.092% | 17.824 | 34.293 | 0.451% |
| missing_25pct | one_move_MPC_p8 | 4.128 | 13.910 | 0.149% | 18.300 | 35.017 | 0.480% |
| missing_25pct | Laskaris_2018_merge | 3.833 | 13.412 | 0.153% | 16.587 | 33.596 | 0.490% |
| missing_50pct | L0_MPC_p4 | 9.350 | 22.851 | 0.483% | 21.424 | 38.606 | 0.810% |
| missing_50pct | L_MPC_p4 | 9.034 | 22.364 | 0.310% | 20.959 | 38.002 | 0.640% |
| missing_50pct | BC_MPC_student_L0 | 9.293 | 22.833 | 0.475% | 21.293 | 38.534 | 0.813% |
| missing_50pct | BC_MPC_student_L1 | 8.951 | 22.245 | 0.220% | 20.744 | 37.810 | 0.675% |
| missing_50pct | one_move_MPC_p8 | 9.260 | 22.782 | 0.235% | 21.471 | 38.672 | 0.532% |
| missing_50pct | Laskaris_2018_merge | 8.762 | 22.159 | 0.273% | 20.113 | 37.470 | 0.564% |


| Regime | Policy | Core | BG | All | Pooled | Denials C / BG | R C / BG | Bus h |
|---|---|---|---|---|---|---|---|---|
| clean | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| clean | L_MPC_p4 | 711.644 | 745.294 | 726.065 | 702.973 | 34.44 / 69.75 | 1.00000 / 0.99034 | 26.297 |
| clean | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| clean | BC_MPC_student_L1 | 711.997 | 744.982 | 726.133 | 702.864 | 33.98 / 68.14 | 1.00000 / 0.99033 | 26.287 |
| clean | one_move_MPC_p8 | 713.239 | 748.580 | 728.385 | 704.840 | 26.84 / 69.41 | 1.00000 / 0.99034 | 26.426 |
| clean | Laskaris_2018_merge | 725.975 | 748.905 | 735.802 | 712.231 | 51.19 / 66.66 | 1.00000 / 0.99034 | 25.975 |
| q05 | L0_MPC_p4 | 717.787 | 745.222 | 729.545 | 706.692 | 48.91 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| q05 | L_MPC_p4 | 713.422 | 747.347 | 727.961 | 705.077 | 38.06 / 72.53 | 1.00000 / 0.99034 | 26.397 |
| q05 | BC_MPC_student_L0 | 717.693 | 744.939 | 729.370 | 706.426 | 47.74 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| q05 | BC_MPC_student_L1 | 712.981 | 746.892 | 727.514 | 704.565 | 37.27 / 71.24 | 1.00000 / 0.99033 | 26.350 |
| q05 | one_move_MPC_p8 | 717.293 | 750.805 | 731.655 | 708.622 | 35.94 / 73.75 | 1.00000 / 0.99034 | 26.582 |
| q05 | Laskaris_2018_merge | 730.491 | 749.151 | 738.488 | 715.245 | 62.16 / 67.84 | 1.00000 / 0.99034 | 26.076 |
| q00 | L0_MPC_p4 | 717.794 | 745.222 | 729.549 | 706.697 | 48.81 / 69.69 | 1.00000 / 0.99032 | 26.207 |
| q00 | L_MPC_p4 | 713.744 | 747.952 | 728.404 | 705.591 | 37.75 / 74.12 | 1.00000 / 0.99034 | 26.410 |
| q00 | BC_MPC_student_L0 | 717.717 | 744.946 | 729.387 | 706.447 | 47.76 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| q00 | BC_MPC_student_L1 | 713.382 | 747.474 | 727.993 | 705.124 | 38.27 / 72.05 | 1.00000 / 0.99033 | 26.374 |
| q00 | one_move_MPC_p8 | 717.921 | 751.289 | 732.221 | 709.241 | 37.03 / 74.16 | 1.00000 / 0.99034 | 26.623 |
| q00 | Laskaris_2018_merge | 730.738 | 749.810 | 738.912 | 715.756 | 63.22 / 69.06 | 1.00000 / 0.99034 | 26.106 |
| event_only | L0_MPC_p4 | 717.801 | 745.228 | 729.556 | 706.706 | 48.84 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| event_only | L_MPC_p4 | 712.807 | 745.182 | 726.682 | 703.566 | 40.50 / 69.41 | 1.00000 / 0.99034 | 26.324 |
| event_only | BC_MPC_student_L0 | 717.727 | 744.961 | 729.399 | 706.459 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| event_only | BC_MPC_student_L1 | 712.396 | 745.029 | 726.382 | 703.173 | 37.25 / 68.20 | 1.00000 / 0.99033 | 26.278 |
| event_only | one_move_MPC_p8 | 715.264 | 748.615 | 729.558 | 706.103 | 31.88 / 69.44 | 1.00000 / 0.99034 | 26.458 |
| event_only | Laskaris_2018_merge | 729.164 | 749.053 | 737.688 | 714.324 | 58.62 / 66.69 | 1.00000 / 0.99034 | 26.009 |
| delayed_30s | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| delayed_30s | L_MPC_p4 | 713.717 | 745.558 | 727.363 | 704.530 | 38.78 / 70.09 | 1.00000 / 0.99034 | 26.311 |
| delayed_30s | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| delayed_30s | BC_MPC_student_L1 | 716.334 | 746.366 | 729.205 | 706.492 | 42.32 / 69.66 | 1.00000 / 0.99034 | 26.291 |
| delayed_30s | one_move_MPC_p8 | 713.237 | 748.906 | 728.523 | 705.038 | 26.38 / 69.66 | 1.00000 / 0.99034 | 26.446 |
| delayed_30s | Laskaris_2018_merge | 726.102 | 748.899 | 735.872 | 712.394 | 53.22 / 66.56 | 1.00000 / 0.99034 | 25.978 |
| delayed_60s | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| delayed_60s | L_MPC_p4 | 716.862 | 746.350 | 729.500 | 707.007 | 43.84 / 71.09 | 1.00000 / 0.99036 | 26.325 |
| delayed_60s | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| delayed_60s | BC_MPC_student_L1 | 722.390 | 747.567 | 733.180 | 710.790 | 53.93 / 70.91 | 1.00000 / 0.99034 | 26.288 |
| delayed_60s | one_move_MPC_p8 | 713.590 | 749.493 | 728.977 | 705.648 | 27.78 / 71.09 | 1.00000 / 0.99034 | 26.495 |
| delayed_60s | Laskaris_2018_merge | 727.593 | 749.442 | 736.957 | 713.626 | 54.50 / 67.56 | 1.00000 / 0.99034 | 26.006 |
| missing_25pct | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| missing_25pct | L_MPC_p4 | 715.434 | 746.323 | 728.672 | 705.388 | 41.69 / 69.53 | 1.00000 / 0.99034 | 26.203 |
| missing_25pct | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| missing_25pct | BC_MPC_student_L1 | 716.336 | 746.584 | 729.300 | 706.081 | 42.97 / 69.36 | 1.00000 / 0.99032 | 26.186 |
| missing_25pct | one_move_MPC_p8 | 715.558 | 748.505 | 729.678 | 706.313 | 34.34 / 70.44 | 1.00000 / 0.99034 | 26.339 |
| missing_25pct | Laskaris_2018_merge | 729.265 | 749.969 | 738.139 | 714.591 | 58.25 / 68.03 | 1.00000 / 0.99034 | 25.967 |
| missing_50pct | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 | 48.97 / 69.69 | 1.00000 / 0.99032 | 26.206 |
| missing_50pct | L_MPC_p4 | 719.337 | 747.413 | 731.369 | 708.211 | 50.81 / 69.88 | 1.00000 / 0.99034 | 26.166 |
| missing_50pct | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 | 47.75 / 69.18 | 1.00000 / 0.99032 | 26.204 |
| missing_50pct | BC_MPC_student_L1 | 723.389 | 747.596 | 733.764 | 710.779 | 59.68 / 70.49 | 1.00000 / 0.99032 | 26.074 |
| missing_50pct | one_move_MPC_p8 | 717.000 | 749.354 | 730.866 | 707.569 | 40.72 / 71.19 | 1.00000 / 0.99034 | 26.337 |
| missing_50pct | Laskaris_2018_merge | 732.361 | 753.379 | 741.369 | 717.986 | 65.34 / 71.94 | 1.00000 / 0.99034 | 26.027 |

### Negative update ages and the age floor

q is a **noisy event-clock and extrapolation intervention**. A realized stop-1 arrival still triggers delivery at q=0, so the occurrence of the event remains informative. Age is decision time minus the last update timestamp. Noise can place a synthetic timestamp ahead of the decision clock and make the apparent age negative. The simulator does not send future realized arrivals.

Only the BC policies encode update age. Incidence counts every selected, nonpadding BC vehicle token at stops 2–5 before clipping. L0 includes the zero-age rival timetable slots. L1 uses live rival messages. Affected decisions have at least one negative age. Broad covers all 16 recurring cells and three fits per mask. H360 singles out the audited stressed cell and fit.

| Scope | q | Policy | Negative / valid tokens | Negative / rival tokens | Affected / decisions |
|---|---|---|---|---|---|
| Broad | q05 | Both masks | 25,785 / 5,302,272 | 15,080 / 2,697,216 | 25,785 / 688,128 |
| Broad | q00 | Both masks | 33,147 / 5,302,272 | 19,441 / 2,697,216 | 33,147 / 688,128 |
| Broad | q05 | BC_MPC_student_L0 | 5,190 / 2,678,784 | 0 / 1,376,256 | 5,190 / 344,064 |
| Broad | q00 | BC_MPC_student_L0 | 6,728 / 2,678,784 | 0 / 1,376,256 | 6,728 / 344,064 |
| Broad | q05 | BC_MPC_student_L1 | 20,595 / 2,623,488 | 15,080 / 1,320,960 | 20,595 / 344,064 |
| Broad | q00 | BC_MPC_student_L1 | 26,419 / 2,623,488 | 19,441 / 1,320,960 | 26,419 / 344,064 |
| H360 | q05 | BC_MPC_student_L1@42 | 679 / 68,992 | 370 / 34,688 | 679 / 8,960 |
| H360 | q00 | BC_MPC_student_L1@42 | 881 / 68,992 | 487 / 34,688 | 881 / 8,960 |

All 3,136 unclamped replays reproduce their Panel 4C integer ledgers. The 256 paired replays cover live BC and MPC. BC uses age = max(0, age) on selected tokens. The MPC control caps public update timestamps at decision time. Both preserve the noisy ETA rule and event delivery. Subsequent actions and service evolve in closed loop. Changed holds match bus and stop within each paired episode.

Δ is clamped minus unclamped cost in seconds per entrant. Both anchors use ρ=0.5 and p=1 on days 14001–14016. The student mean weights fits equally within each day and cell. Stressed averages both anchors equally. Parentheses give exact fractions.

| Anchor | q | Policy | Pairs | Changed holds | ΔCore | ΔAll |
|---|---|---|---|---|---|---|
| H360 | q05 | L_MPC_p4 | 16 | 0 | 0 | 0 |
| H360 | q05 | BC_MPC_student_L1@42 | 16 | 13 | -0.011308594 (-579/51200) | +0.012220982 (219/17920) |
| H360 | q05 | BC_MPC_student_L1@43 | 16 | 9 | +0.003515625 (9/2560) | -0.010000000 (-1/100) |
| H360 | q05 | BC_MPC_student_L1@44 | 16 | 1 | -0.018183594 (-931/51200) | -0.010390625 (-133/12800) |
| H360 | q05 | BC_MPC_student_L1 | 48 | 23 | -0.008658854 (-133/15360) | -0.002723214 (-61/22400) |
| H360 | q00 | L_MPC_p4 | 16 | 0 | 0 | 0 |
| H360 | q00 | BC_MPC_student_L1@42 | 16 | 9 | 0 | -0.021015625 (-269/12800) |
| H360 | q00 | BC_MPC_student_L1@43 | 16 | 21 | -0.013378906 (-137/10240) | -0.051417411 (-4607/89600) |
| H360 | q00 | BC_MPC_student_L1@44 | 16 | 5 | -0.000195313 (-1/5120) | -0.003828125 (-49/12800) |
| H360 | q00 | BC_MPC_student_L1 | 48 | 35 | -0.004524740 (-139/30720) | -0.025420387 (-6833/268800) |
| H600 | q05 | L_MPC_p4 | 16 | 0 | 0 | 0 |
| H600 | q05 | BC_MPC_student_L1@42 | 16 | 2 | +0.002799479 (43/15360) | -0.007831101 (-421/53760) |
| H600 | q05 | BC_MPC_student_L1@43 | 16 | 0 | 0 | 0 |
| H600 | q05 | BC_MPC_student_L1@44 | 16 | 2 | -0.004101563 (-21/5120) | -0.002343750 (-3/1280) |
| H600 | q05 | BC_MPC_student_L1 | 48 | 4 | -0.000434028 (-1/2304) | -0.003391617 (-547/161280) |
| H600 | q00 | L_MPC_p4 | 16 | 0 | 0 | 0 |
| H600 | q00 | BC_MPC_student_L1@42 | 16 | 0 | 0 | 0 |
| H600 | q00 | BC_MPC_student_L1@43 | 16 | 3 | -0.025976563 (-133/5120) | -0.014843750 (-19/1280) |
| H600 | q00 | BC_MPC_student_L1@44 | 16 | 1 | +0.022884115 (703/30720) | +0.013076637 (703/53760) |
| H600 | q00 | BC_MPC_student_L1 | 48 | 4 | -0.001030816 (-19/18432) | -0.000589038 (-19/32256) |
| Stressed | q05 | L_MPC_p4 | 32 | 0 | 0 | 0 |
| Stressed | q05 | BC_MPC_student_L1@42 | 32 | 15 | -0.004254557 (-1307/307200) | +0.002194940 (59/26880) |
| Stressed | q05 | BC_MPC_student_L1@43 | 32 | 9 | +0.001757813 (9/5120) | -0.005000000 (-1/200) |
| Stressed | q05 | BC_MPC_student_L1@44 | 32 | 3 | -0.011142578 (-1141/102400) | -0.006367187 (-163/25600) |
| Stressed | q05 | BC_MPC_student_L1 | 96 | 27 | -0.004546441 (-419/92160) | -0.003057416 (-4931/1612800) |
| Stressed | q00 | L_MPC_p4 | 32 | 0 | 0 | 0 |
| Stressed | q00 | BC_MPC_student_L1@42 | 32 | 9 | 0 | -0.010507812 (-269/25600) |
| Stressed | q00 | BC_MPC_student_L1@43 | 32 | 24 | -0.019677734 (-403/20480) | -0.033130580 (-5937/179200) |
| Stressed | q00 | BC_MPC_student_L1@44 | 32 | 6 | +0.011344401 (697/61440) | +0.004624256 (1243/268800) |
| Stressed | q00 | BC_MPC_student_L1 | 96 | 39 | -0.002777778 (-1/360) | -0.013004712 (-10487/806400) |

## Phase 5 registration

The [metadata-only contract](phase5_preregistration_contract.json) keeps the original BC pair, 100-day budget, seven ordered one-sided tests, per-fit safety vetoes and native sentinels. The previous 90% stressed-power assurance is withdrawn. Release requires independent clearance and binding the future checkpoint hashes before access.

Contract file SHA-256 is `7b5f762b43c8ce23c23af60e8bfceb9286291d879954c40c655e74a1cf4b466c`.
