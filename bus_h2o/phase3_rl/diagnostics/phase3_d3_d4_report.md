# Phase 3 D3 and D4 transit control

## Findings on frozen fresh development days

Matched live MPC averaged **777.554 s per core passenger** across 256 paired day-cells. All six references ran on the same fresh days.

The L1 intercept averaged **802.645 s** on the fresh core cohort, **-3.387 s** versus frozen RL1_hybrid and **+25.091 s** versus matched live MPC. On the two fork panels its balanced core sign accuracy was 55.22% versus 52.57% for RL1_hybrid. Core paired MAE was 2.1035 versus 2.5243 s per passenger. The intercept supplies a gradient on logged reference decisions. The pilot comparator used its original validation split, so the observed difference also reflects a change in checkpoint selection.

**D4 standard offline and hybrid RL** had its lowest three-seed fresh core cost with `WSRL_hybrid` at 789.887 s per passenger (+12.333 s versus matched live MPC). 0 of 7 rows had lower mean cost than matched live MPC.

**D3 at 72 episodes** had its lowest three-seed fresh core cost with `WangSun2021_AsyncGraph_faithful_72` at 792.301 s per passenger (+14.748 s versus matched live MPC). 0 of 6 rows had lower mean cost than matched live MPC.

**D3 at the 240-episode cap** had its lowest three-seed fresh core cost with `WangSun2021_AsyncGraph_welfare_240` at 790.074 s per passenger (+12.520 s versus matched live MPC). 0 of 6 rows had lower mean cost than matched live MPC.

The lowest seed-42 D4 validation cost (785.631200 s) was shared by IQL_offline and WSRL_hybrid. The prespecified candidate order selected `IQL_offline` for native verification.

WSRL retained its offline IQL checkpoint for seeds 42, 44. All three WSRL fits used the full 24-day online budget. Only validation improvements replaced the initial checkpoint.

Of the 18 D3 fits capped at 240 episodes, 11 stopped early. The resource table reports the actual episodes collected and the episode selected on VAL_P3.

These descriptive rankings use the frozen development panel. Native verification uses separate seed-42 validation rankings established before the screen. Shared traffic days pair the controllers. Training seeds measure variation across fits on the same 16 traffic days.

## Design and accounting

The 12 disjoint partitions include the eight Pilot 1C partitions. The sealed range is excluded from every simulator allowlist. The two disjoint eight-day blocks form the 16-day panel. Block 1 covers 13001–13008 and Block 2 covers 13009–13016. Each day crosses all 16 cells. The pilot stressed subset fixes ρ = 0.5 and pressure = 1.0 for H360/σ75 and H600/σ120. The JSON also pools each stress regime over all four load combinations.

Every new checkpoint minimizes mean core cost on VAL_P3, two passes over the 16 cells. The pooled and separate fresh blocks have no role in fitting, early stopping or parity selection. All controllers use the same one-second menu, stops 2–5, mandatory service, physical merge priority and causal link_one tracker. All learned deployments share the 19 local inputs and four own plus four rival slots. L0 substitutes published rival times. The matched planners retain the pilot's shared price of 4.

Track 2 calls Pilot 1C `verify_training()` before loading frozen weights. It checks the training digest and the encoder contract against the current sources and training-day fixture. The panel identity in `checkpoints.json` binds the verified `contract_sha256` value `e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300` alongside checkpoint digests, planner prices and native selections.

Frozen behavior archive SHA-256 `f44b207221490c59b1dcba16ccc6393662202e26e9e6fae3c1cf4d8909978d3f`. Its 48 days contain 21,504 decisions. The intercept adds one four-output linear head on the stationary actor representation. It fits b_ψ(o) + d_θ(o,a) to the pilot trace minus continuation, retaining d_θ(o,r) = 0 exactly. Only d_θ ranks the menu. Both conservative weights receive 10,000 updates, with 500-step target refreshes, followed by six online batches of 150 updates. The lower expectile centers offline and older rows. The newest online batch uses the mean.

### D4 controls

All ten controls reuse the ResidualQ vehicle and trunk networks. Behavior BC uses logged commands. [IQL](https://arxiv.org/abs/2110.06169) uses advantage-weighted cloning with expectiles 0.7 and 0.9. [CQL](https://arxiv.org/abs/2006.04779) and [Cal-QL](https://arxiv.org/abs/2303.05479) sweep weights 0.01 and 0.05. The calibrated penalty floors nonlogged reward estimates at the logged Monte Carlo return. Rewards are negative core cost increments divided by 100 with exp(−Δt/3600) discount and no bootstrap across the directional terminal. Each offline candidate gets 2,000 updates with minibatches of 64.

[Discrete SAC](https://arxiv.org/abs/1910.07207) uses an entropy target of 0.8 log|A|. [WSRL](https://arxiv.org/abs/2412.07762) starts from IQL and warms a fresh replay buffer on four online days. [RLPD](https://arxiv.org/abs/2302.02948) uses five LayerNorm critics, a random pair minimum, 16 prior plus 16 online samples, four critic updates per decision and one actor update every fourth step. The ensemble SAC control uses five critics, the full minimum and pooled replay. [QR](https://arxiv.org/abs/1710.10044) uses 51 quantile midpoints, the pairwise Huber objective and ε = 0.1 exploration. Other online controls take one update per four decisions and score three online checkpoints.

### D3 literature adaptations

The faithful suffix identifies the requested reward family. The categorical menu, observation budget and clipped shared-policy updates are Phase 3 adaptations. [Wang and Sun 2020](https://lijunsun.github.io/files/papers/2020-TRC-Bus.pdf) motivates a critic that tracks earlier peer actions. The regularity cost uses the absolute front–back gap divided by H plus a holding penalty. [Wang and Sun 2021](https://ijcai.org/proceedings/2021/60) motivates the asynchronous event critic. It attends to all active same-direction buses on both lines during training and uses normalized headway variance plus dwell cost. [Li et al. 2026](https://doi.org/10.1016/j.tre.2025.104603) motivates multi-line graph control. Vehicle messages pass through a shared stop using causal headway and queue features. The regularity objective adds queue pressure and interline imbalance. Privileged state and joint action history stay in the critic. Welfare rows use negative directional core increments plus background increments weighted by N_bg/N_core, with the negative sign applying to both.

For all three faithful rewards, each headway term enters the directional reward stream at the latest decision among the visit and its available departure neighbors. A missing neighbor contributes a nominal gap. Single-berth service prevents a later decision from changing those departures. Holding and dwell penalties stay with the current decision, as does Li's queue pressure measured just before the next directional action (zero at the tail). This preserves the directional total and includes every affected headway term in the acting bus's forward GAE calculation.

All D3 rows collect on-policy experience on the 48 + 24 assigned days. The capped row continues the same fit for up to 168 extra days, completing 15 passes over the factorial at the full cap. It stops after two consecutive validation checks without improvement after episode 72. Each row charges its full prefix. Actual episode counts appear below.

### Units and scope

Y = 2 × waiting + riding in seconds per passenger. Core and background use equal day-cell weights as in Pilot 1C. Y_all divides the sum of integer passenger-seconds across both cohorts and the entire slice by the corresponding passenger count. The tables also give passenger-weighted costs for each cohort. A pooled Y_all can fall outside the two equal-cell means because higher-volume cells carry more weight. It lies between the two passenger-weighted cohort costs. The JSON includes all integer numerators and denominators. Denials and bus-hours are per day-cell. Completion uses summed counts. Lower cost is better. Signed differences are row minus comparator. SD is the sample SD over three training seeds.

CPU measurements used AMD Ryzen 9 7945HX with Radeon Graphics, Torch 2.4.1, one Torch thread per worker and a cap of 8 workers on resumed runs. Batch-one times in ms include the causal observation read and action selection on 1,000 common requests after one warm-up. Host contention affects wall times and latency. Fit time includes validation. Total wall time sums completed job durations including timing requests. It excludes interrupted attempts, queueing and report generation. Vehicle-seconds and controlled decisions include charged data, validation, fresh evaluation, audit replays and both native and fast verification. Microbenchmark prefixes are timed separately. The pilot policies and fixed planners have zero new training cost. Their historical fitting is excluded. The fixed planners are evaluated once and shared across seeds. The two D3 caps share the first 72 episodes. Summing both caps counts that prefix twice.

## Paired core differences and optimization variation

Each difference is the mean change in pooled core cost against the named comparator, in seconds per passenger. Fixed planners have no seed variation.

| Arm | Core ± SD | Δ L_MPC_matched | Δ L0_MPC_matched | Δ one_move_MPC | Δ RL1_hybrid | Δ BC_MPC_student_L1 | Δ ArchB_drop_L1 |
|---|---|---|---|---|---|---|---|
| L_MPC_matched | 777.554 ± 0.000 | +0.000 | -2.165 | -1.890 | -28.478 | -0.349 | -2.981 |
| L0_MPC_matched | 779.719 ± 0.000 | +2.165 | +0.000 | +0.275 | -26.313 | +1.816 | -0.815 |
| one_move_MPC | 779.444 ± 0.000 | +1.890 | -0.275 | +0.000 | -26.588 | +1.541 | -1.091 |
| RL1_hybrid | 806.031 ± 4.247 | +28.478 | +26.313 | +26.588 | +0.000 | +28.129 | +25.497 |
| BC_MPC_student_L1 | 777.902 ± 0.187 | +0.349 | -1.816 | -1.541 | -28.129 | +0.000 | -2.632 |
| ArchB_drop_L1 | 780.534 ± 0.400 | +2.981 | +0.815 | +1.091 | -25.497 | +2.632 | +0.000 |
| ArchA_intercept_L0 | 802.818 ± 4.235 | +25.264 | +23.099 | +23.374 | -3.214 | +24.915 | +22.283 |
| ArchA_intercept_L1 | 802.645 ± 4.081 | +25.091 | +22.926 | +23.201 | -3.387 | +24.742 | +22.111 |
| Behavior_BC | 792.711 ± 2.119 | +15.158 | +12.993 | +13.268 | -13.320 | +14.809 | +12.177 |
| IQL_offline | 790.687 ± 2.502 | +13.134 | +10.969 | +11.244 | -15.344 | +12.785 | +10.153 |
| CQL_offline | 797.385 ± 2.142 | +19.831 | +17.666 | +17.941 | -8.646 | +19.483 | +16.851 |
| CalQL_offline | 797.176 ± 1.386 | +19.622 | +17.457 | +17.732 | -8.856 | +19.273 | +16.641 |
| SAC_online24 | 792.771 ± 0.758 | +15.217 | +13.052 | +13.327 | -13.260 | +14.869 | +12.237 |
| SAC_scratch72 | 798.097 ± 1.481 | +20.543 | +18.378 | +18.653 | -7.935 | +20.194 | +17.563 |
| WSRL_hybrid | 789.887 ± 2.307 | +12.333 | +10.168 | +10.443 | -16.144 | +11.985 | +9.353 |
| RLPD_hybrid | 808.593 ± 7.773 | +31.039 | +28.874 | +29.149 | +2.561 | +30.690 | +28.059 |
| Ensemble_SAC_hybrid | 800.128 ± 2.067 | +22.575 | +20.409 | +20.685 | -5.903 | +22.226 | +19.594 |
| Distributional_QR_hybrid | 804.777 ± 3.200 | +27.223 | +25.058 | +25.333 | -1.254 | +26.875 | +24.243 |
| WangSun2020_PPO_faithful_72 | 794.571 ± 0.364 | +17.017 | +14.852 | +15.127 | -11.461 | +16.668 | +14.037 |
| WangSun2020_PPO_faithful_240 | 794.571 ± 0.364 | +17.017 | +14.852 | +15.127 | -11.461 | +16.668 | +14.037 |
| WangSun2020_PPO_welfare_72 | 815.307 ± 2.749 | +37.754 | +35.589 | +35.864 | +9.276 | +37.405 | +34.773 |
| WangSun2020_PPO_welfare_240 | 792.836 ± 0.991 | +15.282 | +13.117 | +13.392 | -13.196 | +14.933 | +12.301 |
| WangSun2021_AsyncGraph_faithful_72 | 792.301 ± 1.323 | +14.748 | +12.582 | +12.858 | -13.730 | +14.399 | +11.767 |
| WangSun2021_AsyncGraph_faithful_240 | 791.043 ± 1.718 | +13.489 | +11.324 | +11.599 | -14.989 | +13.140 | +10.509 |
| WangSun2021_AsyncGraph_welfare_72 | 830.362 ± 62.952 | +52.808 | +50.643 | +50.918 | +24.331 | +52.460 | +49.828 |
| WangSun2021_AsyncGraph_welfare_240 | 790.074 ± 2.763 | +12.520 | +10.355 | +10.630 | -15.958 | +12.171 | +9.539 |
| Li2026_GraphMultiLine_faithful_72 | 808.715 ± 12.039 | +31.162 | +28.997 | +29.272 | +2.684 | +30.813 | +28.181 |
| Li2026_GraphMultiLine_faithful_240 | 808.028 ± 11.326 | +30.474 | +28.309 | +28.584 | +1.996 | +30.125 | +27.494 |
| Li2026_GraphMultiLine_welfare_72 | 828.003 ± 48.859 | +50.449 | +48.284 | +48.559 | +21.971 | +50.100 | +47.469 |
| Li2026_GraphMultiLine_welfare_240 | 792.908 ± 0.442 | +15.355 | +13.190 | +13.465 | -13.123 | +15.006 | +12.374 |

## Paired action audit by panel

Each checkpoint contributes 16 alternate-versus-reference pairs per stressed day-cell, 128 pairs on Pilot Panel A and 256 on Block 1. Start MAPE compares the predicted and realized core cost for each direction. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s tie band. Core compares ΔY_core. Stationary compares ΔY_core + (N_bg/N_core) × ΔY_bg. Both MAEs include all pairs, in s per core passenger.

| Arm | Seed | Panel | Starts | Pairs | Core informative | Stationary informative | Start MAPE % | Core sign % | Stationary sign % | Core MAE | Stationary MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 42 | panel_a | 16 | 128 | 119 | 119 | 5.82 | 62.04 | 63.59 | 2.7066 | 2.7913 |
| RL1_hybrid | 43 | panel_a | 16 | 128 | 112 | 114 | 2.22 | 42.62 | 41.96 | 2.4113 | 2.4524 |
| RL1_hybrid | 44 | panel_a | 16 | 128 | 119 | 117 | 2.75 | 57.03 | 55.62 | 2.0442 | 2.0514 |
| ArchA_intercept_L0 | 42 | panel_a | 16 | 128 | 117 | 118 | 3.37 | 49.15 | 49.29 | 3.1684 | 3.1305 |
| ArchA_intercept_L0 | 43 | panel_a | 16 | 128 | 121 | 121 | 1.97 | 46.92 | 47.33 | 2.7442 | 2.8301 |
| ArchA_intercept_L0 | 44 | panel_a | 16 | 128 | 119 | 123 | 1.31 | 62.27 | 63.61 | 1.8999 | 1.9049 |
| ArchA_intercept_L1 | 42 | panel_a | 16 | 128 | 122 | 124 | 4.84 | 54.70 | 54.99 | 2.3976 | 2.3939 |
| ArchA_intercept_L1 | 43 | panel_a | 16 | 128 | 120 | 120 | 2.22 | 51.99 | 48.91 | 1.9410 | 2.0104 |
| ArchA_intercept_L1 | 44 | panel_a | 16 | 128 | 122 | 124 | 2.12 | 58.76 | 60.84 | 1.6663 | 1.7395 |
| RL1_hybrid | 42 | block1 | 32 | 256 | 237 | 239 | 5.99 | 57.08 | 55.69 | 2.4188 | 2.5576 |
| RL1_hybrid | 43 | block1 | 32 | 256 | 235 | 238 | 2.00 | 46.22 | 43.26 | 3.0191 | 3.0899 |
| RL1_hybrid | 44 | block1 | 32 | 256 | 236 | 239 | 3.94 | 51.93 | 51.28 | 2.3403 | 2.3101 |
| ArchA_intercept_L0 | 42 | block1 | 32 | 256 | 230 | 229 | 3.92 | 50.97 | 51.59 | 3.2515 | 3.2281 |
| ArchA_intercept_L0 | 43 | block1 | 32 | 256 | 234 | 236 | 2.39 | 57.26 | 53.69 | 2.5825 | 2.6908 |
| ArchA_intercept_L0 | 44 | block1 | 32 | 256 | 237 | 240 | 1.85 | 56.61 | 59.52 | 1.9846 | 1.9388 |
| ArchA_intercept_L1 | 42 | block1 | 32 | 256 | 235 | 234 | 6.24 | 57.54 | 56.79 | 2.1207 | 2.1451 |
| ArchA_intercept_L1 | 43 | block1 | 32 | 256 | 240 | 243 | 2.81 | 57.90 | 58.57 | 2.2748 | 2.3852 |
| ArchA_intercept_L1 | 44 | block1 | 32 | 256 | 236 | 237 | 1.81 | 50.22 | 47.99 | 2.0677 | 2.0911 |

## Complete fresh comparison by seed

C, B and A denote Y_core, Y_background and Y_all. H360 and H600 give separate stressed core costs. Denials, completion percentages and bus-hours cover the full panel.

| Arm | Seed | Block 1 C | Block 1 B | Block 1 A | Block 2 C | Block 2 B | Block 2 A | Pooled C | Pooled B | Pooled A | Stressed C | Stressed B | Stressed A | H360 | H600 | Denied C | Denied B | R_core % | R_bg % | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_MPC_matched | fixed | 777.549 | 816.144 | 772.653 | 777.558 | 820.807 | 773.726 | 777.554 | 818.476 | 773.190 | 713.633 | 746.380 | 704.340 | 617.808 | 809.457 | 8.535 | 16.934 | 100.0000 | 98.6649 | 24.6564 |
| L0_MPC_matched | fixed | 779.487 | 816.932 | 774.240 | 779.950 | 821.002 | 775.425 | 779.719 | 818.967 | 774.832 | 720.424 | 747.514 | 708.948 | 626.336 | 814.511 | 11.039 | 17.191 | 100.0000 | 98.6638 | 24.6622 |
| one_move_MPC | fixed | 779.453 | 818.393 | 774.409 | 779.434 | 821.620 | 774.943 | 779.444 | 820.007 | 774.676 | 715.247 | 749.749 | 706.246 | 617.685 | 812.809 | 7.750 | 16.996 | 100.0000 | 98.6638 | 24.6634 |
| RL1_hybrid | 42 | 810.054 | 847.502 | 810.787 | 805.884 | 850.817 | 809.483 | 807.969 | 849.160 | 810.135 | 762.056 | 797.709 | 760.650 | 690.255 | 833.856 | 18.402 | 29.016 | 100.0000 | 98.6649 | 25.7927 |
| RL1_hybrid | 43 | 809.687 | 854.013 | 807.240 | 808.242 | 857.849 | 806.928 | 808.965 | 855.931 | 807.084 | 750.208 | 783.370 | 740.799 | 661.566 | 838.850 | 15.008 | 25.773 | 100.0000 | 98.6623 | 26.1093 |
| RL1_hybrid | 44 | 802.486 | 845.334 | 798.757 | 799.836 | 849.977 | 798.541 | 801.161 | 847.656 | 798.649 | 743.549 | 779.239 | 737.701 | 663.348 | 823.750 | 19.703 | 23.523 | 100.0000 | 98.6832 | 25.5578 |
| BC_MPC_student_L1 | 42 | 777.749 | 815.507 | 772.513 | 777.629 | 820.540 | 773.626 | 777.689 | 818.023 | 773.069 | 713.686 | 745.963 | 704.162 | 617.976 | 809.397 | 8.516 | 16.785 | 100.0000 | 98.6649 | 24.6477 |
| BC_MPC_student_L1 | 43 | 778.034 | 816.065 | 772.828 | 777.921 | 820.783 | 773.886 | 777.978 | 818.424 | 773.357 | 714.500 | 746.349 | 704.698 | 618.372 | 810.628 | 8.551 | 16.656 | 100.0000 | 98.6643 | 24.6463 |
| BC_MPC_student_L1 | 44 | 778.085 | 816.118 | 772.921 | 777.996 | 820.705 | 773.879 | 778.041 | 818.412 | 773.400 | 714.557 | 746.199 | 704.708 | 618.751 | 810.363 | 8.957 | 16.699 | 100.0000 | 98.6638 | 24.6446 |
| ArchB_drop_L1 | 42 | 781.020 | 822.984 | 776.969 | 779.160 | 828.849 | 777.928 | 780.090 | 825.916 | 777.449 | 710.475 | 758.800 | 707.791 | 613.322 | 807.627 | 3.988 | 19.246 | 100.0000 | 98.6699 | 25.1667 |
| ArchB_drop_L1 | 43 | 780.786 | 828.937 | 779.403 | 780.948 | 834.460 | 780.938 | 780.867 | 831.698 | 780.170 | 713.139 | 765.776 | 711.953 | 617.801 | 808.478 | 4.301 | 20.582 | 100.0000 | 98.6694 | 25.2997 |
| ArchB_drop_L1 | 44 | 781.001 | 823.394 | 777.427 | 780.290 | 829.442 | 778.709 | 780.646 | 826.418 | 778.068 | 712.310 | 758.962 | 709.007 | 614.652 | 809.968 | 5.148 | 19.809 | 100.0000 | 98.6689 | 25.1732 |
| ArchA_intercept_L0 | 42 | 800.911 | 828.983 | 789.821 | 798.346 | 832.274 | 789.309 | 799.629 | 830.629 | 789.565 | 730.658 | 755.035 | 717.434 | 633.645 | 827.671 | 8.777 | 17.496 | 100.0000 | 98.6638 | 25.1390 |
| ArchA_intercept_L0 | 43 | 802.958 | 837.912 | 797.018 | 799.444 | 842.144 | 796.198 | 801.201 | 840.028 | 796.608 | 749.461 | 777.633 | 738.018 | 650.786 | 848.136 | 16.559 | 22.363 | 100.0000 | 98.6618 | 25.2965 |
| ArchA_intercept_L0 | 44 | 808.204 | 850.805 | 807.086 | 807.043 | 855.492 | 808.095 | 807.623 | 853.149 | 807.590 | 737.584 | 794.101 | 739.617 | 647.359 | 827.810 | 8.430 | 25.805 | 100.0000 | 98.6674 | 26.1191 |
| ArchA_intercept_L1 | 42 | 800.432 | 841.456 | 795.850 | 796.029 | 844.763 | 794.066 | 798.230 | 843.109 | 794.958 | 742.248 | 774.804 | 732.996 | 647.170 | 837.326 | 13.340 | 21.219 | 100.0000 | 98.6720 | 25.3018 |
| ArchA_intercept_L1 | 43 | 807.929 | 852.813 | 808.122 | 804.628 | 858.801 | 808.482 | 806.278 | 855.807 | 808.302 | 747.193 | 802.997 | 750.455 | 660.374 | 834.013 | 22.895 | 36.840 | 100.0000 | 98.6674 | 25.8976 |
| ArchA_intercept_L1 | 44 | 804.205 | 855.829 | 804.616 | 802.646 | 859.665 | 804.768 | 803.425 | 857.747 | 804.692 | 735.908 | 788.111 | 734.533 | 642.827 | 828.988 | 8.094 | 22.535 | 100.0000 | 98.6705 | 25.9706 |
| Behavior_BC | 42 | 792.733 | 828.478 | 784.718 | 788.822 | 831.275 | 783.129 | 790.778 | 829.877 | 783.923 | 727.050 | 753.383 | 714.460 | 629.029 | 825.071 | 8.863 | 17.125 | 100.0000 | 98.6669 | 25.0444 |
| Behavior_BC | 43 | 794.284 | 826.654 | 784.663 | 790.475 | 829.914 | 783.243 | 792.379 | 828.284 | 783.953 | 727.124 | 752.095 | 713.827 | 628.316 | 825.932 | 8.094 | 16.531 | 100.0000 | 98.6669 | 25.0816 |
| Behavior_BC | 44 | 796.195 | 828.363 | 786.695 | 793.759 | 832.349 | 786.306 | 794.977 | 830.356 | 786.501 | 726.751 | 753.529 | 714.407 | 628.703 | 824.798 | 7.156 | 17.344 | 100.0000 | 98.6669 | 25.3110 |
| IQL_offline | 42 | 790.512 | 818.547 | 780.801 | 785.113 | 820.395 | 778.111 | 787.812 | 819.471 | 779.456 | 735.797 | 751.278 | 718.658 | 638.732 | 832.862 | 16.371 | 16.727 | 100.0000 | 98.6628 | 24.3047 |
| IQL_offline | 43 | 794.044 | 817.841 | 781.765 | 789.712 | 820.413 | 780.040 | 791.878 | 819.127 | 780.903 | 729.521 | 750.448 | 714.602 | 631.666 | 827.375 | 10.500 | 16.246 | 100.0000 | 98.6628 | 24.7205 |
| IQL_offline | 44 | 794.428 | 819.924 | 782.580 | 790.315 | 822.732 | 781.042 | 792.372 | 821.328 | 781.811 | 727.870 | 750.012 | 713.416 | 629.310 | 826.429 | 9.133 | 16.121 | 100.0000 | 98.6628 | 24.8781 |
| CQL_offline | 42 | 801.625 | 826.337 | 788.459 | 796.138 | 829.643 | 786.509 | 798.881 | 827.990 | 787.484 | 737.108 | 754.667 | 719.164 | 629.702 | 844.514 | 8.430 | 16.625 | 100.0000 | 98.6628 | 25.1427 |
| CQL_offline | 43 | 796.229 | 827.652 | 786.620 | 793.634 | 831.469 | 786.118 | 794.931 | 829.561 | 786.369 | 728.109 | 753.425 | 715.288 | 631.026 | 825.192 | 7.137 | 17.320 | 100.0000 | 98.6633 | 25.2854 |
| CQL_offline | 44 | 800.592 | 826.734 | 788.902 | 796.093 | 829.721 | 787.094 | 798.343 | 828.228 | 787.998 | 750.755 | 755.477 | 728.393 | 650.571 | 850.939 | 17.617 | 17.164 | 100.0000 | 98.6669 | 24.6679 |
| CalQL_offline | 42 | 800.030 | 822.901 | 787.514 | 794.247 | 825.533 | 785.193 | 797.139 | 824.217 | 786.354 | 744.949 | 753.998 | 724.732 | 645.847 | 844.050 | 13.914 | 16.898 | 100.0000 | 98.6628 | 24.8446 |
| CalQL_offline | 43 | 797.589 | 828.405 | 787.635 | 794.027 | 831.686 | 786.543 | 795.808 | 830.046 | 787.089 | 730.942 | 754.964 | 717.439 | 632.976 | 828.907 | 7.887 | 17.398 | 100.0000 | 98.6633 | 25.2496 |
| CalQL_offline | 44 | 801.076 | 827.078 | 789.813 | 796.084 | 830.227 | 787.806 | 798.580 | 828.653 | 788.809 | 754.757 | 756.696 | 731.363 | 654.675 | 854.839 | 20.801 | 17.812 | 100.0000 | 98.6669 | 24.6136 |
| SAC_online24 | 42 | 791.597 | 844.806 | 791.025 | 793.068 | 850.744 | 793.494 | 792.332 | 847.775 | 792.259 | 721.671 | 765.973 | 716.771 | 625.221 | 818.120 | 6.562 | 18.152 | 100.0000 | 98.6847 | 25.8536 |
| SAC_online24 | 43 | 794.085 | 825.642 | 784.723 | 790.584 | 829.327 | 783.587 | 792.335 | 827.485 | 784.155 | 727.637 | 752.469 | 714.490 | 630.056 | 825.218 | 8.539 | 17.496 | 100.0000 | 98.6628 | 25.0796 |
| SAC_online24 | 44 | 793.716 | 830.259 | 785.824 | 793.576 | 836.559 | 787.565 | 793.646 | 833.409 | 786.694 | 723.557 | 753.246 | 712.055 | 623.701 | 823.414 | 6.426 | 16.695 | 100.0000 | 98.6702 | 25.4622 |
| SAC_scratch72 | 42 | 800.719 | 845.546 | 799.335 | 796.073 | 848.913 | 797.772 | 798.396 | 847.229 | 798.553 | 740.046 | 774.893 | 730.447 | 636.476 | 843.616 | 10.945 | 23.914 | 100.0000 | 98.6745 | 25.4738 |
| SAC_scratch72 | 43 | 797.345 | 827.178 | 787.012 | 795.634 | 832.452 | 787.840 | 796.489 | 829.815 | 787.426 | 733.776 | 754.534 | 717.183 | 626.036 | 841.517 | 9.570 | 17.938 | 100.0000 | 98.6699 | 25.3121 |
| SAC_scratch72 | 44 | 799.737 | 830.445 | 789.555 | 799.073 | 835.406 | 790.232 | 799.405 | 832.926 | 789.894 | 732.519 | 756.158 | 718.931 | 636.223 | 828.815 | 11.016 | 18.203 | 100.0000 | 98.6669 | 25.3956 |
| WSRL_hybrid | 42 | 790.512 | 818.547 | 780.801 | 785.113 | 820.395 | 778.111 | 787.812 | 819.471 | 779.456 | 735.797 | 751.278 | 718.658 | 638.732 | 832.862 | 16.371 | 16.727 | 100.0000 | 98.6628 | 24.3047 |
| WSRL_hybrid | 43 | 791.985 | 821.877 | 782.796 | 786.969 | 823.837 | 780.344 | 789.477 | 822.857 | 781.570 | 740.501 | 753.059 | 721.824 | 641.928 | 839.074 | 19.461 | 17.082 | 100.0000 | 98.6654 | 24.3178 |
| WSRL_hybrid | 44 | 794.428 | 819.924 | 782.580 | 790.315 | 822.732 | 781.042 | 792.372 | 821.328 | 781.811 | 727.870 | 750.012 | 713.416 | 629.310 | 826.429 | 9.133 | 16.121 | 100.0000 | 98.6628 | 24.8781 |
| RLPD_hybrid | 42 | 813.168 | 844.025 | 802.286 | 811.415 | 849.601 | 802.551 | 812.292 | 846.813 | 802.419 | 737.515 | 766.521 | 724.808 | 632.770 | 842.259 | 4.805 | 18.770 | 100.0000 | 98.6727 | 26.1043 |
| RLPD_hybrid | 43 | 799.477 | 873.584 | 809.133 | 799.846 | 878.807 | 810.960 | 799.662 | 876.195 | 810.047 | 725.526 | 799.087 | 734.311 | 628.922 | 822.130 | 4.961 | 34.160 | 100.0000 | 98.6760 | 26.6364 |
| RLPD_hybrid | 44 | 814.979 | 840.152 | 804.550 | 812.672 | 844.497 | 804.564 | 813.825 | 842.325 | 804.557 | 746.714 | 769.020 | 733.725 | 653.079 | 840.349 | 10.695 | 22.152 | 100.0000 | 98.6699 | 26.0348 |
| Ensemble_SAC_hybrid | 42 | 800.037 | 833.197 | 791.969 | 796.615 | 836.625 | 791.144 | 798.326 | 834.911 | 791.557 | 730.568 | 759.409 | 719.472 | 633.275 | 827.860 | 6.996 | 16.770 | 100.0000 | 98.6674 | 25.4961 |
| Ensemble_SAC_hybrid | 43 | 800.879 | 854.321 | 801.362 | 798.471 | 858.490 | 800.936 | 799.675 | 856.405 | 801.149 | 733.201 | 776.935 | 728.915 | 640.347 | 826.055 | 10.855 | 19.812 | 100.0000 | 98.6832 | 25.8410 |
| Ensemble_SAC_hybrid | 44 | 803.108 | 834.125 | 793.546 | 801.660 | 839.151 | 793.970 | 802.384 | 836.638 | 793.758 | 738.448 | 764.641 | 726.945 | 648.191 | 828.705 | 12.336 | 20.559 | 100.0000 | 98.6725 | 25.3422 |
| Distributional_QR_hybrid | 42 | 803.914 | 840.831 | 796.964 | 799.338 | 845.067 | 795.463 | 801.626 | 842.949 | 796.214 | 743.217 | 768.558 | 730.140 | 644.172 | 842.263 | 14.496 | 21.559 | 100.0000 | 98.6730 | 25.3038 |
| Distributional_QR_hybrid | 43 | 810.882 | 838.596 | 801.103 | 805.168 | 842.720 | 799.042 | 808.025 | 840.658 | 800.072 | 752.281 | 766.897 | 734.598 | 652.950 | 851.613 | 17.180 | 20.641 | 100.0000 | 98.6730 | 25.4213 |
| Distributional_QR_hybrid | 44 | 807.223 | 835.509 | 795.498 | 802.137 | 839.384 | 793.560 | 804.680 | 837.446 | 794.529 | 753.301 | 765.087 | 732.185 | 641.767 | 864.836 | 15.109 | 19.504 | 100.0000 | 98.6674 | 25.2417 |
| WangSun2020_PPO_faithful_72 | 42 | 796.922 | 831.448 | 788.926 | 791.872 | 834.832 | 786.852 | 794.397 | 833.140 | 787.889 | 735.640 | 757.502 | 720.838 | 636.325 | 834.955 | 11.797 | 18.227 | 100.0000 | 98.6677 | 25.0215 |
| WangSun2020_PPO_faithful_72 | 43 | 796.832 | 845.716 | 794.466 | 791.821 | 849.493 | 792.658 | 794.327 | 847.605 | 793.562 | 735.975 | 769.543 | 725.738 | 636.326 | 835.625 | 12.289 | 17.879 | 100.0000 | 98.6847 | 25.2780 |
| WangSun2020_PPO_faithful_72 | 44 | 795.349 | 833.176 | 788.713 | 794.629 | 838.100 | 789.469 | 794.989 | 835.638 | 789.091 | 725.346 | 758.408 | 715.806 | 627.180 | 823.512 | 6.812 | 20.309 | 100.0000 | 98.6669 | 25.4649 |
| WangSun2020_PPO_faithful_240 | 42 | 796.922 | 831.448 | 788.926 | 791.872 | 834.832 | 786.852 | 794.397 | 833.140 | 787.889 | 735.640 | 757.502 | 720.838 | 636.325 | 834.955 | 11.797 | 18.227 | 100.0000 | 98.6677 | 25.0215 |
| WangSun2020_PPO_faithful_240 | 43 | 796.832 | 845.716 | 794.466 | 791.821 | 849.493 | 792.658 | 794.327 | 847.605 | 793.562 | 735.975 | 769.543 | 725.738 | 636.326 | 835.625 | 12.289 | 17.879 | 100.0000 | 98.6847 | 25.2780 |
| WangSun2020_PPO_faithful_240 | 44 | 795.349 | 833.176 | 788.713 | 794.629 | 838.100 | 789.469 | 794.989 | 835.638 | 789.091 | 725.346 | 758.408 | 715.806 | 627.180 | 823.512 | 6.812 | 20.309 | 100.0000 | 98.6669 | 25.4649 |
| WangSun2020_PPO_welfare_72 | 42 | 819.411 | 829.308 | 803.245 | 814.584 | 831.323 | 801.226 | 816.997 | 830.315 | 802.235 | 778.537 | 767.984 | 751.002 | 684.882 | 872.192 | 37.055 | 21.867 | 100.0000 | 98.6699 | 24.8288 |
| WangSun2020_PPO_welfare_72 | 43 | 811.580 | 860.881 | 809.866 | 812.690 | 866.348 | 811.926 | 812.135 | 863.615 | 810.896 | 739.947 | 781.072 | 733.619 | 643.148 | 836.747 | 9.992 | 21.219 | 100.0000 | 98.6847 | 26.6618 |
| WangSun2020_PPO_welfare_72 | 44 | 819.204 | 828.723 | 802.861 | 814.376 | 830.653 | 800.786 | 816.790 | 829.688 | 801.824 | 777.761 | 767.956 | 750.501 | 683.646 | 871.876 | 36.703 | 21.863 | 100.0000 | 98.6643 | 24.8234 |
| WangSun2020_PPO_welfare_240 | 42 | 795.801 | 820.157 | 784.702 | 790.693 | 821.939 | 782.208 | 793.247 | 821.048 | 783.455 | 752.587 | 754.058 | 729.615 | 657.446 | 847.727 | 24.309 | 17.543 | 100.0000 | 98.6628 | 24.2034 |
| WangSun2020_PPO_welfare_240 | 43 | 794.384 | 847.966 | 795.450 | 789.026 | 851.052 | 793.192 | 791.705 | 849.509 | 794.321 | 750.161 | 775.983 | 737.527 | 656.210 | 844.112 | 23.895 | 18.852 | 100.0000 | 98.6847 | 24.9011 |
| WangSun2020_PPO_welfare_240 | 44 | 795.803 | 825.648 | 786.816 | 791.307 | 827.472 | 784.603 | 793.555 | 826.560 | 785.709 | 752.361 | 755.692 | 730.198 | 656.926 | 847.795 | 23.629 | 17.855 | 100.0000 | 98.6661 | 24.4144 |
| WangSun2021_AsyncGraph_faithful_72 | 42 | 795.797 | 821.326 | 785.217 | 790.686 | 822.731 | 782.589 | 793.241 | 822.028 | 783.903 | 752.556 | 754.786 | 729.921 | 657.385 | 847.727 | 24.305 | 18.066 | 100.0000 | 98.6628 | 24.2138 |
| WangSun2021_AsyncGraph_faithful_72 | 43 | 792.359 | 848.834 | 792.976 | 789.218 | 852.591 | 792.057 | 790.788 | 850.712 | 792.517 | 726.118 | 772.057 | 721.393 | 627.874 | 824.362 | 8.273 | 17.746 | 100.0000 | 98.6847 | 25.4850 |
| WangSun2021_AsyncGraph_faithful_72 | 44 | 795.480 | 828.339 | 787.540 | 790.269 | 830.157 | 784.898 | 792.874 | 829.248 | 786.219 | 750.847 | 756.241 | 729.452 | 654.563 | 847.132 | 22.719 | 18.484 | 100.0000 | 98.6669 | 24.4936 |
| WangSun2021_AsyncGraph_faithful_240 | 42 | 792.346 | 818.703 | 781.980 | 786.586 | 820.400 | 779.048 | 789.466 | 819.552 | 780.514 | 740.882 | 751.976 | 721.890 | 644.161 | 837.604 | 18.672 | 16.988 | 100.0000 | 98.6628 | 24.2838 |
| WangSun2021_AsyncGraph_faithful_240 | 43 | 792.359 | 848.834 | 792.976 | 789.218 | 852.591 | 792.057 | 790.788 | 850.712 | 792.517 | 726.118 | 772.057 | 721.393 | 627.874 | 824.362 | 8.273 | 17.746 | 100.0000 | 98.6847 | 25.4850 |
| WangSun2021_AsyncGraph_faithful_240 | 44 | 795.480 | 828.339 | 787.540 | 790.269 | 830.157 | 784.898 | 792.874 | 829.248 | 786.219 | 750.847 | 756.241 | 729.452 | 654.563 | 847.132 | 22.719 | 18.484 | 100.0000 | 98.6669 | 24.4936 |
| WangSun2021_AsyncGraph_welfare_72 | 42 | 904.419 | 957.391 | 906.882 | 901.674 | 955.687 | 903.867 | 903.047 | 956.539 | 905.375 | 815.838 | 873.687 | 818.316 | 720.869 | 910.808 | 20.043 | 50.746 | 100.0000 | 98.6847 | 31.2317 |
| WangSun2021_AsyncGraph_welfare_72 | 43 | 795.861 | 851.941 | 795.903 | 793.727 | 855.403 | 795.524 | 794.794 | 853.672 | 795.714 | 726.358 | 770.924 | 721.177 | 628.327 | 824.388 | 7.078 | 17.656 | 100.0000 | 98.6847 | 25.7746 |
| WangSun2021_AsyncGraph_welfare_72 | 44 | 795.801 | 819.284 | 784.427 | 790.688 | 820.922 | 781.876 | 793.245 | 820.103 | 783.152 | 752.587 | 753.417 | 729.389 | 657.446 | 847.727 | 24.309 | 17.543 | 100.0000 | 98.6628 | 24.1868 |
| WangSun2021_AsyncGraph_welfare_240 | 42 | 789.913 | 841.886 | 789.743 | 784.605 | 844.113 | 787.253 | 787.259 | 843.000 | 788.498 | 735.121 | 770.190 | 725.773 | 637.410 | 832.831 | 15.770 | 16.859 | 100.0000 | 98.6847 | 24.7662 |
| WangSun2021_AsyncGraph_welfare_240 | 43 | 795.057 | 855.744 | 797.681 | 790.508 | 857.931 | 795.444 | 792.782 | 856.837 | 796.562 | 733.590 | 777.850 | 728.134 | 635.124 | 832.056 | 11.840 | 18.758 | 100.0000 | 98.6847 | 25.4676 |
| WangSun2021_AsyncGraph_welfare_240 | 44 | 791.686 | 831.271 | 785.915 | 788.674 | 835.235 | 785.130 | 790.180 | 833.253 | 785.523 | 725.888 | 756.149 | 715.138 | 628.677 | 823.098 | 9.535 | 17.820 | 100.0000 | 98.6725 | 25.1100 |
| Li2026_GraphMultiLine_faithful_72 | 42 | 818.021 | 861.895 | 813.672 | 816.951 | 867.869 | 815.001 | 817.486 | 864.882 | 814.337 | 745.342 | 784.170 | 738.102 | 647.349 | 843.335 | 9.762 | 24.504 | 100.0000 | 98.6811 | 26.6621 |
| Li2026_GraphMultiLine_faithful_72 | 43 | 814.311 | 852.347 | 807.662 | 813.030 | 856.723 | 808.009 | 813.671 | 854.535 | 807.836 | 741.461 | 774.507 | 731.646 | 644.480 | 838.442 | 9.840 | 19.465 | 100.0000 | 98.6847 | 26.3063 |
| Li2026_GraphMultiLine_faithful_72 | 44 | 796.091 | 828.255 | 786.674 | 793.888 | 832.345 | 786.404 | 794.989 | 830.300 | 786.539 | 727.408 | 753.652 | 714.878 | 629.564 | 825.253 | 6.707 | 17.285 | 100.0000 | 98.6669 | 25.3143 |
| Li2026_GraphMultiLine_faithful_240 | 42 | 813.655 | 864.485 | 810.891 | 817.191 | 870.950 | 814.684 | 815.423 | 867.717 | 812.787 | 723.005 | 780.452 | 724.058 | 625.103 | 820.907 | 1.727 | 25.703 | 100.0000 | 98.6725 | 27.2365 |
| Li2026_GraphMultiLine_faithful_240 | 43 | 814.311 | 852.347 | 807.662 | 813.030 | 856.723 | 808.009 | 813.671 | 854.535 | 807.836 | 741.461 | 774.507 | 731.646 | 644.480 | 838.442 | 9.840 | 19.465 | 100.0000 | 98.6847 | 26.3063 |
| Li2026_GraphMultiLine_faithful_240 | 44 | 796.091 | 828.255 | 786.674 | 793.888 | 832.345 | 786.404 | 794.989 | 830.300 | 786.539 | 727.408 | 753.652 | 714.878 | 629.564 | 825.253 | 6.707 | 17.285 | 100.0000 | 98.6669 | 25.3143 |
| Li2026_GraphMultiLine_welfare_72 | 42 | 883.561 | 947.599 | 888.021 | 883.854 | 946.531 | 887.305 | 883.708 | 947.065 | 887.663 | 772.954 | 849.946 | 783.519 | 677.870 | 868.037 | 5.293 | 36.008 | 100.0000 | 98.6847 | 30.5383 |
| Li2026_GraphMultiLine_welfare_72 | 43 | 807.891 | 865.149 | 810.041 | 807.889 | 871.787 | 812.117 | 807.890 | 868.468 | 811.079 | 741.092 | 785.939 | 736.711 | 644.777 | 837.406 | 13.520 | 23.293 | 100.0000 | 98.6847 | 26.5231 |
| Li2026_GraphMultiLine_welfare_72 | 44 | 794.970 | 824.829 | 785.660 | 789.851 | 827.227 | 783.319 | 792.411 | 826.028 | 784.489 | 747.536 | 753.833 | 726.475 | 650.825 | 844.248 | 20.270 | 17.828 | 100.0000 | 98.6649 | 24.4655 |
| Li2026_GraphMultiLine_welfare_240 | 42 | 795.533 | 822.421 | 785.512 | 790.585 | 824.469 | 783.216 | 793.059 | 823.445 | 784.364 | 752.060 | 756.282 | 730.246 | 656.846 | 847.274 | 24.141 | 17.688 | 100.0000 | 98.6699 | 24.2518 |
| Li2026_GraphMultiLine_welfare_240 | 43 | 794.190 | 857.186 | 797.318 | 792.320 | 860.427 | 796.909 | 793.255 | 858.807 | 797.114 | 724.241 | 778.265 | 723.059 | 625.451 | 823.030 | 6.902 | 18.875 | 100.0000 | 98.6847 | 25.8424 |
| Li2026_GraphMultiLine_welfare_240 | 44 | 794.970 | 824.829 | 785.660 | 789.851 | 827.227 | 783.319 | 792.411 | 826.028 | 784.489 | 747.536 | 753.833 | 726.475 | 650.825 | 844.248 | 20.270 | 17.828 | 100.0000 | 98.6649 | 24.4655 |

## Passenger-weighted costs and service by slice

Each weighted cost divides total integer passenger-seconds by total passengers in its cohort and slice. Rows average seeds 42, 43 and 44 for learned controllers. Denials and bus-hours use per-day-cell means.

| Arm | Slice | Weighted core | Weighted bg | Y_all | Denied core | Denied bg | R_core % | R_bg % | Bus h |
|---|---|---|---|---|---|---|---|---|---|
| L_MPC_matched | Block 1 | 756.686 | 793.942 | 772.653 | 8.930 | 17.859 | 100.0000 | 98.7590 | 24.7150 |
| L_MPC_matched | Block 2 | 756.207 | 797.086 | 773.726 | 8.141 | 16.008 | 100.0000 | 98.5708 | 24.5978 |
| L_MPC_matched | Pooled | 756.446 | 795.514 | 773.190 | 8.535 | 16.934 | 100.0000 | 98.6649 | 24.6564 |
| L_MPC_matched | Stressed | 689.677 | 723.892 | 704.340 | 37.000 | 63.625 | 100.0000 | 99.0299 | 26.2751 |
| L0_MPC_matched | Block 1 | 758.914 | 794.676 | 774.240 | 11.305 | 18.125 | 100.0000 | 98.7569 | 24.7226 |
| L0_MPC_matched | Block 2 | 758.925 | 797.425 | 775.425 | 10.773 | 16.258 | 100.0000 | 98.5708 | 24.6018 |
| L0_MPC_matched | Pooled | 758.919 | 796.050 | 774.832 | 11.039 | 17.191 | 100.0000 | 98.6638 | 24.6622 |
| L0_MPC_matched | Stressed | 696.902 | 725.009 | 708.948 | 53.156 | 64.938 | 100.0000 | 99.0234 | 26.1740 |
| one_move_MPC | Block 1 | 758.249 | 795.955 | 774.409 | 7.906 | 18.070 | 100.0000 | 98.7590 | 24.7322 |
| one_move_MPC | Block 2 | 757.721 | 797.906 | 774.943 | 7.594 | 15.922 | 100.0000 | 98.5687 | 24.5946 |
| one_move_MPC | Pooled | 757.985 | 796.931 | 774.676 | 7.750 | 16.996 | 100.0000 | 98.6638 | 24.6634 |
| one_move_MPC | Stressed | 690.856 | 726.766 | 706.246 | 31.688 | 63.719 | 100.0000 | 99.0251 | 26.3200 |
| RL1_hybrid | Block 1 | 788.822 | 827.958 | 805.594 | 18.737 | 27.208 | 100.0000 | 98.7617 | 25.8378 |
| RL1_hybrid | Block 2 | 785.866 | 830.474 | 804.984 | 16.672 | 25.000 | 100.0000 | 98.5786 | 25.8020 |
| RL1_hybrid | Pooled | 787.344 | 829.216 | 805.289 | 17.704 | 26.104 | 100.0000 | 98.6701 | 25.8199 |
| RL1_hybrid | Stressed | 731.884 | 765.716 | 746.383 | 85.396 | 98.542 | 100.0000 | 99.0348 | 27.6037 |
| BC_MPC_student_L1 | Block 1 | 757.086 | 793.644 | 772.754 | 8.984 | 17.701 | 100.0000 | 98.7576 | 24.6971 |
| BC_MPC_student_L1 | Block 2 | 756.482 | 796.883 | 773.797 | 8.365 | 15.727 | 100.0000 | 98.5711 | 24.5953 |
| BC_MPC_student_L1 | Pooled | 756.784 | 795.263 | 773.275 | 8.674 | 16.714 | 100.0000 | 98.6643 | 24.6462 |
| BC_MPC_student_L1 | Stressed | 690.277 | 723.516 | 704.522 | 37.917 | 62.740 | 100.0000 | 99.0272 | 26.2420 |
| ArchB_drop_L1 | Block 1 | 759.357 | 802.701 | 777.933 | 4.927 | 20.766 | 100.0000 | 98.7634 | 25.2241 |
| ArchB_drop_L1 | Block 2 | 758.360 | 806.968 | 779.192 | 4.031 | 18.992 | 100.0000 | 98.5755 | 25.2022 |
| ArchB_drop_L1 | Pooled | 758.858 | 804.834 | 778.562 | 4.479 | 19.879 | 100.0000 | 98.6694 | 25.2132 |
| ArchB_drop_L1 | Stressed | 687.796 | 738.634 | 709.584 | 17.938 | 74.938 | 100.0000 | 99.0348 | 27.2949 |
| ArchA_intercept_L0 | Block 1 | 782.610 | 818.461 | 797.975 | 12.177 | 22.893 | 100.0000 | 98.7588 | 25.5239 |
| ArchA_intercept_L0 | Block 2 | 780.379 | 821.185 | 797.867 | 10.333 | 20.883 | 100.0000 | 98.5699 | 25.5125 |
| ArchA_intercept_L0 | Pooled | 781.495 | 819.823 | 797.921 | 11.255 | 21.888 | 100.0000 | 98.6643 | 25.5182 |
| ArchA_intercept_L0 | Stressed | 715.408 | 753.398 | 731.690 | 57.031 | 81.625 | 100.0000 | 99.0267 | 27.0824 |
| ArchA_intercept_L1 | Block 1 | 783.422 | 828.783 | 802.862 | 16.182 | 27.297 | 100.0000 | 98.7630 | 25.7303 |
| ArchA_intercept_L1 | Block 2 | 780.433 | 831.780 | 802.439 | 13.370 | 26.432 | 100.0000 | 98.5769 | 25.7163 |
| ArchA_intercept_L1 | Pooled | 781.927 | 830.282 | 802.651 | 14.776 | 26.865 | 100.0000 | 98.6699 | 25.7233 |
| ArchA_intercept_L1 | Stressed | 718.868 | 766.608 | 739.328 | 69.438 | 101.229 | 100.0000 | 99.0332 | 27.3511 |
| Behavior_BC | Block 1 | 771.399 | 803.972 | 785.359 | 8.888 | 17.807 | 100.0000 | 98.7590 | 25.1565 |
| Behavior_BC | Block 2 | 768.119 | 805.702 | 784.226 | 7.188 | 16.193 | 100.0000 | 98.5748 | 25.1348 |
| Behavior_BC | Pooled | 769.759 | 804.837 | 784.792 | 8.038 | 17.000 | 100.0000 | 98.6669 | 25.1457 |
| Behavior_BC | Stressed | 702.402 | 730.005 | 714.232 | 40.219 | 63.896 | 100.0000 | 99.0267 | 26.3732 |
| IQL_offline | Block 1 | 770.836 | 796.222 | 781.716 | 13.555 | 17.073 | 100.0000 | 98.7569 | 24.6493 |
| IQL_offline | Block 2 | 766.370 | 797.546 | 779.731 | 10.448 | 15.656 | 100.0000 | 98.5687 | 24.6196 |
| IQL_offline | Pooled | 768.603 | 796.884 | 780.723 | 12.001 | 16.365 | 100.0000 | 98.6628 | 24.6344 |
| IQL_offline | Stressed | 706.606 | 727.495 | 715.558 | 58.010 | 61.990 | 100.0000 | 99.0251 | 26.0644 |
| CQL_offline | Block 1 | 776.644 | 803.127 | 787.994 | 12.221 | 17.810 | 100.0000 | 98.7576 | 25.0387 |
| CQL_offline | Block 2 | 772.738 | 805.020 | 786.573 | 9.901 | 16.263 | 100.0000 | 98.5711 | 25.0253 |
| CQL_offline | Pooled | 774.691 | 804.074 | 787.283 | 11.061 | 17.036 | 100.0000 | 98.6643 | 25.0320 |
| CQL_offline | Stressed | 713.268 | 731.190 | 720.949 | 58.948 | 64.781 | 100.0000 | 99.0262 | 26.3553 |
| CalQL_offline | Block 1 | 777.437 | 802.831 | 788.320 | 15.810 | 18.096 | 100.0000 | 98.7576 | 24.9096 |
| CalQL_offline | Block 2 | 772.984 | 804.554 | 786.514 | 12.591 | 16.643 | 100.0000 | 98.5711 | 24.8957 |
| CalQL_offline | Pooled | 775.211 | 803.692 | 787.417 | 14.201 | 17.370 | 100.0000 | 98.6643 | 24.9026 |
| CalQL_offline | Stressed | 718.787 | 732.144 | 724.511 | 74.500 | 66.438 | 100.0000 | 99.0262 | 26.2528 |
| SAC_online24 | Block 1 | 770.482 | 809.468 | 787.191 | 7.680 | 18.401 | 100.0000 | 98.7645 | 25.4954 |
| SAC_online24 | Block 2 | 769.671 | 812.940 | 788.215 | 6.672 | 16.495 | 100.0000 | 98.5806 | 25.4349 |
| SAC_online24 | Pooled | 770.077 | 811.204 | 787.703 | 7.176 | 17.448 | 100.0000 | 98.6726 | 25.4651 |
| SAC_online24 | Stressed | 699.798 | 733.960 | 714.439 | 38.833 | 65.792 | 100.0000 | 99.0370 | 26.6941 |
| SAC_scratch72 | Block 1 | 777.089 | 811.805 | 791.967 | 11.508 | 21.005 | 100.0000 | 98.7634 | 25.4139 |
| SAC_scratch72 | Block 2 | 774.777 | 814.842 | 791.948 | 9.513 | 19.031 | 100.0000 | 98.5775 | 25.3738 |
| SAC_scratch72 | Pooled | 775.933 | 813.323 | 791.958 | 10.510 | 20.018 | 100.0000 | 98.6705 | 25.3938 |
| SAC_scratch72 | Stressed | 709.813 | 738.685 | 722.187 | 55.615 | 74.854 | 100.0000 | 99.0327 | 26.6269 |
| WSRL_hybrid | Block 1 | 770.613 | 797.321 | 782.059 | 17.115 | 17.357 | 100.0000 | 98.7573 | 24.5114 |
| WSRL_hybrid | Block 2 | 765.864 | 798.458 | 779.833 | 12.862 | 15.930 | 100.0000 | 98.5701 | 24.4890 |
| WSRL_hybrid | Pooled | 768.238 | 797.889 | 780.946 | 14.988 | 16.643 | 100.0000 | 98.6637 | 24.5002 |
| WSRL_hybrid | Stressed | 710.206 | 728.312 | 717.966 | 71.073 | 63.260 | 100.0000 | 99.0256 | 25.9300 |
| RLPD_hybrid | Block 1 | 786.935 | 829.841 | 805.323 | 7.250 | 26.023 | 100.0000 | 98.7669 | 26.2759 |
| RLPD_hybrid | Block 2 | 785.566 | 833.304 | 806.025 | 6.391 | 24.031 | 100.0000 | 98.5789 | 26.2411 |
| RLPD_hybrid | Pooled | 786.250 | 831.572 | 805.674 | 6.820 | 25.027 | 100.0000 | 98.6729 | 26.2585 |
| RLPD_hybrid | Stressed | 712.003 | 756.208 | 730.948 | 37.479 | 91.677 | 100.0000 | 99.0359 | 27.4938 |
| Ensemble_SAC_hybrid | Block 1 | 779.079 | 817.688 | 795.626 | 11.214 | 19.875 | 100.0000 | 98.7661 | 25.5727 |
| Ensemble_SAC_hybrid | Block 2 | 776.656 | 820.274 | 795.350 | 8.911 | 18.219 | 100.0000 | 98.5826 | 25.5469 |
| Ensemble_SAC_hybrid | Pooled | 777.868 | 818.981 | 795.488 | 10.062 | 19.047 | 100.0000 | 98.6744 | 25.5598 |
| Ensemble_SAC_hybrid | Stressed | 710.705 | 744.318 | 725.111 | 52.896 | 71.292 | 100.0000 | 99.0397 | 26.8110 |
| Distributional_QR_hybrid | Block 1 | 784.593 | 815.539 | 797.855 | 17.742 | 21.641 | 100.0000 | 98.7661 | 25.3262 |
| Distributional_QR_hybrid | Block 2 | 779.714 | 817.766 | 796.022 | 13.448 | 19.495 | 100.0000 | 98.5762 | 25.3183 |
| Distributional_QR_hybrid | Pooled | 782.153 | 816.652 | 796.939 | 15.595 | 20.568 | 100.0000 | 98.6711 | 25.3223 |
| Distributional_QR_hybrid | Stressed | 723.774 | 743.686 | 732.308 | 79.250 | 77.500 | 100.0000 | 99.0354 | 26.5932 |
| WangSun2020_PPO_faithful_72 | Block 1 | 774.025 | 812.938 | 790.702 | 11.685 | 19.786 | 100.0000 | 98.7639 | 25.2636 |
| WangSun2020_PPO_faithful_72 | Block 2 | 770.476 | 815.238 | 789.660 | 8.914 | 17.823 | 100.0000 | 98.5823 | 25.2460 |
| WangSun2020_PPO_faithful_72 | Pooled | 772.250 | 814.088 | 790.181 | 10.299 | 18.805 | 100.0000 | 98.6731 | 25.2548 |
| WangSun2020_PPO_faithful_72 | Stressed | 707.559 | 738.440 | 720.794 | 54.875 | 70.812 | 100.0000 | 99.0359 | 26.4797 |
| WangSun2020_PPO_faithful_240 | Block 1 | 774.025 | 812.938 | 790.702 | 11.685 | 19.786 | 100.0000 | 98.7639 | 25.2636 |
| WangSun2020_PPO_faithful_240 | Block 2 | 770.476 | 815.238 | 789.660 | 8.914 | 17.823 | 100.0000 | 98.5823 | 25.2460 |
| WangSun2020_PPO_faithful_240 | Pooled | 772.250 | 814.088 | 790.181 | 10.299 | 18.805 | 100.0000 | 98.6731 | 25.2548 |
| WangSun2020_PPO_faithful_240 | Stressed | 707.559 | 738.440 | 720.794 | 54.875 | 70.812 | 100.0000 | 99.0359 | 26.4797 |
| WangSun2020_PPO_welfare_72 | Block 1 | 796.026 | 817.721 | 805.324 | 29.932 | 22.531 | 100.0000 | 98.7651 | 25.4441 |
| WangSun2020_PPO_welfare_72 | Block 2 | 793.266 | 819.820 | 804.646 | 25.901 | 20.768 | 100.0000 | 98.5809 | 25.4319 |
| WangSun2020_PPO_welfare_72 | Pooled | 794.646 | 818.770 | 804.985 | 27.917 | 21.650 | 100.0000 | 98.6730 | 25.4380 |
| WangSun2020_PPO_welfare_72 | Stressed | 741.701 | 749.494 | 745.041 | 123.854 | 81.583 | 100.0000 | 99.0359 | 26.8933 |
| WangSun2020_PPO_welfare_240 | Block 1 | 774.762 | 807.959 | 788.989 | 26.951 | 18.745 | 100.0000 | 98.7627 | 24.5108 |
| WangSun2020_PPO_welfare_240 | Block 2 | 769.799 | 809.158 | 786.667 | 20.938 | 17.422 | 100.0000 | 98.5797 | 24.5017 |
| WangSun2020_PPO_welfare_240 | Pooled | 772.280 | 808.559 | 787.828 | 23.944 | 18.083 | 100.0000 | 98.6712 | 24.5063 |
| WangSun2020_PPO_welfare_240 | Stressed | 727.992 | 738.386 | 732.447 | 116.979 | 69.823 | 100.0000 | 99.0348 | 25.9389 |
| WangSun2021_AsyncGraph_faithful_72 | Block 1 | 773.212 | 809.065 | 788.578 | 20.839 | 18.818 | 100.0000 | 98.7627 | 24.7370 |
| WangSun2021_AsyncGraph_faithful_72 | Block 2 | 768.717 | 810.246 | 786.515 | 16.026 | 17.380 | 100.0000 | 98.5803 | 24.7246 |
| WangSun2021_AsyncGraph_faithful_72 | Pooled | 770.964 | 809.656 | 787.546 | 18.432 | 18.099 | 100.0000 | 98.6715 | 24.7308 |
| WangSun2021_AsyncGraph_faithful_72 | Stressed | 719.032 | 737.441 | 726.922 | 88.729 | 68.750 | 100.0000 | 99.0348 | 26.1144 |
| WangSun2021_AsyncGraph_faithful_240 | Block 1 | 771.925 | 808.264 | 787.499 | 18.898 | 18.490 | 100.0000 | 98.7627 | 24.7613 |
| WangSun2021_AsyncGraph_faithful_240 | Block 2 | 767.204 | 809.508 | 785.334 | 14.211 | 16.990 | 100.0000 | 98.5803 | 24.7470 |
| WangSun2021_AsyncGraph_faithful_240 | Pooled | 769.565 | 808.886 | 786.416 | 16.555 | 17.740 | 100.0000 | 98.6715 | 24.7541 |
| WangSun2021_AsyncGraph_faithful_240 | Stressed | 715.012 | 736.555 | 724.245 | 79.323 | 67.333 | 100.0000 | 99.0348 | 26.1437 |
| WangSun2021_AsyncGraph_welfare_72 | Block 1 | 810.549 | 853.767 | 829.071 | 19.034 | 29.872 | 100.0000 | 98.7671 | 27.0732 |
| WangSun2021_AsyncGraph_welfare_72 | Block 2 | 807.086 | 853.760 | 827.089 | 15.253 | 27.424 | 100.0000 | 98.5877 | 27.0555 |
| WangSun2021_AsyncGraph_welfare_72 | Pooled | 808.818 | 853.763 | 828.080 | 17.143 | 28.648 | 100.0000 | 98.6774 | 27.0644 |
| WangSun2021_AsyncGraph_welfare_72 | Stressed | 740.916 | 776.798 | 756.294 | 84.385 | 104.927 | 100.0000 | 99.0435 | 28.3414 |
| WangSun2021_AsyncGraph_welfare_240 | Block 1 | 770.437 | 818.681 | 791.113 | 14.302 | 18.589 | 100.0000 | 98.7705 | 25.1199 |
| WangSun2021_AsyncGraph_welfare_240 | Block 2 | 766.116 | 820.155 | 789.276 | 10.461 | 17.036 | 100.0000 | 98.5908 | 25.1093 |
| WangSun2021_AsyncGraph_welfare_240 | Pooled | 768.276 | 819.418 | 790.194 | 12.382 | 17.812 | 100.0000 | 98.6806 | 25.1146 |
| WangSun2021_AsyncGraph_welfare_240 | Stressed | 707.084 | 744.256 | 723.015 | 61.531 | 67.438 | 100.0000 | 99.0479 | 26.4529 |
| Li2026_GraphMultiLine_faithful_72 | Block 1 | 786.870 | 823.735 | 802.669 | 9.404 | 21.547 | 100.0000 | 98.7674 | 26.1064 |
| Li2026_GraphMultiLine_faithful_72 | Block 2 | 785.263 | 826.973 | 803.138 | 8.135 | 19.289 | 100.0000 | 98.5877 | 26.0820 |
| Li2026_GraphMultiLine_faithful_72 | Pooled | 786.066 | 825.354 | 802.904 | 8.770 | 20.418 | 100.0000 | 98.6776 | 26.0942 |
| Li2026_GraphMultiLine_faithful_72 | Stressed | 713.669 | 747.594 | 728.208 | 45.792 | 75.979 | 100.0000 | 99.0424 | 27.2958 |
| Li2026_GraphMultiLine_faithful_240 | Block 1 | 784.764 | 824.380 | 801.742 | 6.484 | 21.849 | 100.0000 | 98.7661 | 26.2957 |
| Li2026_GraphMultiLine_faithful_240 | Block 2 | 784.511 | 827.728 | 803.032 | 5.698 | 19.786 | 100.0000 | 98.5833 | 26.2756 |
| Li2026_GraphMultiLine_faithful_240 | Pooled | 784.637 | 826.054 | 802.387 | 6.091 | 20.818 | 100.0000 | 98.6747 | 26.2857 |
| Li2026_GraphMultiLine_faithful_240 | Stressed | 706.231 | 746.589 | 723.527 | 31.792 | 77.250 | 100.0000 | 99.0392 | 27.3941 |
| Li2026_GraphMultiLine_welfare_72 | Block 1 | 806.496 | 856.457 | 827.908 | 14.302 | 26.638 | 100.0000 | 98.7671 | 27.1708 |
| Li2026_GraphMultiLine_welfare_72 | Block 2 | 804.788 | 857.970 | 827.580 | 11.753 | 24.781 | 100.0000 | 98.5891 | 27.1805 |
| Li2026_GraphMultiLine_welfare_72 | Pooled | 805.642 | 857.213 | 827.744 | 13.027 | 25.710 | 100.0000 | 98.6781 | 27.1757 |
| Li2026_GraphMultiLine_welfare_72 | Stressed | 729.851 | 774.302 | 748.902 | 64.740 | 95.885 | 100.0000 | 99.0441 | 28.2151 |
| Li2026_GraphMultiLine_welfare_240 | Block 1 | 773.301 | 811.091 | 789.497 | 19.174 | 18.802 | 100.0000 | 98.7644 | 24.8606 |
| Li2026_GraphMultiLine_welfare_240 | Block 2 | 769.329 | 812.462 | 787.815 | 15.034 | 17.458 | 100.0000 | 98.5819 | 24.8460 |
| Li2026_GraphMultiLine_welfare_240 | Pooled | 771.315 | 811.776 | 788.656 | 17.104 | 18.130 | 100.0000 | 98.6732 | 24.8533 |
| Li2026_GraphMultiLine_welfare_240 | Stressed | 717.053 | 739.315 | 726.594 | 84.229 | 69.062 | 100.0000 | 99.0365 | 26.1865 |

## Executive tables

### 1. Intercept and frozen Pilot 1C comparison

Audit metrics pool both held-out panels within each fit. Fresh costs cover all 16 development days. Each mean weights the three training seeds equally.

| Arm | Seed | Start MAPE % | Core sign % | Stationary sign % | Core MAE | Stationary MAE | Y_core | Y_bg | Y_all |
|---|---|---|---|---|---|---|---|---|---|
| ArchA_intercept_L0 | mean | 2.55 | 54.15 | 54.38 | 2.6055 | 2.6201 | 802.818 | 841.268 | 797.921 |
| ArchA_intercept_L0 | 42 | 3.74 | 50.36 | 50.78 | 3.2238 | 3.1955 | 799.629 | 830.629 | 789.565 |
| ArchA_intercept_L0 | 43 | 2.25 | 53.57 | 51.45 | 2.6364 | 2.7373 | 801.201 | 840.028 | 796.608 |
| ArchA_intercept_L0 | 44 | 1.67 | 58.51 | 60.91 | 1.9564 | 1.9275 | 807.623 | 853.149 | 807.590 |
| ArchA_intercept_L1 | mean | 3.43 | 55.22 | 54.73 | 2.1035 | 2.1541 | 802.645 | 852.221 | 802.651 |
| ArchA_intercept_L1 | 42 | 5.77 | 56.57 | 56.21 | 2.2130 | 2.2280 | 798.230 | 843.109 | 794.958 |
| ArchA_intercept_L1 | 43 | 2.61 | 55.93 | 55.38 | 2.1635 | 2.2603 | 806.278 | 855.807 | 808.302 |
| ArchA_intercept_L1 | 44 | 1.91 | 53.17 | 52.60 | 1.9339 | 1.9739 | 803.425 | 857.747 | 804.692 |
| RL1_hybrid | mean | 3.85 | 52.57 | 51.36 | 2.5243 | 2.5789 | 806.031 | 850.915 | 805.289 |
| RL1_hybrid | 42 | 5.93 | 58.74 | 58.35 | 2.5148 | 2.6355 | 807.969 | 849.160 | 810.135 |
| RL1_hybrid | 43 | 2.07 | 45.33 | 43.01 | 2.8165 | 2.8774 | 808.965 | 855.931 | 807.084 |
| RL1_hybrid | 44 | 3.54 | 53.65 | 52.72 | 2.2416 | 2.2239 | 801.161 | 847.656 | 798.649 |

### 2. Three-seed D4 and D3 comparison

C, B and A denote Y_core, Y_background and Y_all in seconds per passenger. Blocks 1 and 2 each have 128 day-cells. The pooled and stressed views have 256 and 32. D3 suffixes specify the episode cap.

| Arm | Block 1 C | Block 1 B | Block 1 A | Block 2 C | Block 2 B | Block 2 A | Pooled C | Pooled B | Pooled A | Stressed C | Stressed B | Stressed A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_MPC_matched | 777.549 | 816.144 | 772.653 | 777.558 | 820.807 | 773.726 | 777.554 | 818.476 | 773.190 | 713.633 | 746.380 | 704.340 |
| L0_MPC_matched | 779.487 | 816.932 | 774.240 | 779.950 | 821.002 | 775.425 | 779.719 | 818.967 | 774.832 | 720.424 | 747.514 | 708.948 |
| one_move_MPC | 779.453 | 818.393 | 774.409 | 779.434 | 821.620 | 774.943 | 779.444 | 820.007 | 774.676 | 715.247 | 749.749 | 706.246 |
| RL1_hybrid | 807.409 | 848.950 | 805.594 | 804.654 | 852.881 | 804.984 | 806.031 | 850.915 | 805.289 | 751.937 | 786.773 | 746.383 |
| BC_MPC_student_L1 | 777.956 | 815.896 | 772.754 | 777.849 | 820.676 | 773.797 | 777.902 | 818.286 | 773.275 | 714.248 | 746.170 | 704.522 |
| ArchB_drop_L1 | 780.936 | 825.105 | 777.933 | 780.132 | 830.917 | 779.192 | 780.534 | 828.011 | 778.562 | 711.975 | 761.179 | 709.584 |
| ArchA_intercept_L0 | 804.024 | 839.233 | 797.975 | 801.611 | 843.304 | 797.867 | 802.818 | 841.268 | 797.921 | 739.234 | 775.590 | 731.690 |
| ArchA_intercept_L1 | 804.188 | 850.033 | 802.862 | 801.101 | 854.410 | 802.439 | 802.645 | 852.221 | 802.651 | 741.783 | 788.637 | 739.328 |
| Behavior_BC | 794.404 | 827.832 | 785.359 | 791.019 | 831.180 | 784.226 | 792.711 | 829.506 | 784.792 | 726.975 | 753.002 | 714.232 |
| IQL_offline | 792.995 | 818.771 | 781.716 | 788.380 | 821.180 | 779.731 | 790.687 | 819.975 | 780.723 | 731.063 | 750.580 | 715.558 |
| CQL_offline | 799.482 | 826.908 | 787.994 | 795.288 | 830.278 | 786.573 | 797.385 | 828.593 | 787.283 | 738.657 | 754.523 | 720.949 |
| CalQL_offline | 799.565 | 826.128 | 788.320 | 794.786 | 829.149 | 786.514 | 797.176 | 827.638 | 787.417 | 743.549 | 755.219 | 724.511 |
| SAC_online24 | 793.133 | 833.569 | 787.191 | 792.409 | 838.877 | 788.215 | 792.771 | 836.223 | 787.703 | 724.288 | 757.230 | 714.439 |
| SAC_scratch72 | 799.267 | 834.390 | 791.967 | 796.927 | 838.924 | 791.948 | 798.097 | 836.657 | 791.958 | 735.447 | 761.861 | 722.187 |
| WSRL_hybrid | 792.308 | 820.116 | 782.059 | 787.466 | 822.321 | 779.833 | 789.887 | 821.219 | 780.946 | 734.723 | 751.450 | 717.966 |
| RLPD_hybrid | 809.208 | 852.587 | 805.323 | 807.977 | 857.635 | 806.025 | 808.593 | 855.111 | 805.674 | 736.585 | 778.210 | 730.948 |
| Ensemble_SAC_hybrid | 801.341 | 840.547 | 795.626 | 798.915 | 844.755 | 795.350 | 800.128 | 842.651 | 795.488 | 734.072 | 766.995 | 725.111 |
| Distributional_QR_hybrid | 807.340 | 838.312 | 797.855 | 802.214 | 842.390 | 796.022 | 804.777 | 840.351 | 796.939 | 749.600 | 766.847 | 732.308 |
| WangSun2020_PPO_faithful_72 | 796.368 | 836.780 | 790.702 | 792.774 | 840.808 | 789.660 | 794.571 | 838.794 | 790.181 | 732.320 | 761.818 | 720.794 |
| WangSun2020_PPO_faithful_240 | 796.368 | 836.780 | 790.702 | 792.774 | 840.808 | 789.660 | 794.571 | 838.794 | 790.181 | 732.320 | 761.818 | 720.794 |
| WangSun2020_PPO_welfare_72 | 816.732 | 839.637 | 805.324 | 813.883 | 842.775 | 804.646 | 815.307 | 841.206 | 804.985 | 765.415 | 772.338 | 745.041 |
| WangSun2020_PPO_welfare_240 | 795.329 | 831.257 | 788.989 | 790.342 | 833.487 | 786.667 | 792.836 | 832.372 | 787.828 | 751.703 | 761.911 | 732.447 |
| WangSun2021_AsyncGraph_faithful_72 | 794.545 | 832.833 | 788.578 | 790.057 | 835.159 | 786.515 | 792.301 | 833.996 | 787.546 | 743.174 | 761.028 | 726.922 |
| WangSun2021_AsyncGraph_faithful_240 | 793.395 | 831.959 | 787.499 | 788.691 | 834.383 | 785.334 | 791.043 | 833.171 | 786.416 | 739.283 | 760.091 | 724.245 |
| WangSun2021_AsyncGraph_welfare_72 | 832.027 | 876.205 | 829.071 | 828.697 | 877.337 | 827.089 | 830.362 | 876.771 | 828.080 | 764.927 | 799.343 | 756.294 |
| WangSun2021_AsyncGraph_welfare_240 | 792.218 | 842.967 | 791.113 | 787.929 | 845.759 | 789.276 | 790.074 | 844.363 | 790.194 | 731.533 | 768.063 | 723.015 |
| Li2026_GraphMultiLine_faithful_72 | 809.474 | 847.499 | 802.669 | 807.957 | 852.312 | 803.138 | 808.715 | 849.906 | 802.904 | 738.070 | 770.776 | 728.208 |
| Li2026_GraphMultiLine_faithful_240 | 808.019 | 848.362 | 801.742 | 808.037 | 853.339 | 803.032 | 808.028 | 850.851 | 802.387 | 730.625 | 769.537 | 723.527 |
| Li2026_GraphMultiLine_welfare_72 | 828.808 | 879.192 | 827.908 | 827.198 | 881.848 | 827.580 | 828.003 | 880.520 | 827.744 | 753.861 | 796.573 | 748.902 |
| Li2026_GraphMultiLine_welfare_240 | 794.898 | 834.812 | 789.497 | 790.919 | 837.374 | 787.815 | 792.908 | 836.093 | 788.656 | 741.279 | 762.793 | 726.594 |

### 3. Resource ledger and single-thread batch-one CPU latency

Val core gives the selected VAL_P3 cost. Selected identifies the deployed checkpoint. Intercept batches span four online episodes. Offline, online, validation and evaluation count episodes. Reused counts evaluation episodes shared with an identical selected policy. These carry their full exposure and zero additional rollout time. Fit includes offline, online and validation. Total includes the additional evaluation and verification stages itemized in JSON. Latencies are in ms.

| Arm | Seed | Val core | Selected | Offline | Online | Val | Eval | Reused | Fit veh-s | Fit decisions | Updates | Fit s | Total veh-s | Total decisions | Total s | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L_MPC_matched | fixed | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22723378 | 114688 | 142.7 | 0.4660 | 1.5395 | 2.3365 |
| L0_MPC_matched | fixed | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22728711 | 114688 | 110.9 | 0.4626 | 1.6513 | 2.5058 |
| one_move_MPC | fixed | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22729782 | 114688 | 82.2 | 0.3412 | 0.7217 | 1.0838 |
| RL1_hybrid | 42 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 51643253 | 237575 | 169.7 | 0.5710 | 1.2268 | 1.7136 |
| RL1_hybrid | 43 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 51063780 | 237461 | 175.3 | 0.5817 | 1.2567 | 1.7009 |
| RL1_hybrid | 44 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 49967160 | 237199 | 176.8 | 0.5937 | 1.1945 | 1.7149 |
| BC_MPC_student_L1 | 42 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22715352 | 114688 | 106.6 | 0.6475 | 1.3088 | 1.7775 |
| BC_MPC_student_L1 | 43 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22714063 | 114688 | 119.3 | 0.6217 | 1.2227 | 1.9094 |
| BC_MPC_student_L1 | 44 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 22712430 | 114688 | 122.1 | 0.6272 | 1.2785 | 1.9547 |
| ArchB_drop_L1 | 42 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 23193614 | 114688 | 116.8 | 0.6831 | 1.5157 | 2.2855 |
| ArchB_drop_L1 | 43 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 23316168 | 114688 | 99.3 | 0.7204 | 1.5681 | 2.1316 |
| ArchB_drop_L1 | 44 | — | — | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 0 | 0.0 | 23199624 | 114688 | 102.9 | 0.6296 | 1.4861 | 2.2231 |
| ArchA_intercept_L0 | 42 | 799.162 | offline | 48 | 24 | 288 | 256 | 0 | 33310305 | 161280 | 20900 | 516.7 | 82433471 | 398497 | 691.8 | 0.6754 | 1.5553 | 2.1490 |
| ArchA_intercept_L0 | 43 | 799.611 | batch 2 | 48 | 24 | 288 | 256 | 0 | 33630735 | 161280 | 20900 | 512.8 | 83308291 | 398456 | 693.4 | 0.6407 | 1.3919 | 2.1231 |
| ArchA_intercept_L0 | 44 | 804.981 | batch 4 | 48 | 24 | 288 | 256 | 0 | 33999591 | 161280 | 20900 | 520.6 | 85462132 | 398947 | 705.2 | 0.6685 | 1.5737 | 2.1105 |
| ArchA_intercept_L1 | 42 | 797.876 | batch 1 | 48 | 24 | 288 | 256 | 0 | 33772199 | 161280 | 20900 | 521.3 | 84175224 | 402112 | 708.9 | 0.6980 | 1.5757 | 2.0870 |
| ArchA_intercept_L1 | 43 | 806.626 | batch 2 | 48 | 24 | 288 | 256 | 0 | 34060128 | 161280 | 20900 | 517.4 | 85289896 | 398788 | 701.8 | 0.7061 | 1.4808 | 2.0319 |
| ArchA_intercept_L1 | 44 | 801.859 | batch 3 | 48 | 24 | 288 | 256 | 0 | 33984990 | 161280 | 20900 | 519.8 | 84984498 | 398548 | 713.1 | 0.6971 | 1.3177 | 1.7957 |
| Behavior_BC | 42 | 788.773 | offline | 48 | 0 | 64 | 256 | 0 | 10221280 | 50176 | 2000 | 33.3 | 33302209 | 164864 | 151.7 | 0.6367 | 1.3058 | 1.9656 |
| Behavior_BC | 43 | 790.748 | offline | 48 | 0 | 64 | 256 | 0 | 10225096 | 50176 | 2000 | 33.4 | 33340301 | 164864 | 155.5 | 0.7024 | 1.2482 | 1.7758 |
| Behavior_BC | 44 | 793.531 | offline | 48 | 0 | 64 | 256 | 0 | 10258992 | 50176 | 2000 | 33.8 | 33585616 | 164864 | 174.1 | 0.6429 | 1.2190 | 1.5771 |
| IQL_offline | 42 | 785.631 | offline | 48 | 0 | 64 | 256 | 0 | 10025712 | 50176 | 4000 | 51.0 | 33173840 | 168448 | 207.1 | 0.6059 | 1.2526 | 1.7900 |
| IQL_offline | 43 | 790.249 | offline | 48 | 0 | 64 | 256 | 0 | 10126861 | 50176 | 4000 | 52.4 | 32909237 | 164864 | 229.5 | 0.6485 | 1.2299 | 1.8337 |
| IQL_offline | 44 | 790.895 | offline | 48 | 0 | 64 | 256 | 0 | 10158133 | 50176 | 4000 | 52.0 | 33085747 | 164864 | 196.3 | 0.6518 | 1.3057 | 1.9691 |
| CQL_offline | 42 | 798.750 | offline | 48 | 0 | 64 | 256 | 0 | 10220576 | 50176 | 4000 | 62.3 | 33392048 | 164864 | 179.0 | 0.5460 | 1.0194 | 1.4814 |
| CQL_offline | 43 | 793.814 | offline | 48 | 0 | 64 | 256 | 0 | 10262136 | 50176 | 4000 | 61.4 | 33565168 | 164864 | 175.6 | 0.6429 | 1.5897 | 1.8826 |
| CQL_offline | 44 | 797.921 | offline | 48 | 0 | 64 | 256 | 0 | 10157113 | 50176 | 4000 | 61.7 | 32891039 | 164864 | 176.8 | 0.5774 | 1.5091 | 2.0083 |
| CalQL_offline | 42 | 796.069 | offline | 48 | 0 | 64 | 256 | 0 | 10191349 | 50176 | 4000 | 66.6 | 33088128 | 164864 | 173.4 | 0.6267 | 1.5178 | 1.8816 |
| CalQL_offline | 43 | 795.141 | offline | 48 | 0 | 64 | 256 | 0 | 10256774 | 50176 | 4000 | 66.4 | 33526844 | 164864 | 188.3 | 0.7013 | 1.5402 | 1.8399 |
| CalQL_offline | 44 | 797.337 | offline | 48 | 0 | 64 | 256 | 0 | 10143442 | 50176 | 4000 | 65.2 | 32827347 | 164864 | 188.8 | 0.6510 | 1.4980 | 1.7631 |
| SAC_online24 | 42 | 789.422 | episode 8 | 0 | 24 | 96 | 256 | 0 | 11244663 | 53760 | 2688 | 81.1 | 35071367 | 168448 | 188.6 | 0.5530 | 1.4510 | 1.8377 |
| SAC_online24 | 43 | 790.182 | episode 8 | 0 | 24 | 96 | 256 | 0 | 11153596 | 53760 | 2688 | 81.3 | 34266983 | 168448 | 178.0 | 0.5560 | 1.3985 | 1.8795 |
| SAC_online24 | 44 | 791.261 | episode 8 | 0 | 24 | 96 | 256 | 0 | 11514388 | 53760 | 2688 | 81.9 | 34980312 | 168448 | 184.6 | 0.9254 | 1.6278 | 2.0025 |
| SAC_scratch72 | 42 | 796.802 | episode 48 | 0 | 72 | 96 | 256 | 0 | 16208871 | 75264 | 8064 | 160.2 | 39685515 | 189952 | 267.2 | 0.7978 | 1.3670 | 1.6612 |
| SAC_scratch72 | 43 | 794.937 | episode 24 | 0 | 72 | 96 | 256 | 0 | 16032296 | 75264 | 8064 | 159.6 | 39359913 | 189952 | 269.9 | 0.7634 | 1.3755 | 1.7074 |
| SAC_scratch72 | 44 | 798.012 | episode 24 | 0 | 72 | 96 | 256 | 0 | 16337395 | 75264 | 8064 | 161.1 | 39742007 | 189952 | 263.4 | 0.7671 | 1.2872 | 1.4846 |
| WSRL_hybrid | 42 | 785.631 | offline | 48 | 24 | 160 | 256 | 0 | 22288416 | 103936 | 6688 | 130.2 | 44687666 | 218624 | 261.5 | 0.8053 | 1.3527 | 1.5546 |
| WSRL_hybrid | 43 | 788.177 | episode 24 | 48 | 24 | 160 | 256 | 0 | 21000428 | 103936 | 6688 | 129.9 | 43411697 | 218624 | 238.1 | 0.7747 | 1.3044 | 1.6801 |
| WSRL_hybrid | 44 | 790.895 | offline | 48 | 24 | 160 | 256 | 0 | 21342962 | 103936 | 6688 | 129.9 | 44270576 | 218624 | 244.0 | 0.7760 | 1.4299 | 1.7393 |
| RLPD_hybrid | 42 | 811.598 | episode 24 | 48 | 24 | 96 | 256 | 0 | 15875768 | 75264 | 43008 | 490.2 | 39933488 | 189952 | 599.1 | 0.7563 | 1.3622 | 1.6605 |
| RLPD_hybrid | 43 | 796.953 | episode 8 | 48 | 24 | 96 | 256 | 0 | 16141937 | 75264 | 43008 | 495.4 | 40690066 | 189952 | 595.5 | 0.6544 | 2.1605 | 3.2242 |
| RLPD_hybrid | 44 | 811.123 | episode 8 | 48 | 24 | 96 | 256 | 0 | 16191093 | 75264 | 43008 | 615.3 | 40184786 | 189952 | 710.0 | 0.7797 | 2.2029 | 2.8812 |
| Ensemble_SAC_hybrid | 42 | 796.974 | episode 24 | 48 | 24 | 128 | 256 | 0 | 18611489 | 89600 | 4688 | 119.8 | 42108662 | 204288 | 216.2 | 0.7988 | 2.2055 | 3.2610 |
| Ensemble_SAC_hybrid | 43 | 798.039 | episode 24 | 48 | 24 | 128 | 256 | 0 | 18382611 | 89600 | 4688 | 122.7 | 42197721 | 204288 | 216.4 | 0.7334 | 2.2579 | 3.3419 |
| Ensemble_SAC_hybrid | 44 | 800.542 | episode 24 | 48 | 24 | 128 | 256 | 0 | 18469366 | 89600 | 4688 | 123.8 | 41824780 | 204288 | 214.7 | 0.8590 | 2.4412 | 3.4500 |
| Distributional_QR_hybrid | 42 | 800.677 | episode 24 | 48 | 24 | 128 | 256 | 0 | 18456928 | 89600 | 4688 | 104.5 | 41776923 | 204288 | 195.1 | 1.0062 | 2.5573 | 3.3480 |
| Distributional_QR_hybrid | 43 | 807.191 | episode 8 | 48 | 24 | 128 | 256 | 0 | 18473652 | 89600 | 4688 | 104.3 | 41901925 | 204288 | 216.6 | 0.9663 | 2.4131 | 3.4734 |
| Distributional_QR_hybrid | 44 | 803.733 | episode 24 | 48 | 24 | 128 | 256 | 0 | 18451459 | 89600 | 4688 | 104.8 | 41714201 | 204288 | 199.8 | 0.9881 | 2.5232 | 3.3091 |
| WangSun2020_PPO_faithful_72 | 42 | 793.334 | episode 48 | 0 | 72 | 96 | 256 | 0 | 15775125 | 75264 | 504 | 75.9 | 38834949 | 189952 | 163.7 | 0.4528 | 0.6926 | 0.7826 |
| WangSun2020_PPO_faithful_72 | 43 | 792.762 | episode 48 | 0 | 72 | 96 | 256 | 0 | 15729304 | 75264 | 504 | 77.0 | 39025518 | 189952 | 151.1 | 0.4559 | 0.6877 | 0.8062 |
| WangSun2020_PPO_faithful_72 | 44 | 792.842 | episode 48 | 0 | 72 | 96 | 256 | 0 | 15954587 | 75264 | 504 | 77.8 | 39423045 | 189952 | 147.4 | 0.4596 | 0.7203 | 0.7912 |
| WangSun2020_PPO_faithful_240 | 42 | 793.334 | episode 48 | 0 | 168 | 160 | 256 | 256 | 30490801 | 146944 | 1176 | 152.3 | 53550625 | 261632 | 153.2 | 0.4509 | 0.6058 | 0.6711 |
| WangSun2020_PPO_faithful_240 | 43 | 792.762 | episode 48 | 0 | 168 | 160 | 256 | 256 | 30438035 | 146944 | 1176 | 154.7 | 53734249 | 261632 | 155.6 | 0.4516 | 0.6463 | 0.7617 |
| WangSun2020_PPO_faithful_240 | 44 | 792.842 | episode 48 | 0 | 168 | 160 | 256 | 256 | 30925881 | 146944 | 1176 | 150.9 | 54394339 | 261632 | 151.9 | 0.4558 | 0.7426 | 0.8504 |
| WangSun2020_PPO_welfare_72 | 42 | 817.013 | episode 72 | 0 | 72 | 96 | 256 | 0 | 16755396 | 75264 | 504 | 91.2 | 39637588 | 189952 | 189.2 | 0.5982 | 1.2057 | 1.5423 |
| WangSun2020_PPO_welfare_72 | 43 | 809.843 | episode 48 | 0 | 72 | 96 | 256 | 0 | 16277972 | 75264 | 504 | 88.2 | 40849495 | 189952 | 183.4 | 0.6236 | 1.1971 | 1.6036 |
| WangSun2020_PPO_welfare_72 | 44 | 816.822 | episode 72 | 0 | 72 | 96 | 256 | 0 | 15710137 | 75264 | 504 | 90.1 | 38587352 | 189952 | 191.1 | 0.5518 | 0.7845 | 0.8677 |
| WangSun2020_PPO_welfare_240 | 42 | 792.365 | episode 120 | 0 | 216 | 192 | 256 | 0 | 38709688 | 182784 | 1512 | 216.7 | 61015511 | 297472 | 314.2 | 0.5650 | 0.8824 | 1.1045 |
| WangSun2020_PPO_welfare_240 | 43 | 790.215 | episode 216 | 0 | 240 | 224 | 256 | 0 | 43800878 | 207872 | 1680 | 237.9 | 66749691 | 322560 | 332.6 | 0.5124 | 0.7971 | 1.0266 |
| WangSun2020_PPO_welfare_240 | 44 | 792.313 | episode 120 | 0 | 216 | 192 | 256 | 0 | 37725910 | 182784 | 1512 | 213.4 | 60226240 | 297472 | 312.1 | 0.5995 | 1.0825 | 1.4469 |
| WangSun2021_AsyncGraph_faithful_72 | 42 | 792.338 | episode 72 | 0 | 72 | 96 | 256 | 0 | 15494561 | 75264 | 504 | 75.7 | 37809960 | 189952 | 148.1 | 0.4649 | 0.7455 | 0.8222 |
| WangSun2021_AsyncGraph_faithful_72 | 43 | 789.028 | episode 48 | 0 | 72 | 96 | 256 | 0 | 15561080 | 75264 | 504 | 76.7 | 39048015 | 189952 | 146.2 | 0.4630 | 0.7095 | 0.7598 |
| WangSun2021_AsyncGraph_faithful_72 | 44 | 791.511 | episode 48 | 0 | 72 | 96 | 256 | 0 | 15336887 | 75264 | 504 | 75.2 | 37910213 | 189952 | 146.2 | 0.4391 | 0.5213 | 0.6048 |
| WangSun2021_AsyncGraph_faithful_240 | 42 | 787.856 | episode 216 | 0 | 240 | 224 | 256 | 0 | 41576492 | 207872 | 1680 | 217.8 | 63956419 | 322560 | 287.4 | 0.4430 | 0.5344 | 0.6878 |
| WangSun2021_AsyncGraph_faithful_240 | 43 | 789.028 | episode 48 | 0 | 168 | 160 | 256 | 256 | 29879528 | 146944 | 1176 | 154.3 | 53366463 | 261632 | 155.2 | 0.4546 | 0.5646 | 0.6359 |
| WangSun2021_AsyncGraph_faithful_240 | 44 | 791.511 | episode 48 | 0 | 168 | 160 | 256 | 256 | 29470255 | 146944 | 1176 | 151.3 | 52043581 | 261632 | 152.1 | 0.4338 | 0.5051 | 0.5698 |
| WangSun2021_AsyncGraph_welfare_72 | 42 | 903.437 | episode 72 | 0 | 72 | 96 | 256 | 0 | 17785736 | 75264 | 504 | 176.1 | 46568911 | 189952 | 287.4 | 0.7982 | 1.3096 | 1.5623 |
| WangSun2021_AsyncGraph_welfare_72 | 43 | 793.376 | episode 48 | 0 | 72 | 96 | 256 | 0 | 16714627 | 75264 | 504 | 123.3 | 40468507 | 189952 | 235.7 | 0.7513 | 1.2547 | 1.4876 |
| WangSun2021_AsyncGraph_welfare_72 | 44 | 792.365 | episode 24 | 0 | 72 | 96 | 256 | 0 | 15625377 | 75264 | 504 | 121.2 | 37915897 | 189952 | 240.9 | 0.7474 | 1.2722 | 1.4478 |
| WangSun2021_AsyncGraph_welfare_240 | 42 | 785.507 | episode 120 | 0 | 216 | 192 | 256 | 0 | 40361204 | 182784 | 1512 | 500.4 | 63947194 | 301056 | 633.2 | 0.7341 | 1.2859 | 1.6096 |
| WangSun2021_AsyncGraph_welfare_240 | 43 | 790.855 | episode 168 | 0 | 240 | 224 | 256 | 0 | 44977346 | 207872 | 1680 | 282.4 | 68448259 | 322560 | 396.9 | 0.6539 | 1.2175 | 1.4098 |
| WangSun2021_AsyncGraph_welfare_240 | 44 | 788.491 | episode 240 | 0 | 240 | 224 | 256 | 0 | 43096340 | 207872 | 1680 | 283.7 | 66237724 | 322560 | 405.3 | 0.6399 | 1.2538 | 1.5351 |
| Li2026_GraphMultiLine_faithful_72 | 42 | 815.426 | episode 48 | 0 | 72 | 96 | 256 | 0 | 16942868 | 75264 | 504 | 91.3 | 41514638 | 189952 | 169.3 | 0.5856 | 0.7060 | 0.8019 |
| Li2026_GraphMultiLine_faithful_72 | 43 | 811.604 | episode 48 | 0 | 72 | 96 | 256 | 0 | 16447010 | 75264 | 504 | 93.0 | 40690862 | 189952 | 174.3 | 0.5860 | 0.6950 | 0.9018 |
| Li2026_GraphMultiLine_faithful_72 | 44 | 793.632 | episode 24 | 0 | 72 | 96 | 256 | 0 | 16164933 | 75264 | 504 | 91.4 | 39494579 | 189952 | 170.5 | 0.5841 | 0.7082 | 0.8569 |
| Li2026_GraphMultiLine_faithful_240 | 42 | 814.467 | episode 216 | 0 | 240 | 224 | 256 | 0 | 46151011 | 207872 | 1680 | 260.4 | 71252170 | 322560 | 338.9 | 0.5781 | 0.6671 | 0.7205 |
| Li2026_GraphMultiLine_faithful_240 | 43 | 811.604 | episode 48 | 0 | 168 | 160 | 256 | 256 | 32210674 | 146944 | 1176 | 188.4 | 56454526 | 261632 | 189.4 | 0.5948 | 0.7112 | 0.8246 |
| Li2026_GraphMultiLine_faithful_240 | 44 | 793.632 | episode 24 | 0 | 168 | 160 | 256 | 256 | 31754020 | 146944 | 1176 | 184.9 | 55083666 | 261632 | 185.9 | 0.5955 | 0.6976 | 0.8005 |
| Li2026_GraphMultiLine_welfare_72 | 42 | 883.816 | episode 72 | 0 | 72 | 96 | 256 | 0 | 17500965 | 75264 | 504 | 205.3 | 45645105 | 189952 | 370.9 | 0.6146 | 0.9131 | 1.0379 |
| Li2026_GraphMultiLine_welfare_72 | 43 | 807.114 | episode 72 | 0 | 72 | 96 | 256 | 0 | 16791337 | 75264 | 504 | 212.1 | 41235005 | 189952 | 350.8 | 0.6098 | 1.0202 | 1.1203 |
| Li2026_GraphMultiLine_welfare_72 | 44 | 791.168 | episode 72 | 0 | 72 | 96 | 256 | 0 | 15506135 | 75264 | 504 | 216.1 | 38053577 | 189952 | 356.3 | 0.6071 | 0.8318 | 1.0006 |
| Li2026_GraphMultiLine_welfare_240 | 42 | 792.248 | episode 168 | 0 | 240 | 224 | 256 | 0 | 44805073 | 207872 | 1680 | 611.2 | 67155560 | 322560 | 746.6 | 0.6124 | 0.9530 | 1.0410 |
| Li2026_GraphMultiLine_welfare_240 | 43 | 790.996 | episode 240 | 0 | 240 | 224 | 256 | 0 | 45442784 | 207872 | 1680 | 604.2 | 69259154 | 322560 | 718.9 | 0.6175 | 0.8319 | 0.9584 |
| Li2026_GraphMultiLine_welfare_240 | 44 | 791.168 | episode 72 | 0 | 168 | 160 | 256 | 256 | 30386458 | 146944 | 1176 | 481.7 | 52933900 | 261632 | 482.8 | 0.6253 | 0.9815 | 1.0703 |

### 4. Native SUMO parity and Track 2 tests

The L1 intercept and the two seed-42 VAL_P3 winners ran on both stressed cells under `LIBSUMO_AS_TRACI=1` with `link_one`. The D4 choice covers IQL, CQL, Cal-QL, WSRL, RLPD, ensemble SAC and QR. The D3 choice covers all reward families and both caps.

| Arm | Version | Day | H | σ | Visits | Passengers | Visit diffs | Passenger diffs | ΔY_core | Exact |
|---|---|---|---|---|---|---|---|---|---|---|
| ArchA_intercept_L1 | SUMO 1.25.0 | 13001 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| ArchA_intercept_L1 | SUMO 1.25.0 | 13001 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |
| ArchA_intercept_L1 | SUMO 1.25.0 | 13002 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| ArchA_intercept_L1 | SUMO 1.25.0 | 13002 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |
| IQL_offline | SUMO 1.25.0 | 13001 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| IQL_offline | SUMO 1.25.0 | 13001 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |
| IQL_offline | SUMO 1.25.0 | 13002 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| IQL_offline | SUMO 1.25.0 | 13002 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |
| WangSun2021_AsyncGraph_welfare_240 | SUMO 1.25.0 | 13001 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| WangSun2021_AsyncGraph_welfare_240 | SUMO 1.25.0 | 13001 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |
| WangSun2021_AsyncGraph_welfare_240 | SUMO 1.25.0 | 13002 | 360 | 75 | 1400 | 5600 | 0 | 0 | 0.000000000 | True |
| WangSun2021_AsyncGraph_welfare_240 | SUMO 1.25.0 | 13002 | 600 | 120 | 840 | 3360 | 0 | 0 | 0.000000000 | True |

#### Verification counts

Maximum |ΔY_core| = 0.000000000. The recorded test command was `PYTHONPATH=. python -m pytest -q bus_h2o/phase3_rl/`.

| Check | Passed | Total | Failed | Visit diffs | Passenger diffs | Max abs ΔY_core |
|---|---|---|---|---|---|---|
| Native SUMO 1.25.0 | 12 | 12 | 0 | 0 | 0 | 0.000000000 |
| Track 2 pytest | 138 | 138 | 0 | — | — | — |
