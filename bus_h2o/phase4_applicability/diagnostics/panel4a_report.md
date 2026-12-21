# Panel 4A · Fresh development evidence

**Bridge mechanism PASS · BC seed mean PASS · 2/3 BC seeds pass both blocks.** On the 27 nominal cells, live MPC saves 3.039 [2.623, 3.456] core seconds per passenger and the corresponding BC gain is 2.729 [2.289, 3.168]. Overload has a separate original horizon and fixed recovery comparison.

Days 14001–14008 and 14009–14016 form two equal blocks. The 34,240 requested evaluations used 28,816 distinct manifest and controller pairs on 1,264 recipient manifests. This reused 5,424 evaluations. Another 1,792 matched-origin donor runs on 14901–14916 supplied same-policy, same-seed rival histories strictly before each decision. All runs use inline B=1, parking off, flexible share 0.7, κ=1 and link_one. P2-3E-01 and the 12 published RL hashes were verified before deployment.

Core and background costs are (2 × waiting + riding seconds) per entering passenger. **All** averages the combined cost per passenger within each day-cell with equal weights. **Pax all** divides total cost by total passengers. Denials count boarding events, R is the fraction completing and bus hours measure active service. Seeds 42, 43 and 44 are averaged inside each day-cell. Positive live gains mean restricted minus live cost. Other differences use the displayed order. Brackets give exploratory two-sided 95% Student-t intervals on paired whole-day differences, with 7 or 15 degrees of freedom.

[JSON with integer ledgers](panel4a_report.json) includes every block, seed, cell, controller and paired cost interval. Each ledger row follows protocol.fields. Overload appends the same columns at the extended horizon and the time to last boarding. W and V are total waiting and riding seconds. No sealed or retired traffic is used for evaluation.

## Benchmark bridge

The recurring reference uses H360 with σ45/75 and H600 with σ75/120 at ρ0.5/2 and p0.6/1. Stressed comprises H360/75 and H600/120 at ρ0.5 and p1. The other 14 cells are reported separately. Every broad comparison uses the same 256 day-cells.

| Slice | Controller | Core | Bg | All | Pax all |
| --- | --- | --- | --- | --- | --- |
| Block 1 | L0_MPC_p4 | 779.726 | 819.867 | 796.929 | 775.349 |
| Block 1 | L_MPC_p4 | 777.570 | 819.531 | 795.553 | 773.697 |
| Block 1 | BC_MPC_student_L0 | 779.916 | 819.564 | 796.908 | 775.218 |
| Block 1 | BC_MPC_student_L1 | 777.965 | 819.303 | 795.681 | 773.753 |
| Block 2 | L0_MPC_p4 | 773.825 | 813.395 | 790.783 | 770.060 |
| Block 2 | L_MPC_p4 | 771.988 | 813.212 | 789.655 | 768.775 |
| Block 2 | BC_MPC_student_L0 | 774.081 | 812.945 | 790.737 | 769.949 |
| Block 2 | BC_MPC_student_L1 | 772.157 | 812.922 | 789.628 | 768.713 |
| Pooled | L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 |
| Pooled | L_MPC_p4 | 774.779 | 816.371 | 792.604 | 771.236 |
| Pooled | BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 |
| Pooled | BC_MPC_student_L1 | 775.061 | 816.113 | 792.655 | 771.233 |
| stressed | L0_MPC_p4 | 717.781 | 745.222 | 729.542 | 706.688 |
| stressed | L_MPC_p4 | 711.644 | 745.294 | 726.065 | 702.973 |
| stressed | BC_MPC_student_L0 | 717.703 | 744.947 | 729.379 | 706.435 |
| stressed | BC_MPC_student_L1 | 711.997 | 744.982 | 726.133 | 702.864 |
| non_stressed | L0_MPC_p4 | 785.203 | 826.832 | 803.044 | 784.930 |
| non_stressed | L_MPC_p4 | 783.798 | 826.525 | 802.110 | 783.877 |
| non_stressed | BC_MPC_student_L0 | 785.469 | 826.441 | 803.029 | 784.833 |
| non_stressed | BC_MPC_student_L1 | 784.070 | 826.274 | 802.158 | 783.894 |

| Slice | Live pair | Core gain | All gain | Pax all gain |
| --- | --- | --- | --- | --- |
| Block 1 | L_MPC_p4 | 2.155 [1.241, 3.070] | 1.376 [0.957, 1.795] | 1.652 [1.062, 2.242] |
| Block 1 | BC_MPC_student_L1 | 1.951 [1.051, 2.851] | 1.227 [0.712, 1.742] | 1.465 [0.811, 2.119] |
| Block 1 | BC_drop_insupport_L1 | 1.268 [0.529, 2.006] | 0.743 [0.335, 1.151] | 0.900 [0.405, 1.394] |
| Block 2 | L_MPC_p4 | 1.837 [1.339, 2.336] | 1.128 [0.814, 1.443] | 1.285 [1.013, 1.557] |
| Block 2 | BC_MPC_student_L1 | 1.923 [1.241, 2.606] | 1.109 [0.622, 1.595] | 1.236 [0.816, 1.656] |
| Block 2 | BC_drop_insupport_L1 | 1.432 [0.997, 1.866] | 0.950 [0.627, 1.272] | 1.030 [0.742, 1.318] |
| Pooled | L_MPC_p4 | 1.996 [1.534, 2.458] | 1.252 [1.014, 1.490] | 1.469 [1.168, 1.769] |
| Pooled | BC_MPC_student_L1 | 1.937 [1.446, 2.429] | 1.168 [0.858, 1.478] | 1.350 [1.006, 1.694] |
| Pooled | BC_drop_insupport_L1 | 1.350 [0.974, 1.726] | 0.846 [0.613, 1.080] | 0.965 [0.713, 1.216] |
| stressed | L_MPC_p4 | 6.137 [4.583, 7.691] | 3.476 [2.363, 4.589] | 3.715 [2.561, 4.870] |
| stressed | BC_MPC_student_L1 | 5.706 [4.325, 7.087] | 3.246 [2.238, 4.253] | 3.571 [2.562, 4.579] |
| stressed | BC_drop_insupport_L1 | 4.400 [3.265, 5.534] | 2.262 [1.550, 2.974] | 2.481 [1.723, 3.239] |
| non_stressed | L_MPC_p4 | 1.405 [1.030, 1.779] | 0.934 [0.727, 1.142] | 1.052 [0.825, 1.280] |
| non_stressed | BC_MPC_student_L1 | 1.399 [0.965, 1.833] | 0.871 [0.588, 1.154] | 0.939 [0.653, 1.226] |
| non_stressed | BC_drop_insupport_L1 | 0.914 [0.619, 1.209] | 0.644 [0.445, 0.843] | 0.684 [0.490, 0.879] |

### Release checks

The mechanism requires positive broad MPC gain and a positive stressed shuffled minus live gap. BC requires positive broad gain, at most 1 s loss to live MPC, and improvement over both one-move arms. On the two stress cells the BC gain and the restricted MPC minus BC gain must each cover 80% of the MPC gain. Each cell must limit harm to 5 s and 0.10 completion percentage points in each cohort against restricted and live MPC, both one-move arms and own_skip6. These are point-estimate tests applied to each block.

| Days | MPC shuffled − live, stress | Mechanism | BC − MPC | BC mean | Seeds passing |
| --- | --- | --- | --- | --- | --- |
| Block 1 | 10.955 [6.943, 14.966] | PASS | 0.394 [-0.032, 0.820] | PASS | 2/3 |
| Block 2 | 9.390 [7.942, 10.838] | PASS | 0.170 [-0.074, 0.413] | PASS | 3/3 |
| Pooled | 10.172 [8.266, 12.078] | PASS | 0.282 [0.060, 0.504] | PASS | 3/3 |

| Days / seed | BC gain | Raw margin | Common margin | Failed BC criteria |
| --- | --- | --- | --- | --- |
| Block 1 / mean | 1.951 [1.051, 2.851] | 0.398 [-1.421, 2.217] | 0.401 [-1.271, 2.073] | none |
| Block 1 / 42 | 1.950 [0.918, 2.981] | 0.480 [-1.709, 2.669] | 0.609 [-1.284, 2.502] | none |
| Block 1 / 43 | 2.101 [1.196, 3.006] | 1.442 [-0.954, 3.838] | 0.790 [-1.027, 2.607] | none |
| Block 1 / 44 | 1.802 [0.973, 2.631] | -0.729 [-2.095, 0.638] | -0.196 [-1.825, 1.433] | raw, common |
| Block 2 / mean | 1.923 [1.241, 2.606] | 1.195 [0.305, 2.085] | 1.348 [0.816, 1.880] | none |
| Block 2 / 42 | 1.734 [0.978, 2.490] | 1.132 [0.030, 2.234] | 1.235 [0.734, 1.736] | none |
| Block 2 / 43 | 2.186 [1.403, 2.969] | 1.609 [0.434, 2.784] | 1.525 [0.981, 2.069] | none |
| Block 2 / 44 | 1.850 [1.232, 2.469] | 0.844 [-0.023, 1.711] | 1.284 [0.465, 2.103] | none |
| Pooled / mean | 1.937 [1.446, 2.429] | 0.796 [-0.112, 1.705] | 0.875 [0.067, 1.682] | none |
| Pooled / 42 | 1.842 [1.282, 2.402] | 0.806 [-0.276, 1.888] | 0.922 [0.052, 1.792] | none |
| Pooled / 43 | 2.144 [1.622, 2.665] | 1.525 [0.362, 2.688] | 1.157 [0.307, 2.008] | none |
| Pooled / 44 | 1.826 [1.376, 2.277] | 0.058 [-0.769, 0.885] | 0.544 [-0.348, 1.436] | none |

### Bridge continuity and comparator gaps

Across the two stressed cells ArchB minus live BC is -0.272 for core riders, 15.870 for background riders and 6.646 for all riders with equal cell weights. The two headways below show whether this reversal holds against live MPC.

| Slice | Difference | Core | All | Pax all |
| --- | --- | --- | --- | --- |
| bridge | ArchB_drop_L1 − L_MPC_p4 | 3.345 [2.571, 4.120] | 6.184 [5.332, 7.036] | 5.638 [4.761, 6.516] |
| bridge | ArchB_drop_L1 − BC_MPC_student_L1 | 3.063 [2.188, 3.938] | 6.134 [5.221, 7.046] | 5.641 [4.718, 6.565] |
| bridge | GBDT_MPC_student_L1 − L_MPC_p4 | 3.084 [2.437, 3.731] | 1.951 [1.365, 2.537] | 2.036 [1.488, 2.584] |
| bridge | GBDT_MPC_student_L1 − BC_MPC_student_L1 | 2.802 [2.284, 3.320] | 1.901 [1.324, 2.477] | 2.039 [1.526, 2.552] |
| bridge | L_MPC_s5fix − L_MPC_p4 | -0.001 [-0.006, 0.003] | 0.192 [0.168, 0.216] | 0.170 [0.150, 0.190] |
| bridge | L_MPC_p4_shuffled − L_MPC_p4 | 3.455 [2.881, 4.030] | 2.075 [1.731, 2.418] | 2.325 [1.965, 2.684] |
| bridge | BC_MPC_student_L1_shuffled − BC_MPC_student_L1 | 3.168 [2.646, 3.690] | 1.872 [1.571, 2.174] | 2.149 [1.832, 2.466] |
| stressed | ArchB_drop_L1 − L_MPC_p4 | 0.081 [-1.886, 2.048] | 6.714 [4.617, 8.811] | 6.116 [3.902, 8.330] |
| stressed | ArchB_drop_L1 − BC_MPC_student_L1 | -0.272 [-2.390, 1.847] | 6.646 [4.497, 8.796] | 6.225 [4.051, 8.399] |
| stressed | GBDT_MPC_student_L1 − L_MPC_p4 | 5.598 [3.729, 7.468] | 3.936 [2.173, 5.700] | 3.810 [2.343, 5.277] |
| stressed | GBDT_MPC_student_L1 − BC_MPC_student_L1 | 5.245 [3.815, 6.676] | 3.869 [2.381, 5.356] | 3.919 [2.710, 5.127] |
| stressed | L_MPC_s5fix − L_MPC_p4 | 0.004 [-0.004, 0.011] | 0.365 [0.311, 0.419] | 0.330 [0.286, 0.374] |
| stressed | L_MPC_p4_shuffled − L_MPC_p4 | 10.172 [8.266, 12.078] | 6.125 [4.978, 7.273] | 6.690 [5.436, 7.945] |
| stressed | BC_MPC_student_L1_shuffled − BC_MPC_student_L1 | 9.326 [7.887, 10.764] | 5.561 [4.688, 6.433] | 6.252 [5.316, 7.188] |
| non_stressed | ArchB_drop_L1 − L_MPC_p4 | 3.812 [3.129, 4.495] | 6.108 [5.379, 6.838] | 5.550 [4.847, 6.253] |
| non_stressed | ArchB_drop_L1 − BC_MPC_student_L1 | 3.540 [2.796, 4.284] | 6.060 [5.289, 6.832] | 5.533 [4.793, 6.273] |
| non_stressed | GBDT_MPC_student_L1 − L_MPC_p4 | 2.725 [2.173, 3.277] | 1.667 [1.174, 2.160] | 1.708 [1.261, 2.155] |
| non_stressed | GBDT_MPC_student_L1 − BC_MPC_student_L1 | 2.453 [2.020, 2.886] | 1.619 [1.107, 2.132] | 1.691 [1.252, 2.130] |
| non_stressed | L_MPC_s5fix − L_MPC_p4 | -0.002 [-0.007, 0.003] | 0.167 [0.146, 0.187] | 0.140 [0.124, 0.156] |
| non_stressed | L_MPC_p4_shuffled − L_MPC_p4 | 2.496 [2.032, 2.960] | 1.496 [1.231, 1.761] | 1.516 [1.266, 1.767] |
| non_stressed | BC_MPC_student_L1_shuffled − BC_MPC_student_L1 | 2.289 [1.845, 2.732] | 1.345 [1.096, 1.594] | 1.389 [1.144, 1.634] |
| stressed/H360 | ArchB_drop_L1 − L_MPC_p4 | -2.943 [-5.812, -0.075] | 4.321 [1.688, 6.954] | 4.321 [1.688, 6.954] |
| stressed/H360 | ArchB_drop_L1 − BC_MPC_student_L1 | -2.518 [-5.003, -0.034] | 4.961 [2.621, 7.300] | 4.961 [2.621, 7.300] |
| stressed/H360 | GBDT_MPC_student_L1 − L_MPC_p4 | 5.330 [3.705, 6.955] | 3.430 [2.338, 4.522] | 3.430 [2.338, 4.522] |
| stressed/H360 | GBDT_MPC_student_L1 − BC_MPC_student_L1 | 5.755 [4.585, 6.926] | 4.069 [3.296, 4.843] | 4.069 [3.296, 4.843] |
| stressed/H360 | L_MPC_s5fix − L_MPC_p4 | 0.007 [-0.008, 0.023] | 0.223 [0.190, 0.256] | 0.223 [0.190, 0.256] |
| stressed/H360 | L_MPC_p4_shuffled − L_MPC_p4 | 13.695 [10.913, 16.477] | 8.385 [6.657, 10.113] | 8.385 [6.657, 10.113] |
| stressed/H360 | BC_MPC_student_L1_shuffled − BC_MPC_student_L1 | 13.596 [11.588, 15.604] | 8.327 [7.034, 9.621] | 8.327 [7.034, 9.621] |
| stressed/H600 | ArchB_drop_L1 − L_MPC_p4 | 3.106 [1.755, 4.457] | 9.107 [7.308, 10.906] | 9.107 [7.308, 10.906] |
| stressed/H600 | ArchB_drop_L1 − BC_MPC_student_L1 | 1.975 [-0.065, 4.014] | 8.332 [6.114, 10.550] | 8.332 [6.114, 10.550] |
| stressed/H600 | GBDT_MPC_student_L1 − L_MPC_p4 | 5.866 [2.039, 9.694] | 4.443 [1.260, 7.626] | 4.443 [1.260, 7.626] |
| stressed/H600 | GBDT_MPC_student_L1 − BC_MPC_student_L1 | 4.736 [1.549, 7.922] | 3.668 [0.921, 6.414] | 3.668 [0.921, 6.414] |
| stressed/H600 | L_MPC_s5fix − L_MPC_p4 | 0.000 [0.000, 0.000] | 0.508 [0.407, 0.608] | 0.508 [0.407, 0.608] |
| stressed/H600 | L_MPC_p4_shuffled − L_MPC_p4 | 6.649 [4.509, 8.790] | 3.865 [2.701, 5.029] | 3.865 [2.701, 5.029] |
| stressed/H600 | BC_MPC_student_L1_shuffled − BC_MPC_student_L1 | 5.055 [3.170, 6.940] | 2.794 [1.765, 3.822] | 2.794 [1.765, 3.822] |

| Controller | Core | Bg | All | Pax all | Den C | Den B | R C | R B | Bus h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero | 791.089 | 819.501 | 803.266 | 782.154 | 23.793 | 19.160 | 1.00000 | 0.98615 | 24.238 |
| own_skip6 | 791.085 | 827.207 | 806.566 | 783.559 | 6.227 | 18.402 | 1.00000 | 0.98621 | 25.350 |
| L0_MPC_p4 | 776.775 | 816.631 | 793.856 | 772.704 | 9.770 | 18.414 | 1.00000 | 0.98616 | 24.720 |
| L_MPC_p4 | 774.779 | 816.371 | 792.604 | 771.236 | 7.379 | 18.418 | 1.00000 | 0.98617 | 24.712 |
| one_move_MPC_p4 | 776.642 | 818.459 | 794.563 | 772.983 | 6.711 | 18.520 | 1.00000 | 0.98617 | 24.742 |
| one_move_MPC_p8 | 776.673 | 818.615 | 794.648 | 773.008 | 5.926 | 18.449 | 1.00000 | 0.98617 | 24.782 |
| Laskaris_2018_merge | 783.225 | 818.034 | 798.143 | 776.491 | 11.426 | 17.605 | 1.00000 | 0.98615 | 24.471 |
| BC_MPC_student_L0 | 776.998 | 816.255 | 793.822 | 772.583 | 9.572 | 18.286 | 1.00000 | 0.98616 | 24.715 |
| BC_MPC_student_L1 | 775.061 | 816.113 | 792.655 | 771.233 | 7.370 | 18.069 | 1.00000 | 0.98617 | 24.706 |
| BC_drop_insupport_L0 | 777.224 | 816.406 | 794.016 | 772.738 | 9.783 | 18.062 | 1.00000 | 0.98619 | 24.651 |
| BC_drop_insupport_L1 | 775.875 | 816.231 | 793.170 | 771.774 | 8.620 | 18.007 | 1.00000 | 0.98617 | 24.643 |
| ArchB_drop_L1 | 778.124 | 826.340 | 798.788 | 776.874 | 3.806 | 20.665 | 1.00000 | 0.98621 | 25.237 |
| L_MPC_s5fix | 774.778 | 816.820 | 792.796 | 771.406 | 7.383 | 18.418 | 1.00000 | 0.98617 | 24.725 |
| GBDT_MPC_student_L1 | 777.863 | 816.811 | 794.555 | 773.272 | 10.566 | 18.426 | 1.00000 | 0.98615 | 24.589 |
| L_MPC_p4_shuffled | 778.234 | 816.606 | 794.679 | 773.561 | 10.492 | 18.535 | 1.00000 | 0.98617 | 24.731 |
| BC_MPC_student_L1_shuffled | 778.229 | 816.257 | 794.527 | 773.382 | 10.500 | 18.286 | 1.00000 | 0.98617 | 24.718 |

## Nominal applicability · 27 cells

The registered sequence starts with eight corners and the H360, ρ2, p1 center (A1). A2 adds the 18 remaining cube cells. A3 adds nine p1.15 cells. All use σ/H = 0.20. The four A1 and five A2 overload cells appear only in the overload section.

### Pooled nominal outcomes

| Controller | Core | Bg | All | Pax all | Den C | Den B | R C | R B | Bus h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero | 780.787 | 805.400 | 791.336 | 728.011 | 190.789 | 272.940 | 1.00000 | 0.98842 | 37.663 |
| own_skip6 | 784.009 | 812.133 | 796.062 | 729.785 | 100.694 | 268.271 | 1.00000 | 0.98844 | 38.868 |
| L0_MPC_p4 | 769.355 | 803.384 | 783.939 | 720.833 | 131.458 | 266.074 | 1.00000 | 0.98842 | 37.966 |
| L_MPC_p4 | 766.315 | 802.953 | 782.017 | 718.364 | 116.692 | 265.734 | 1.00000 | 0.98843 | 37.896 |
| one_move_MPC_p4 | 766.910 | 803.867 | 782.748 | 718.749 | 113.352 | 265.796 | 1.00000 | 0.98843 | 37.939 |
| one_move_MPC_p8 | 766.687 | 803.914 | 782.641 | 718.539 | 108.069 | 265.377 | 1.00000 | 0.98843 | 37.981 |
| Laskaris_2018_merge | 771.598 | 803.832 | 785.413 | 721.381 | 131.567 | 265.025 | 1.00000 | 0.98842 | 37.772 |
| BC_MPC_student_L0 | 769.354 | 803.495 | 783.986 | 720.827 | 129.482 | 266.943 | 1.00000 | 0.98842 | 38.006 |
| BC_MPC_student_L1 | 766.625 | 803.496 | 782.427 | 718.915 | 117.032 | 268.266 | 1.00000 | 0.98843 | 37.968 |
| BC_drop_insupport_L0 | 769.628 | 803.433 | 784.116 | 721.096 | 136.050 | 267.483 | 1.00000 | 0.98843 | 37.927 |
| BC_drop_insupport_L1 | 767.646 | 803.379 | 782.960 | 719.657 | 125.633 | 267.680 | 1.00000 | 0.98842 | 37.896 |
| ArchB_drop_L1 | 769.400 | 810.179 | 786.877 | 722.837 | 108.943 | 274.283 | 1.00000 | 0.98845 | 38.408 |

### Live gains by pressure

Each row compares identical day-cells. The third pair uses the two masks of the replicated Phase 4 dropout student.

| p | Live arm | Core gain | All gain | Pax all gain |
| --- | --- | --- | --- | --- |
| 0.6 | L_MPC_p4 | 2.086 [1.674, 2.497] | 1.702 [1.452, 1.953] | 2.163 [1.904, 2.423] |
| 0.6 | BC_MPC_student_L1 | 1.942 [1.479, 2.404] | 1.589 [1.213, 1.964] | 1.894 [1.413, 2.375] |
| 0.6 | BC_drop_insupport_L1 | 1.538 [1.154, 1.922] | 1.195 [0.906, 1.484] | 1.475 [1.100, 1.849] |
| 1 | L_MPC_p4 | 3.581 [3.130, 4.032] | 2.052 [1.776, 2.329] | 2.585 [2.298, 2.871] |
| 1 | BC_MPC_student_L1 | 3.454 [3.009, 3.899] | 1.837 [1.555, 2.119] | 2.351 [1.997, 2.705] |
| 1 | BC_drop_insupport_L1 | 2.483 [2.148, 2.817] | 1.379 [1.176, 1.582] | 1.739 [1.481, 1.997] |
| 1.15 | L_MPC_p4 | 3.452 [2.821, 4.082] | 2.009 [1.645, 2.373] | 2.526 [2.115, 2.938] |
| 1.15 | BC_MPC_student_L1 | 2.790 [2.190, 3.391] | 1.250 [0.917, 1.584] | 1.540 [1.154, 1.927] |
| 1.15 | BC_drop_insupport_L1 | 1.925 [1.392, 2.459] | 0.893 [0.613, 1.173] | 1.160 [0.853, 1.467] |
| Nominal | L_MPC_p4 | 3.039 [2.623, 3.456] | 1.921 [1.669, 2.173] | 2.468 [2.164, 2.772] |
| Nominal | BC_MPC_student_L1 | 2.729 [2.289, 3.168] | 1.559 [1.291, 1.827] | 1.912 [1.589, 2.236] |
| Nominal | BC_drop_insupport_L1 | 1.982 [1.628, 2.336] | 1.156 [0.951, 1.360] | 1.439 [1.182, 1.696] |

### Headway and demand composition

Each marginal averages nine nominal cells. ρ is the through-to-local demand ratio. The last column compares live BC with live MPC on the primary all-passenger measure.

| Slice | MPC gain C | MPC gain All | BC gain C | BC gain All | BC − MPC All |
| --- | --- | --- | --- | --- | --- |
| H180 | 4.856 [4.339, 5.373] | 3.270 [2.901, 3.639] | 4.136 [3.470, 4.802] | 2.510 [2.031, 2.990] | 0.950 [0.643, 1.257] |
| H360 | 2.614 [1.922, 3.306] | 1.732 [1.364, 2.100] | 2.422 [1.822, 3.021] | 1.556 [1.233, 1.879] | 0.126 [0.007, 0.244] |
| H600 | 1.648 [1.131, 2.165] | 0.761 [0.436, 1.087] | 1.628 [1.214, 2.043] | 0.610 [0.301, 0.920] | 0.153 [-0.069, 0.374] |
| rho0.5 | 6.434 [5.361, 7.507] | 4.105 [3.452, 4.758] | 5.596 [4.657, 6.536] | 3.240 [2.626, 3.853] | 0.534 [0.217, 0.851] |
| rho2 | 2.534 [2.048, 3.020] | 1.554 [1.237, 1.872] | 2.279 [1.766, 2.791] | 1.238 [0.910, 1.567] | 0.305 [0.152, 0.457] |
| rho5 | 0.150 [0.091, 0.209] | 0.104 [0.043, 0.166] | 0.311 [0.147, 0.475] | 0.199 [0.106, 0.291] | 0.390 [0.303, 0.477] |

### Sign counts by pressure

Each entry counts positive / zero / negative paired point estimates over nine cells. A negative BC − MPC difference favors BC.

| p | MPC gain C | MPC gain All | BC gain C | BC gain All | BC − MPC C | BC − MPC All |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 8 / 0 / 1 | 8 / 0 / 1 | 8 / 0 / 1 | 9 / 0 / 0 | 9 / 0 / 0 | 7 / 0 / 2 |
| 1.0 | 9 / 0 / 0 | 8 / 0 / 1 | 9 / 0 / 0 | 8 / 0 / 1 | 6 / 0 / 3 | 7 / 0 / 2 |
| 1.15 | 9 / 0 / 0 | 7 / 0 / 2 | 8 / 0 / 1 | 6 / 0 / 3 | 6 / 0 / 3 | 8 / 0 / 1 |

### Cell map

The first two costs are live MPC. Core gains include paired intervals. All gains and the final three columns are point estimates. The one-move and merge gaps use core cost.

#### p = 0.6

| Stage | H | ρ | Core | All | MPC gain C | All | BC gain C | All | BC − MPC C | p8 − MPC | Merge − MPC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 180 | 0.5 | 430.464 | 446.133 | 4.829 [3.627, 6.030] | 3.952 | 4.879 [3.100, 6.658] | 4.141 | 1.959 | 3.507 | 6.458 |
| A2 | 180 | 2.0 | 582.426 | 588.523 | 4.757 [4.013, 5.501] | 4.091 | 3.286 [2.576, 3.995] | 2.548 | 0.826 | 0.810 | 2.445 |
| A1 | 180 | 5.0 | 649.648 | 655.220 | 0.321 [0.224, 0.419] | 0.460 | -0.113 [-0.367, 0.142] | 0.278 | 1.418 | 0.032 | 0.505 |
| A2 | 360 | 0.5 | 573.546 | 587.543 | 3.408 [2.189, 4.628] | 3.210 | 2.906 [1.642, 4.170] | 2.883 | 0.431 | 2.917 | 10.404 |
| A2 | 360 | 2.0 | 745.746 | 757.739 | 2.678 [1.688, 3.667] | 2.241 | 2.515 [1.439, 3.591] | 1.961 | 0.128 | 1.140 | 4.540 |
| A2 | 360 | 5.0 | 822.848 | 837.404 | 0.120 [-0.034, 0.275] | 0.221 | 0.048 [-0.207, 0.304] | 0.456 | 0.453 | 0.044 | 0.474 |
| A1 | 600 | 0.5 | 765.739 | 780.643 | 2.119 [0.194, 4.044] | 0.950 | 2.053 [0.610, 3.496] | 0.997 | 0.348 | 4.820 | 14.096 |
| A2 | 600 | 2.0 | 968.903 | 990.861 | 0.574 [-0.501, 1.648] | 0.263 | 1.294 [0.403, 2.185] | 0.698 | 0.487 | 0.542 | 4.662 |
| A1 | 600 | 5.0 | 1060.621 | 1085.013 | -0.036 [-0.194, 0.122] | -0.068 | 0.607 [0.166, 1.049] | 0.336 | 0.028 | 0.103 | 0.685 |

#### p = 1

| Stage | H | ρ | Core | All | MPC gain C | All | BC gain C | All | BC − MPC C | p8 − MPC | Merge − MPC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2 | 180 | 0.5 | 482.519 | 512.020 | 12.708 [11.584, 13.831] | 8.033 | 11.863 [10.476, 13.249] | 6.875 | -0.585 | -3.395 | 6.994 |
| A2 | 180 | 2.0 | 618.084 | 627.002 | 4.269 [3.349, 5.189] | 2.357 | 4.309 [3.322, 5.296] | 2.383 | 0.559 | -0.776 | 3.031 |
| A2 | 180 | 5.0 | 678.666 | 684.609 | 0.221 [0.061, 0.381] | 0.135 | 0.505 [0.287, 0.723] | 0.294 | 0.024 | -0.121 | 0.164 |
| A2 | 360 | 0.5 | 614.652 | 632.636 | 7.068 [5.254, 8.882] | 4.112 | 6.745 [5.194, 8.297] | 3.963 | -0.185 | -0.437 | 12.288 |
| A1 | 360 | 2.0 | 782.338 | 792.074 | 1.893 [1.087, 2.698] | 1.036 | 2.059 [1.265, 2.854] | 1.152 | -0.189 | -0.250 | 2.213 |
| A2 | 360 | 5.0 | 851.795 | 863.717 | 0.045 [-0.160, 0.250] | 0.090 | 0.189 [-0.113, 0.490] | 0.137 | 0.329 | 0.003 | 0.159 |
| A2 | 600 | 0.5 | 806.926 | 818.436 | 4.751 [3.071, 6.432] | 2.519 | 4.060 [2.559, 5.562] | 1.946 | 1.131 | 3.730 | 16.563 |
| A2 | 600 | 2.0 | 998.899 | 1015.156 | 1.217 [0.462, 1.972] | 0.255 | 0.800 [-0.214, 1.814] | -0.346 | 0.580 | 1.096 | 5.319 |
| A2 | 600 | 5.0 | 1088.146 | 1109.249 | 0.053 [-0.146, 0.253] | -0.066 | 0.558 [-0.221, 1.337] | 0.132 | 0.082 | 0.138 | 0.112 |

#### p = 1.15

| Stage | H | ρ | Core | All | MPC gain C | All | BC gain C | All | BC − MPC C | p8 − MPC | Merge − MPC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | 180 | 0.5 | 543.285 | 578.206 | 10.758 [8.330, 13.185] | 7.078 | 6.896 [4.842, 8.950] | 3.011 | 0.128 | -1.649 | 5.748 |
| A3 | 180 | 2.0 | 635.651 | 655.836 | 5.359 [4.376, 6.343] | 3.089 | 4.741 [4.006, 5.477] | 2.656 | 0.708 | -1.206 | 4.487 |
| A3 | 180 | 5.0 | 692.949 | 704.641 | 0.481 [0.307, 0.655] | 0.236 | 0.859 [0.510, 1.208] | 0.408 | 0.112 | -0.328 | 0.643 |
| A3 | 360 | 0.5 | 650.161 | 678.016 | 6.870 [3.802, 9.939] | 3.939 | 6.153 [3.910, 8.396] | 3.168 | -0.250 | -0.178 | 14.225 |
| A3 | 360 | 2.0 | 801.666 | 812.410 | 1.341 [0.361, 2.321] | 0.659 | 0.995 [-0.118, 2.109] | 0.366 | 0.517 | -0.453 | 4.656 |
| A3 | 360 | 5.0 | 865.792 | 876.750 | 0.105 [-0.062, 0.272] | 0.081 | 0.183 [-0.138, 0.504] | -0.086 | 0.043 | 0.011 | 0.572 |
| A3 | 600 | 0.5 | 850.045 | 863.827 | 5.393 [2.648, 8.139] | 3.150 | 4.812 [3.117, 6.507] | 2.171 | -0.964 | -1.601 | 16.561 |
| A3 | 600 | 2.0 | 1027.914 | 1039.290 | 0.717 [-0.802, 2.237] | -0.001 | 0.508 [-0.389, 1.404] | -0.274 | 0.273 | 1.462 | 4.453 |
| A3 | 600 | 5.0 | 1101.087 | 1121.514 | 0.039 [-0.087, 0.166] | -0.151 | -0.036 [-0.783, 0.712] | -0.168 | -0.035 | 0.078 | 0.184 |

### Shoulder service at 46 riders per bus

Live MPC sees at least one core denial on 100.0% of the 144 shoulder day-cells. The largest mean is 1460.500 events at H180, ρ0.5. At least one rider experiences repeated denials in 94.4% of these day-cells. Mean unfinished core demand is 0.000 riders.

The table separates denial events, riders denied at least twice, unfinished passengers and simulated bus approach delay. Repeated denials indicate queues persisting across eligible departures. Approach delay includes berth clearance and merge yielding. It cannot by itself establish physical spillback to an upstream junction.

| H | ρ | Arm | Den C | Den B | Repeat riders | Unserved C | Unserved B | Delay bus s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 0.5 | L_MPC_p4 | 1460.500 | 2940.062 | 805.875 | 0.000 | 12.125 | 5798.250 |
| 180 | 0.5 | BC_MPC_student_L1 | 1491.688 | 2981.167 | 822.771 | 0.000 | 12.125 | 5896.083 |
| 180 | 2.0 | L_MPC_p4 | 403.875 | 1219.062 | 309.062 | 0.000 | 17.312 | 846.875 |
| 180 | 2.0 | BC_MPC_student_L1 | 418.188 | 1224.250 | 314.104 | 0.000 | 17.312 | 913.458 |
| 180 | 5.0 | L_MPC_p4 | 268.062 | 603.250 | 167.625 | 0.000 | 19.062 | 547.562 |
| 180 | 5.0 | BC_MPC_student_L1 | 253.688 | 602.688 | 164.354 | 0.000 | 19.062 | 479.479 |
| 360 | 0.5 | L_MPC_p4 | 283.188 | 458.625 | 165.438 | 0.000 | 18.188 | 102.438 |
| 360 | 0.5 | BC_MPC_student_L1 | 284.958 | 463.667 | 166.229 | 0.000 | 18.188 | 91.833 |
| 360 | 2.0 | L_MPC_p4 | 139.812 | 93.188 | 34.312 | 0.000 | 29.188 | 151.875 |
| 360 | 2.0 | BC_MPC_student_L1 | 144.354 | 93.792 | 35.188 | 0.000 | 29.188 | 166.854 |
| 360 | 5.0 | L_MPC_p4 | 73.250 | 34.562 | 13.250 | 0.000 | 33.250 | 92.625 |
| 360 | 5.0 | BC_MPC_student_L1 | 72.562 | 35.875 | 13.479 | 0.000 | 33.250 | 91.667 |
| 600 | 0.5 | L_MPC_p4 | 135.875 | 95.125 | 21.438 | 0.000 | 22.000 | 8.625 |
| 600 | 0.5 | BC_MPC_student_L1 | 135.333 | 97.229 | 21.104 | 0.000 | 22.021 | 8.250 |
| 600 | 2.0 | L_MPC_p4 | 71.438 | 13.812 | 5.188 | 0.000 | 36.250 | 34.250 |
| 600 | 2.0 | BC_MPC_student_L1 | 73.750 | 14.917 | 5.750 | 0.000 | 36.250 | 39.562 |
| 600 | 5.0 | L_MPC_p4 | 29.500 | 9.500 | 2.188 | 0.000 | 42.188 | 13.500 |
| 600 | 5.0 | BC_MPC_student_L1 | 29.083 | 9.625 | 2.167 | 0.000 | 42.188 | 14.688 |

## Structural overload · p = 1.4 only

### Original horizon at 14,400 s

Demand is 56 riders per 50-seat bus. The following accrued costs include waiting through the horizon. Queue area is the integral of the waiting population in passenger-seconds.

| Controller | Core | Bg | All | Pax all | Den C | Den B | R C | R B | Bus h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero | 2978.803 | 2152.719 | 2624.767 | 2604.108 | 38671.438 | 17253.104 | 0.90148 | 0.87900 | 40.847 |
| own_skip6 | 3005.509 | 2165.550 | 2645.527 | 2622.795 | 38910.660 | 17400.806 | 0.90153 | 0.87908 | 41.641 |
| L0_MPC_p4 | 2990.636 | 2167.511 | 2637.868 | 2622.748 | 38851.319 | 17396.979 | 0.90147 | 0.87900 | 41.747 |
| L_MPC_p4 | 2992.563 | 2169.587 | 2639.859 | 2623.856 | 38865.174 | 17415.826 | 0.90148 | 0.87900 | 41.785 |
| one_move_MPC_p4 | 2993.804 | 2170.800 | 2641.088 | 2624.851 | 38875.694 | 17424.646 | 0.90148 | 0.87900 | 41.813 |
| one_move_MPC_p8 | 2994.705 | 2170.818 | 2641.610 | 2625.085 | 38881.347 | 17430.611 | 0.90148 | 0.87900 | 41.812 |
| Laskaris_2018_merge | 2981.286 | 2157.761 | 2628.347 | 2606.831 | 38706.375 | 17317.250 | 0.90148 | 0.87900 | 40.923 |
| BC_MPC_student_L0 | 2982.737 | 2158.559 | 2629.518 | 2607.977 | 38733.421 | 17322.940 | 0.90149 | 0.87900 | 40.994 |
| BC_MPC_student_L1 | 2984.878 | 2161.619 | 2632.052 | 2609.928 | 38757.025 | 17355.898 | 0.90148 | 0.87900 | 41.056 |
| BC_drop_insupport_L0 | 2982.909 | 2158.978 | 2629.796 | 2608.031 | 38728.519 | 17321.706 | 0.90148 | 0.87900 | 40.988 |
| BC_drop_insupport_L1 | 2984.879 | 2161.025 | 2631.799 | 2609.512 | 38742.368 | 17346.023 | 0.90148 | 0.87900 | 41.040 |
| ArchB_drop_L1 | 2996.886 | 2170.840 | 2642.866 | 2618.807 | 38861.410 | 17424.442 | 0.90151 | 0.87905 | 41.398 |

| Controller | Unserved C | Unserved B | Queue area | Repeat riders |
| --- | --- | --- | --- | --- |
| zero | 532.708 | 480.514 | 10102859.799 | 1833.444 |
| own_skip6 | 532.521 | 480.319 | 10141140.528 | 1822.528 |
| L0_MPC_p4 | 532.722 | 480.493 | 10116420.812 | 1826.167 |
| L_MPC_p4 | 532.708 | 480.507 | 10119906.236 | 1825.556 |
| one_move_MPC_p4 | 532.708 | 480.507 | 10124266.139 | 1825.306 |
| one_move_MPC_p8 | 532.708 | 480.507 | 10126703.361 | 1825.361 |
| Laskaris_2018_merge | 532.708 | 480.514 | 10114768.896 | 1825.083 |
| BC_MPC_student_L0 | 532.662 | 480.505 | 10113570.468 | 1826.590 |
| BC_MPC_student_L1 | 532.683 | 480.509 | 10120488.204 | 1826.456 |
| BC_drop_insupport_L0 | 532.692 | 480.491 | 10114937.484 | 1826.951 |
| BC_drop_insupport_L1 | 532.685 | 480.493 | 10119660.498 | 1826.620 |
| ArchB_drop_L1 | 532.600 | 480.380 | 10145403.975 | 1825.921 |

### Common no-demand recovery

All 4,512 overload evaluations, including challenges, continue from the drained original state. Each of four lines adds 20 zero-hold departures at H180. The second carrier starts 90 s later. The common endpoint is 19,800 s. Clearance measures seconds after 14,400 until the last boarding. Any remaining queue censors this time.

Across individual evaluations, 4,512 cleared and 0 were censored. The largest final queue was 0 riders. Observed clearances ranged from 1036 to 2601 s. All tested controllers had the same clearance time in 108 of 144 overload day-cells.

| Arm | Clear s | Extra bus h | Final R C | Final R B | Queue | Core | Bg | All | Pax all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero | 1717.389 | 18.192 | 1.000 | 1.000 | 0.000 | 3175.786 | 2461.385 | 2869.615 | 2882.321 |
| own_skip6 | 1716.924 | 18.190 | 1.000 | 1.000 | 0.000 | 3202.344 | 2474.038 | 2890.213 | 2900.903 |
| L0_MPC_p4 | 1717.382 | 18.192 | 1.000 | 1.000 | 0.000 | 3187.621 | 2476.171 | 2882.714 | 2900.958 |
| L_MPC_p4 | 1717.389 | 18.192 | 1.000 | 1.000 | 0.000 | 3189.544 | 2478.250 | 2884.704 | 2902.067 |
| one_move_MPC_p4 | 1717.389 | 18.192 | 1.000 | 1.000 | 0.000 | 3190.784 | 2479.463 | 2885.932 | 2903.062 |
| one_move_MPC_p8 | 1717.389 | 18.192 | 1.000 | 1.000 | 0.000 | 3191.685 | 2479.480 | 2886.455 | 2903.296 |
| Laskaris_2018_merge | 1717.389 | 18.192 | 1.000 | 1.000 | 0.000 | 3178.269 | 2466.427 | 2873.194 | 2885.044 |
| BC_MPC_student_L0 | 1717.343 | 18.191 | 1.000 | 1.000 | 0.000 | 3179.691 | 2467.226 | 2874.349 | 2886.174 |
| BC_MPC_student_L1 | 1717.373 | 18.192 | 1.000 | 1.000 | 0.000 | 3181.846 | 2470.288 | 2876.893 | 2888.134 |
| BC_drop_insupport_L0 | 1717.359 | 18.192 | 1.000 | 1.000 | 0.000 | 3179.881 | 2467.633 | 2874.632 | 2886.234 |
| BC_drop_insupport_L1 | 1717.359 | 18.191 | 1.000 | 1.000 | 0.000 | 3181.846 | 2469.679 | 2876.632 | 2887.713 |
| ArchB_drop_L1 | 1717.150 | 18.191 | 1.000 | 1.000 | 0.000 | 3193.796 | 2479.411 | 2887.631 | 2896.966 |

Recovery costs include further waiting and riding after the original cutoff. Compare controllers within the same horizon. The paired gains below use restricted minus live cost.

| Live arm | Accrued core | Recovered core | Accrued all | Recovered all |
| --- | --- | --- | --- | --- |
| L_MPC_p4 | -1.927 [-2.439, -1.416] | -1.923 [-2.436, -1.410] | -1.991 [-2.243, -1.739] | -1.990 [-2.242, -1.737] |
| BC_MPC_student_L1 | -2.141 [-2.662, -1.620] | -2.156 [-2.672, -1.639] | -2.535 [-2.893, -2.177] | -2.544 [-2.899, -2.189] |
| BC_drop_insupport_L1 | -1.970 [-2.394, -1.545] | -1.966 [-2.394, -1.538] | -2.003 [-2.335, -1.671] | -2.000 [-2.335, -1.666] |

| Stage | H | ρ | MPC unserved C | B | Clear s | Final queue | MPC gain C | Recovered gain C | BC gain C | Recovered gain C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 180 | 0.5 | 770.500 | 909.500 | 2597.250 | 0.000 | 6.721 | 6.721 | 0.041 | 0.041 |
| A2 | 180 | 2.0 | 896.000 | 784.000 | 2593.000 | 0.000 | -2.244 | -2.244 | -0.216 | -0.216 |
| A1 | 180 | 5.0 | 1020.938 | 659.062 | 2580.688 | 0.000 | -0.071 | -0.071 | 0.405 | 0.405 |
| A2 | 360 | 0.5 | 371.250 | 468.750 | 1501.750 | 0.000 | -4.345 | -4.345 | -5.464 | -5.464 |
| A2 | 360 | 2.0 | 448.000 | 392.625 | 1492.438 | 0.000 | -3.170 | -3.203 | -1.327 | -1.360 |
| A2 | 360 | 5.0 | 505.062 | 344.375 | 1500.500 | 0.000 | 0.000 | 0.000 | -0.119 | -0.254 |
| A1 | 600 | 0.5 | 211.500 | 292.562 | 1054.375 | 0.000 | -12.127 | -12.054 | -12.300 | -12.228 |
| A2 | 600 | 2.0 | 268.000 | 245.938 | 1062.312 | 0.000 | -2.111 | -2.111 | -0.429 | -0.433 |
| A1 | 600 | 5.0 | 303.125 | 227.750 | 1074.188 | 0.000 | 0.000 | 0.000 | 0.141 | 0.110 |

## Selected challenges · frozen out-of-support generalization

The 14 cells are A1, all three ρ0.5 shoulders and the H360/72 and H600/120 stress anchors at ρ0.5, p1. These are frozen generalization checks. H180, ρ5, σ72 and pressure above 1 extend beyond the recurring reference support. ‘Ref’ marks exact reference cells and ‘Out’ marks all other triples with their registered noise. There is no retuning. Shuffled MPC and BC use their own live counterparts as references. Other rows use live MPC.

### Ten nominal anchors

| Controller | Core | All | Pax all | Δ core | Δ All |
| --- | --- | --- | --- | --- | --- |
| BC_MPC_student_L1 | 715.730 | 733.497 | 671.629 | 0.342 [0.193, 0.492] | 0.477 [0.283, 0.670] |
| ArchB_drop_L1 | 717.548 | 739.231 | 676.795 | 2.160 [1.044, 3.275] | 6.211 [5.081, 7.341] |
| GBDT_MPC_student_L1 | 720.562 | 737.030 | 676.259 | 5.174 [4.386, 5.963] | 4.010 [3.374, 4.646] |
| L_MPC_s5fix | 715.358 | 733.228 | 671.011 | -0.030 [-0.076, 0.017] | 0.208 [0.158, 0.257] |
| ArchB_drop_L0 | 718.867 | 739.770 | 677.657 | 3.480 [2.440, 4.519] | 6.750 [5.736, 7.763] |
| WSRL_hybrid | 731.294 | 743.707 | 680.800 | 15.906 [14.125, 17.688] | 10.687 [9.161, 12.213] |
| IQL_offline | 729.854 | 742.492 | 679.361 | 14.466 [12.568, 16.365] | 9.472 [7.915, 11.030] |
| WangSun2021_AsyncGraph_welfare_240 | 730.193 | 751.050 | 686.059 | 14.805 [12.825, 16.786] | 18.030 [16.778, 19.282] |
| Li2026_GraphMultiLine_welfare_240 | 736.740 | 752.416 | 688.644 | 21.352 [19.738, 22.966] | 19.395 [18.268, 20.522] |
| L_MPC_p4_shuffled | 723.281 | 737.833 | 677.137 | 7.894 [6.854, 8.933] | 4.813 [4.189, 5.437] |
| BC_MPC_student_L1_shuffled | 723.289 | 738.056 | 677.839 | 7.559 [6.582, 8.536] | 4.560 [3.955, 5.164] |

Core differences by anchor use live MPC as reference except for the final two columns, which show the ArchB live gain and the BC shuffle penalty.

| H | ρ | p | Support | Tree | s5fix | WSRL | IQL | WangSun | Li | MPC shuffle | ArchB gain | BC shuffle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 0.5 | 0.6 | Out | 7.325 | -0.298 | 16.430 | 13.992 | 15.040 | 25.020 | 12.179 | 3.407 | 11.144 |
| 180 | 5.0 | 0.6 | Out | 2.779 | 0.000 | 4.785 | 6.449 | 13.240 | 9.190 | 0.206 | 0.429 | 0.745 |
| 360 | 2.0 | 1.0 | Out | 3.122 | 0.000 | 5.157 | 6.421 | 6.366 | 5.723 | 2.279 | 1.465 | 2.194 |
| 600 | 0.5 | 0.6 | Ref | 4.909 | -0.019 | 19.432 | 17.080 | 18.249 | 23.962 | 5.676 | 2.250 | 4.423 |
| 600 | 5.0 | 0.6 | Out | -0.100 | 0.000 | 13.043 | 23.768 | 15.622 | 17.217 | -0.043 | -0.878 | 0.097 |
| 180 | 0.5 | 1.15 | Out | 12.534 | 0.031 | 13.786 | 11.352 | 10.485 | 20.563 | 18.349 | 2.330 | 19.846 |
| 360 | 0.5 | 1.0 | Out | 6.200 | -0.009 | 20.932 | 17.040 | 17.091 | 26.693 | 12.976 | 2.199 | 12.353 |
| 360 | 0.5 | 1.15 | Out | 6.337 | 0.000 | 20.500 | 15.871 | 16.410 | 28.499 | 14.341 | -0.206 | 14.655 |
| 600 | 0.5 | 1.0 | Ref | 5.866 | 0.000 | 22.325 | 17.658 | 18.675 | 28.291 | 6.649 | 0.650 | 5.055 |
| 600 | 0.5 | 1.15 | Out | 2.772 | 0.000 | 22.673 | 15.033 | 16.877 | 28.362 | 6.325 | 1.553 | 5.079 |

### Four overload anchors

| Controller | Core | All | Pax all | Δ core | Δ All |
| --- | --- | --- | --- | --- | --- |
| BC_MPC_student_L1 | 3084.791 | 2659.996 | 2623.709 | -12.510 [-13.551, -11.469] | -9.971 [-10.679, -9.263] |
| ArchB_drop_L1 | 3096.874 | 2671.530 | 2632.468 | -0.427 [-1.701, 0.847] | 1.564 [0.831, 2.296] |
| GBDT_MPC_student_L1 | 3083.897 | 2658.920 | 2623.843 | -13.403 [-14.483, -12.323] | -11.047 [-11.526, -10.567] |
| L_MPC_s5fix | 3091.280 | 2665.655 | 2634.895 | -6.021 [-6.337, -5.705] | -4.312 [-4.542, -4.082] |
| ArchB_drop_L0 | 3091.698 | 2665.472 | 2628.457 | -5.602 [-7.088, -4.117] | -4.495 [-5.630, -3.359] |
| WSRL_hybrid | 3083.179 | 2657.150 | 2621.665 | -14.122 [-14.861, -13.382] | -12.816 [-13.130, -12.503] |
| IQL_offline | 3086.200 | 2660.267 | 2623.611 | -11.100 [-12.009, -10.192] | -9.700 [-10.216, -9.183] |
| WangSun2021_AsyncGraph_welfare_240 | 3092.886 | 2669.778 | 2631.848 | -4.414 [-5.144, -3.684] | -0.189 [-0.829, 0.451] |
| Li2026_GraphMultiLine_welfare_240 | 3087.201 | 2662.918 | 2627.360 | -10.100 [-10.968, -9.232] | -7.048 [-7.623, -6.474] |
| L_MPC_p4_shuffled | 3099.965 | 2671.250 | 2643.318 | 2.665 [1.784, 3.546] | 1.284 [0.782, 1.785] |
| BC_MPC_student_L1_shuffled | 3087.183 | 2660.875 | 2624.957 | 2.393 [1.582, 3.203] | 0.879 [0.421, 1.337] |

Core differences by anchor use live MPC as reference except for the final two columns, which show the ArchB live gain and the BC shuffle penalty.

| H | ρ | p | Support | Tree | s5fix | WSRL | IQL | WangSun | Li | MPC shuffle | ArchB gain | BC shuffle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 0.5 | 1.4 | Out | -58.608 | -24.084 | -61.034 | -61.313 | -52.626 | -51.905 | 8.650 | -2.742 | 7.452 |
| 180 | 5.0 | 1.4 | Out | 3.024 | 0.000 | 2.517 | 3.493 | 8.883 | 5.597 | 0.051 | -0.120 | 0.030 |
| 600 | 0.5 | 1.4 | Out | 2.102 | 0.000 | -3.795 | 3.306 | 17.371 | 3.240 | 1.958 | -15.518 | 2.102 |
| 600 | 5.0 | 1.4 | Out | -0.131 | 0.000 | 5.826 | 10.114 | 8.714 | 2.669 | 0.000 | -2.320 | -0.014 |

| Controller | Clear s | Extra bus h | Final queue | Recovered core | Recovered all |
| --- | --- | --- | --- | --- | --- |
| GBDT_MPC_student_L1 | 1826.609 | 18.826 | 0.000 | 3277.373 | 2916.362 |
| L_MPC_s5fix | 1826.625 | 18.826 | 0.000 | 3284.792 | 2923.097 |
| ArchB_drop_L0 | 1826.010 | 18.824 | 0.000 | 3285.008 | 2922.701 |
| WSRL_hybrid | 1826.625 | 18.826 | 0.000 | 3276.692 | 2914.592 |
| IQL_offline | 1826.625 | 18.826 | 0.000 | 3279.715 | 2917.709 |
| WangSun2021_AsyncGraph_welfare_240 | 1826.615 | 18.827 | 0.000 | 3286.450 | 2927.222 |
| Li2026_GraphMultiLine_welfare_240 | 1826.573 | 18.826 | 0.000 | 3280.733 | 2920.345 |
| L_MPC_p4_shuffled | 1826.625 | 18.826 | 0.000 | 3293.478 | 2928.693 |
| BC_MPC_student_L1_shuffled | 1826.620 | 18.826 | 0.000 | 3280.698 | 2918.324 |

## Dimensionless noise ladder

Each row averages the four ρ × p cells at that headway. Dispersion is the population SD of the realized two-link delay divided by H. Bias is mean signed delay. Clipping counts rounded draws changed by a bound. Tie rate is the fraction of unordered core-launch pairs on the same day with equal realized residuals. Shared traffic draws count once.

| H | σ | SD/H | Clip % | Bias s | Tie % | MPC C | All | Gain C | BC C | All | Gain C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 0.0 | 0.00000 | 0.000 | 0.000 | 100.000 | 511.907 | 533.613 | 1.492 [1.200, 1.783] | 514.059 | 535.561 | 1.148 [0.116, 2.181] |
| 180 | 22.5 | 0.12335 | 0.000 | 0.311 | 2.469 | 519.584 | 538.205 | 3.064 [2.694, 3.434] | 520.909 | 539.652 | 2.941 [1.853, 4.030] |
| 180 | 36.0 | 0.19629 | 0.508 | 0.563 | 1.568 | 528.373 | 543.420 | 6.641 [5.998, 7.283] | 529.063 | 544.483 | 6.084 [5.100, 7.068] |
| 360 | 0.0 | 0.00000 | 0.000 | 0.000 | 100.000 | 657.260 | 679.642 | 0.600 [0.325, 0.876] | 657.221 | 679.492 | 0.484 [0.228, 0.740] |
| 360 | 45.0 | 0.12233 | 2.109 | 2.691 | 1.303 | 667.266 | 685.555 | 1.345 [0.869, 1.822] | 667.245 | 685.412 | 1.157 [0.680, 1.635] |
| 360 | 72.0 | 0.17918 | 11.484 | 6.750 | 1.810 | 679.070 | 692.498 | 3.762 [2.914, 4.610] | 679.117 | 692.403 | 3.556 [2.761, 4.352] |
| 600 | 0.0 | 0.00000 | 0.000 | 0.000 | 100.000 | 851.904 | 881.993 | 0.290 [0.008, 0.572] | 851.955 | 881.933 | 0.478 [0.208, 0.748] |
| 600 | 75.0 | 0.11172 | 10.547 | 7.865 | 1.889 | 866.324 | 890.308 | 0.515 [0.081, 0.950] | 866.874 | 890.538 | 0.738 [0.350, 1.126] |
| 600 | 120.0 | 0.15932 | 21.224 | 19.990 | 4.455 | 885.117 | 901.274 | 2.165 [1.331, 2.999] | 885.753 | 901.552 | 2.052 [1.375, 2.728] |

## Fixed 480 riders per hour per direction

The two lines share the hourly volume. It overrides pressure at 12, 24 and 40 riders per bus. The published prior remains 40 riders per bus for every controller. σ/H = 0.20.

| H | ρ | Riders/bus | MPC C | All | Gain C | BC C | All | Gain C | ArchB All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 0.5 | 12 | 402.653 | 413.250 | 4.193 [3.013, 5.372] | 405.385 | 416.126 | 3.611 [2.065, 5.157] | 416.645 |
| 180 | 2.0 | 12 | 557.386 | 563.792 | 7.252 [5.952, 8.552] | 560.651 | 567.182 | 7.916 [6.058, 9.774] | 569.865 |
| 360 | 0.5 | 24 | 573.546 | 587.543 | 3.408 [2.189, 4.628] | 573.977 | 587.702 | 2.906 [1.642, 4.170] | 593.223 |
| 360 | 2.0 | 24 | 745.746 | 757.739 | 2.678 [1.688, 3.667] | 745.874 | 757.826 | 2.515 [1.439, 3.591] | 762.567 |
| 600 | 0.5 | 40 | 806.926 | 818.436 | 4.751 [3.071, 6.432] | 808.056 | 819.211 | 4.060 [2.559, 5.562] | 827.543 |
| 600 | 2.0 | 40 | 998.899 | 1015.156 | 1.217 [0.462, 1.972] | 999.479 | 1015.598 | 0.800 [-0.214, 1.814] | 1021.214 |

## Asynchronous signals and feeder jitter

All timing cells use p1. The signal offsets are 17, 34 and 51 s. Each feeder batch shifts by a uniform integer in [−30, 30] s. Δ baseline is the paired change in core cost for the same live arm against its unperturbed day. The gain columns compare information sets.

| H/σ | ρ | Mode | MPC C | All | Gain C | Δ baseline | BC C | All | Gain C | Δ baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 360/75 | 0.5 | baseline | 616.363 | 633.695 | 7.522 | — | 615.938 | 633.056 | 7.352 | — |
| 360/75 | 0.5 | async_signals | 625.651 | 644.862 | 8.013 | 9.288 [8.147, 10.429] | 626.356 | 643.943 | 7.258 | 10.418 [9.786, 11.051] |
| 360/75 | 0.5 | feeder_jitter | 620.029 | 636.725 | 8.069 | 3.665 [2.427, 4.904] | 619.790 | 636.269 | 7.609 | 3.852 [2.650, 5.054] |
| 360/75 | 0.5 | both | 626.858 | 644.768 | 8.328 | 10.494 [8.709, 12.280] | 626.929 | 643.789 | 7.854 | 10.991 [9.512, 12.470] |
| 600/120 | 0.5 | baseline | 806.926 | 818.436 | 4.751 | — | 808.056 | 819.211 | 4.060 | — |
| 600/120 | 0.5 | async_signals | 815.791 | 828.260 | 6.008 | 8.865 [7.478, 10.252] | 817.327 | 828.712 | 4.997 | 9.271 [8.058, 10.484] |
| 600/120 | 0.5 | feeder_jitter | 813.394 | 824.163 | 5.117 | 6.469 [3.290, 9.648] | 813.478 | 824.331 | 5.360 | 5.422 [2.402, 8.441] |
| 600/120 | 0.5 | both | 818.602 | 830.351 | 6.294 | 11.677 [9.331, 14.022] | 819.903 | 830.918 | 5.472 | 11.846 [9.540, 14.153] |
| 360/75 | 2.0 | baseline | 783.682 | 792.874 | 2.382 | — | 783.758 | 792.758 | 2.026 | — |
| 360/75 | 2.0 | async_signals | 802.420 | 813.478 | 1.752 | 18.738 [17.669, 19.807] | 802.245 | 813.244 | 2.131 | 18.487 [17.372, 19.603] |
| 360/75 | 2.0 | feeder_jitter | 785.263 | 794.417 | 2.178 | 1.581 [1.018, 2.143] | 785.200 | 794.154 | 2.041 | 1.442 [0.941, 1.943] |
| 360/75 | 2.0 | both | 803.666 | 814.545 | 1.660 | 19.984 [18.819, 21.149] | 803.362 | 814.210 | 2.100 | 19.604 [18.323, 20.886] |
