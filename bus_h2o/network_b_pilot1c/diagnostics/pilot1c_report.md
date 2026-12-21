# Network B Pilot 1C falsification study

**Expansion decision — HOLD**

Base commit `f95b0521edd9371ec0a40f3f7854bf38a0ec80e9` with working-tree source hashes in the JSON. Torch 2.4.1 on CPU. SUMO 1.25.0. The primary forecast extrapolates the measured first approach link only. No closed development or sealed confirmation days entered this pilot.

The primary cost is 2W + V in seconds per core passenger. Positive differences favor the second policy. Each of the 16 recurring cells has weight 1/16 within a day. Intervals use two-sided Student t limits on whole-day paired means, with eight days overall and four days in each panel. Intervals describe traffic-day variation for each fixed training seed. All outcomes are developmental.

### Training choices

The behavior mixture and each matched teacher use the same 48 traffic tapes. The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic and uniform feasible commands. Each logged transition has both observation masks. All arms use the same integer menu except the historical own_line_h_H sensitivity, which retains stop 6. The merge and analytic rules use nearest feasible projection. The common MPC price minimizes mean training Y across the two planners.


| Penalty | Restricted Y | Live Y | Mean Y |
|---|---|---|---|
| 0.0 | 777.869950 | 776.498961 | 777.184455 |
| 0.25 | 777.805930 | 776.426997 | 777.116463 |
| 1.0 | 777.725847 | 776.343792 | 777.034820 |
| 4.0 | 777.435205 | 775.947212 | 776.691209 |

Shared price 4.0, individual prices 4.0 and 4.0. Search used 384 fast episodes in 22.40 s.

| Archive | Teacher | Teacher Y | Days | Decisions | Wall s | SHA-256 |
|---|---|---|---|---|---|---|
| offline | none | — | 48 | 21504 | 1.90 | eaa0ff48af7b4a6f7f39cc63aac02891c675746ebb1ed8fb82fe108ae8da0fa3 |
| teacher | L_MPC_matched | 775.947212 | 48 | 21504 | 4.82 | 3dcd94f745a500d3e3f8708be00b37df29ed6db7153f1c66dbcd516f4a5c0ead |
| teacher_L0 | L0_MPC_matched | 777.435205 | 48 | 21504 | 2.76 | bbab735d7d4ee0874d56db9a34ea203824f89f662ee0ec4c2b7051ea06abdbac |

BC_MPC_student is BC_MPC_student_L1, trained on L_MPC_matched decisions. BC_MPC_student_L0 uses the restricted mask and L0_MPC_matched labels. The two students use the same architecture. The teacher cost averages daily core passenger costs. RL uses only logged trajectories during fitting. All one-deviation forks occur after checkpoint selection.

Only the value branches receive the normalized clock, remaining core fraction and a published nominal load prior alongside the local state. The critic uses the same local information under both masks. The actor also receives the masked vehicle set. Mean calibration under greedy deployment is an empirical check. The mean head fits complete returns and the lower cost expectile (0.25) supplies offline continuation values for physical-time λ-returns with a 600 s decay horizon. The action head fits the λ-return minus the frozen mean, divided by the residual standard deviation for each cost. The reference difference starts at zero. Greedy decisions minimize core cost. The three other costs provide auxiliary targets.

Offline fitting uses 10,000 Adam updates at 0.0003 with batch size 256. RL refreshes frozen targets every 500 updates. The conservative penalty uses temperature 1 in advantage units and α in {0.01, 0.05} for offline fitting only. Online training adds four new days per batch with exploration falling from 10% to 2%. Each batch uses 150 AdamW updates at learning rate and weight decay 0.0001, with gradient norm clipped at 1 throughout RL fitting. New days use on-policy traces with frozen mean continuation and complete returns for the mean head. Earlier trajectories receive fresh one-step targets with mean continuation for the mean head and lower expectile continuation for the other heads. Warm starts carry no offline transitions into replay. Only days 11201–11208 select the regularizer and the best checkpoint, including the initial model. Dropout validation averages both masks.

## Training seed 42

### Decision scorecard

| Pair | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 48/48 exact, 0 fast violations, 7/7 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | PASS | A, B +0.191111, +0.254244 |
| RL | Numerical 80% retention | FAIL | Pooled, H360, H600 margins +0.254827, +3.198273, -2.688620 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 +3.998542 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -39.223771 |
| RL | Best low-compute rival | FAIL | BC_MPC_student minus RL1 -38.396348 |
| RL | Engineering margin | FAIL | RL1 loss +39.223771, p99 0.573177 vs 1.217512 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +38.396348 vs BC_MPC_student |
| RL | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 52.065039 s/pax vs one_move_MPC at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 50.596441 s/pax vs L0_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| RL | Start value | PASS | MAPE 3.3431% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 50.0000%, 118/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 48/48 + 8/8 exact, 0 fast violations, 7/7 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +6.367089, +6.391350 |
| BC | Numerical 80% retention | PASS | Pooled, H360, H600 margins +11.519911, +12.432414, +10.607409 |
| BC | Day-shuffle falsification | FAIL | Restricted minus shuffled BC1 +10.084316 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.827423 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +0.560688 |
| BC | Engineering margin | PASS | BC1 loss +0.827423, p99 0.607442 vs 1.217512 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -0.560688 vs one_move_MPC |
| BC | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.043403 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| BC | Core harm | PASS | 2.260221 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | FAIL | 5.374711 s/pax vs L_MPC_matched at (600, 'sigma_75', 0.5, 0.6), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | 84.441% | 121.634% | 9.157% | +37.32808 | +4.89684 | +29.43009 | +39.22377 |
| BC | 280.748% | 241.843% | 359.497% | +5.08827 | +0.25043 | +0.32656 | +0.82742 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The training pool had run for 398.30 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Updates | Wall s |
|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 862.60127 | 27.9326 | 10000 | 140.91 |
| RL0_hybrid | 0.05 | 827.28395 | 29.0929 | 10000 | 141.16 |
| RL1_hybrid | 0.01 | 820.92351 | 28.9971 | 10000 | 140.75 |
| RL1_hybrid | 0.05 | 826.13749 | 29.9306 | 10000 | 139.84 |
| RL1_hybrid_plain | 0.01 | 820.94528 | 35.7897 | 10000 | 138.16 |
| RL1_hybrid_plain | 0.05 | 820.98713 | 42.5778 | 10000 | 136.50 |
| RL_drop | 0.01 | 856.97427 | 29.9255 | 10000 | 148.70 |
| RL_drop | 0.05 | 838.72026 | 28.1137 | 10000 | 151.51 |
| BC_MPC_student | BC | 783.11939 | — | 10000 | 99.99 |
| BC_MPC_student_L0 | BC | 790.29969 | — | 10000 | 102.62 |


| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 827.28395 | 2 | 820.82828 | 24 | 10752 | 43 | 900 | 95.53 |
| RL1_hybrid | 0.01 | 820.92351 | 2 | 820.64392 | 24 | 10752 | 50 | 900 | 84.74 |
| RL1_hybrid_plain | 0.01 | 820.94528 | 2 | 820.64309 | 24 | 10752 | 59 | 900 | 82.67 |
| RL_drop | 0.05 | 838.72026 | 1 | 797.16979 | 24 | 10752 | 53 | 900 | 103.03 |
| RL1_scratch72 | none | 800.87422 | 3 | 800.54723 | 72 | 32256 | 61 | 2700 | 290.13 |
| RL1_online24 | none | 800.87422 | 6 | 799.26821 | 24 | 10752 | 61 | 900 | 91.71 |


| Frozen checkpoint | SHA-256 |
|---|---|
| RL0_hybrid | aca92f0bd418b63d9c26f49448e6b502a3207405ee927eb971fb315b34b7b4fb |
| RL1_hybrid | d6f119a0eb51654e470649801a9f3e71ee77c5adf3439026388a3cfe6aa28267 |
| RL1_hybrid_plain | be39e555c948328a11a06f6f6b5f5a14cb154b71a394c1d6bb3cbb71a45d4044 |
| RL_drop | a011ec7a0201942104caf8c043df7e55675a76a2cd4bb307899f9ab47c80cc06 |
| RL1_scratch72 | 5c956ad9f2ffab223267b238a5f346983077d56289fcf55ea38c7d9394ffa516 |
| RL1_online24 | 48637ab905afa14912661a2805dd1a508f60e891472cd03373359bb1b34d7700 |
| RL1_offline_only | f97c97429e7aef2f76efd7797c566d6de98228f1f36ff7fdcd13e904c0d49cbc |
| BC_MPC_student | f6648f365db238b20de1d71a63a0eae27b4ee97ba58f4f7af5868bd06dd9dba8 |
| BC_MPC_student_L0 | f5a9f1f2fb795c880985b6e0eff4088b9589ebf47d3819ce7ff7f9dc26a16d11 |

### Paired differences in seconds per passenger


| Contrast | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +0.2227 [-0.3245, +0.7698] | +0.1911 [-1.1459, +1.5281] | +0.2542 [-0.6037, +1.1122] | +4.8456 [+3.8656, +5.8256] | +9.3437 [+7.3055, +11.3819] | +0.3475 [-0.4046, +1.0997] |
| BC live | +6.3792 [+4.3695, +8.3889] | +6.3671 [+3.0091, +9.7251] | +6.3913 [+1.6098, +11.1729] | +16.1107 [+11.7386, +20.4828] | +18.5779 [+14.3399, +22.8158] | +13.6436 [+8.6338, +18.6533] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | +0.0848 [-0.3560, +0.5256] | +0.1630 [-0.6340, +0.9601] | +0.0067 [-0.9761, +0.9894] | +2.7936 [+1.3847, +4.2026] | +4.9504 [+2.5812, +7.3195] | +0.6369 [-1.2338, +2.5076] |
| Prior gain | -3.3758 [-4.4513, -2.3002] | -3.7132 [-6.3904, -1.0359] | -3.0384 [-4.3958, -1.6809] | -4.4176 [-6.1667, -2.6686] | -6.0343 [-8.5736, -3.4949] | -2.8010 [-5.6572, +0.0551] |
| Online gain | -0.1718 [-0.4357, +0.0921] | -0.0121 [-0.5660, +0.5418] | -0.3315 [-0.6626, -0.0005] | +0.5326 [-0.1909, +1.2560] | +0.8239 [-0.5184, +2.1663] | +0.2412 [-0.5695, +1.0519] |
| Warm vs 24 | -22.6676 [-26.5055, -18.8296] | -22.0698 [-27.7935, -16.3462] | -23.2653 [-32.7172, -13.8134] | -34.7382 [-40.0438, -29.4327] | -37.9618 [-43.4268, -32.4968] | -31.5147 [-40.7379, -22.2916] |
| Warm vs 72 | -21.7034 [-25.5348, -17.8719] | -20.9975 [-26.7954, -15.1996] | -22.4092 [-31.7425, -13.0759] | -33.0756 [-38.8517, -27.2994] | -36.4039 [-42.4316, -30.3762] | -29.7473 [-39.0681, -20.4264] |
| L0_MPC_matched minus RL1 | -37.1054 [-39.2523, -34.9584] | -36.9561 [-40.0517, -33.8605] | -37.2547 [-42.6612, -31.8483] | -42.3533 [-48.1280, -36.5787] | -44.3614 [-48.4593, -40.2635] | -40.3452 [-49.9335, -30.7570] |
| L_MPC_matched minus RL1 | -39.2238 [-41.5955, -36.8521] | -38.9287 [-42.2449, -35.6125] | -39.5188 [-45.5156, -33.5220] | -48.0918 [-54.4382, -41.7454] | -52.0432 [-57.2943, -46.7922] | -44.1404 [-54.7501, -33.5308] |
| one_move_MPC minus RL1 | -37.8357 [-40.1736, -35.4977] | -37.7137 [-41.3920, -34.0355] | -37.9576 [-43.6648, -32.2503] | -47.4788 [-54.2678, -40.6899] | -52.0650 [-57.8762, -46.2539] | -42.8926 [-53.0731, -32.7122] |
| BC_MPC_student minus RL1 | -38.3963 [-40.4029, -36.3898] | -38.4177 [-41.2331, -35.6024] | -38.3750 [-43.4842, -33.2657] | -46.9459 [-53.2855, -40.6063] | -50.9107 [-55.5380, -46.2834] | -42.9811 [-52.8450, -33.1173] |
| own_skip6 minus RL1 | -22.3947 [-26.5549, -18.2346] | -21.3984 [-27.0324, -15.7643] | -23.3911 [-33.7760, -13.0061] | -35.9916 [-41.6050, -30.3781] | -39.4841 [-45.5986, -33.3697] | -32.4990 [-41.2301, -23.7680] |
| L0_MPC_matched minus BC1 | +1.2910 [+0.7331, +1.8488] | +1.4617 [+0.9681, +1.9553] | +1.1202 [-0.3598, +2.6003] | +4.5926 [+3.0559, +6.1293] | +6.5493 [+3.3329, +9.7657] | +2.6359 [-1.6858, +6.9575] |
| L_MPC_matched minus BC1 | -0.8274 [-1.4194, -0.2354] | -0.5110 [-1.0919, +0.0699] | -1.1439 [-2.5399, +0.2521] | -1.1459 [-3.3387, +1.0469] | -1.1325 [-3.3509, +1.0859] | -1.1593 [-6.3117, +3.9931] |
| one_move_MPC minus BC1 | +0.5607 [+0.0843, +1.0371] | +0.7040 [-0.2469, +1.6549] | +0.4174 [-0.5184, +1.3531] | -0.5329 [-2.5072, +1.4413] | -1.1543 [-3.0928, +0.7841] | +0.0885 [-4.3371, +4.5140] |
| own_skip6 minus BC1 | +16.0016 [+12.3665, +19.6368] | +17.0194 [+8.8754, +25.1634] | +14.9839 [+8.7887, +21.1791] | +10.9543 [+5.7186, +16.1901] | +11.4266 [+7.8219, +15.0312] | +10.4821 [+2.8803, +18.0839] |
| Restricted MPC minus RL0 | -37.3281 [-39.4716, -35.1846] | -37.1472 [-39.8027, -34.4917] | -37.5090 [-43.1273, -31.8907] | -47.1989 [-52.8179, -41.5800] | -53.7051 [-58.6003, -48.8099] | -40.6928 [-50.2597, -31.1258] |
| Restricted MPC minus BC0 | -5.0883 [-7.2358, -2.9407] | -4.9054 [-8.6795, -1.1313] | -5.2711 [-10.2224, -0.3198] | -11.5181 [-15.3272, -7.7090] | -12.0286 [-15.6929, -8.3642] | -11.0077 [-16.7761, -5.2393] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | -1.3779 [-1.7553, -1.0004] | -1.3326 [-2.2157, -0.4495] | -1.4232 [-2.0638, -0.7825] | +1.7003 [+0.9272, +2.4733] | +3.0434 [+1.5353, +4.5514] | +0.3572 [-0.0959, +0.8102] |
| Retention margin | -1.4720 [-2.1541, -0.7900] | -1.3870 [-2.7328, -0.0412] | -1.5570 [-2.9966, -0.1175] | +0.2548 [-2.1869, +2.6965] | +3.1983 [-1.1439, +7.5405] | -2.6886 [-4.8312, -0.5461] |
| BC live W + V | +1.0134 [+0.2290, +1.7978] | +1.0375 [-0.0804, +2.1554] | +0.9893 [-0.9974, +2.9760] | +5.9478 [+3.8868, +8.0089] | +8.2462 [+6.3181, +10.1743] | +3.6494 [+1.1914, +6.1075] |
| BC retention margin | +4.6845 [+2.8464, +6.5227] | +4.7890 [+1.1913, +8.3866] | +4.5801 [+0.6375, +8.5227] | +11.5199 [+7.5486, +15.4912] | +12.4324 [+8.1339, +16.7309] | +10.6074 [+6.4322, +14.7826] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm | A mean Y | B mean Y | Stressed Y |
|---|---|---|---|
| zero | 786.53185 | 791.21787 | 745.82954 |
| own_line_h_H | 794.05881 | 795.35186 | 722.78710 |
| own_skip6 | 789.55022 | 790.79984 | 720.09583 |
| corridor_merge_pacing | 820.71594 | 822.90231 | 733.61245 |
| analytic_optimal_hold | 781.41079 | 784.83396 | 729.53301 |
| L0_MPC_matched | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_matched | 772.01986 | 774.67209 | 707.99560 |
| L0_MPC_tuned | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_tuned | 772.01986 | 774.67209 | 707.99560 |
| one_move_MPC | 773.23484 | 776.23334 | 708.60857 |
| RL0_hybrid | 811.13969 | 814.44516 | 760.93303 |
| RL1_hybrid | 810.94858 | 814.19092 | 756.08742 |
| RL1_hybrid_plain | 807.23542 | 811.15257 | 751.66977 |
| RL_drop_L0 | 787.58353 | 792.42128 | 745.64275 |
| RL_drop_L1 | 787.42049 | 792.41462 | 742.84911 |
| RL1_scratch72 | 789.95107 | 791.78172 | 723.01183 |
| RL1_online24 | 788.87875 | 790.92560 | 721.34918 |
| RL1_offline_only | 810.93647 | 813.85941 | 756.61999 |
| BC_MPC_student | 772.53084 | 775.81596 | 709.14150 |
| BC_MPC_student_L0 | 778.89792 | 782.20731 | 725.25221 |

#### Broad

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 788.8749 [784.9909, 792.7588] | 200.5937 | 387.6874 | 588.2811 | 817.0314 | 22.3281 | 21.8750 | 100.0000% | 98.7412% | 24.1578 |
| own_line_h_H | 794.7053 [790.1379, 799.2728] | 188.6198 | 417.4658 | 606.0856 | 830.7754 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.6288 |
| own_skip6 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| corridor_merge_pacing | 821.8091 [814.4711, 829.1471] | 179.2353 | 463.3386 | 642.5739 | 861.0930 | 1.5938 | 23.8047 | 100.0000% | 98.7506% | 27.3380 |
| analytic_optimal_hold | 783.1224 [779.5004, 786.7444] | 197.2623 | 388.5979 | 585.8601 | 816.3713 | 15.6328 | 21.4141 | 100.0000% | 98.7412% | 24.2627 |
| L0_MPC_matched | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_matched | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| L0_MPC_tuned | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_tuned | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| one_move_MPC | 774.7341 [771.5724, 777.8958] | 190.2897 | 394.1546 | 584.4443 | 816.5399 | 6.4375 | 22.6406 | 100.0000% | 98.7419% | 24.7036 |
| RL0_hybrid | 812.7924 [808.5989, 816.9859] | 195.5081 | 421.7762 | 617.2843 | 846.1723 | 26.9531 | 31.0312 | 100.0000% | 98.7441% | 25.6265 |
| RL1_hybrid | 812.5697 [808.2801, 816.8593] | 193.9076 | 424.7546 | 618.6622 | 855.3658 | 21.1953 | 28.7891 | 100.0000% | 98.7549% | 25.8765 |
| RL1_hybrid_plain | 809.1940 [804.4779, 813.9101] | 191.1984 | 426.7972 | 617.9956 | 841.9099 | 21.5938 | 27.0156 | 100.0000% | 98.7459% | 25.8420 |
| RL_drop_L0 | 790.0024 [785.7497, 794.2551] | 199.3467 | 391.3089 | 590.6557 | 825.2297 | 20.3984 | 23.5078 | 100.0000% | 98.7448% | 24.4749 |
| RL_drop_L1 | 789.9176 [785.8754, 793.9597] | 198.4504 | 393.0167 | 591.4671 | 833.8132 | 18.4062 | 23.2578 | 100.0000% | 98.7527% | 24.6668 |
| RL1_scratch72 | 790.8664 [786.2811, 795.4517] | 189.1914 | 412.4836 | 601.6750 | 853.3805 | 6.2578 | 24.9141 | 100.0000% | 98.7549% | 25.7412 |
| RL1_online24 | 789.9022 [785.4511, 794.3533] | 189.5201 | 410.8619 | 600.3820 | 826.1764 | 6.5000 | 22.5234 | 100.0000% | 98.7448% | 25.2354 |
| RL1_offline_only | 812.3979 [808.1365, 816.6594] | 193.6640 | 425.0699 | 618.7339 | 847.2732 | 21.3750 | 25.3281 | 100.0000% | 98.7527% | 25.7795 |
| BC_MPC_student | 774.1734 [770.7880, 777.5588] | 189.2611 | 395.6511 | 584.9123 | 815.4389 | 7.7969 | 21.6719 | 100.0000% | 98.7394% | 24.6384 |
| BC_MPC_student_L0 | 780.5526 [777.0133, 784.0919] | 194.6269 | 391.2987 | 585.9257 | 814.3760 | 14.6250 | 21.9609 | 100.0000% | 98.7394% | 24.3909 |

#### H360

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 653.4192 [645.6281, 661.2102] | 150.9892 | 351.4407 | 502.4300 | 666.4298 | 159.0000 | 150.0000 | 100.0000% | 99.4167% | 31.9849 |
| own_line_h_H | 629.4330 [625.1078, 633.7582] | 131.9753 | 365.4825 | 497.4578 | 669.9606 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 33.3619 |
| own_skip6 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| corridor_merge_pacing | 638.7576 [631.9546, 645.5606] | 115.3846 | 407.9884 | 523.3730 | 705.1592 | 9.2500 | 165.0000 | 100.0000% | 99.4167% | 35.8980 |
| analytic_optimal_hold | 633.2789 [627.7896, 638.7682] | 142.3507 | 348.5776 | 490.9282 | 664.4816 | 96.7500 | 145.7500 | 100.0000% | 99.4167% | 32.0682 |
| L0_MPC_matched | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_matched | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| L0_MPC_tuned | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_tuned | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| one_move_MPC | 613.3088 [610.1627, 616.4548] | 129.7091 | 353.8905 | 483.5996 | 665.3224 | 31.8750 | 153.3750 | 100.0000% | 99.4167% | 32.7814 |
| RL0_hybrid | 674.7175 [668.0666, 681.3684] | 149.3553 | 376.0069 | 525.3622 | 707.8922 | 191.3750 | 215.1250 | 100.0000% | 99.4167% | 33.8299 |
| RL1_hybrid | 665.3738 [658.0562, 672.6914] | 143.0550 | 379.2639 | 522.3188 | 699.3239 | 150.6250 | 190.8750 | 100.0000% | 99.4167% | 33.8980 |
| RL1_hybrid_plain | 659.3395 [650.7246, 667.9545] | 139.1654 | 381.0088 | 520.1742 | 684.0612 | 151.3750 | 180.1250 | 100.0000% | 99.4167% | 33.8280 |
| RL_drop_L0 | 653.6095 [643.7921, 663.4268] | 148.0855 | 357.4384 | 505.5239 | 669.7627 | 144.6250 | 160.1250 | 100.0000% | 99.4167% | 32.3978 |
| RL_drop_L1 | 648.6591 [640.3336, 656.9846] | 144.6710 | 359.3171 | 503.9881 | 669.1627 | 130.3750 | 157.0000 | 100.0000% | 99.4167% | 32.5701 |
| RL1_scratch72 | 628.9699 [624.9607, 632.9790] | 133.6387 | 361.6925 | 495.3312 | 688.0598 | 46.8750 | 164.8750 | 100.0000% | 99.4167% | 33.3888 |
| RL1_online24 | 627.4120 [624.0524, 630.7717] | 134.0459 | 359.3202 | 493.3661 | 667.8442 | 49.0000 | 151.6250 | 100.0000% | 99.4167% | 32.8487 |
| RL1_offline_only | 666.1977 [658.7099, 673.6856] | 143.2271 | 379.7434 | 522.9706 | 688.2145 | 153.8750 | 173.2500 | 100.0000% | 99.4167% | 33.7771 |
| BC_MPC_student | 614.4631 [610.5155, 618.4107] | 129.6530 | 355.1571 | 484.8101 | 660.9278 | 45.2500 | 148.1250 | 100.0000% | 99.4167% | 32.5796 |
| BC_MPC_student_L0 | 633.0409 [627.6359, 638.4460] | 139.9846 | 353.0716 | 493.0563 | 661.2848 | 105.0000 | 149.8750 | 100.0000% | 99.4167% | 32.3048 |

#### H600

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 838.2399 [831.7448, 844.7350] | 245.4482 | 347.3436 | 592.7917 | 839.0503 | 54.8750 | 16.7500 | 100.0000% | 98.8542% | 19.2112 |
| own_line_h_H | 816.1411 [805.5181, 826.7642] | 223.3560 | 369.4292 | 592.7852 | 840.3896 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.2271 |
| own_skip6 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| corridor_merge_pacing | 828.4673 [818.0603, 838.8743] | 209.2477 | 409.9720 | 619.2197 | 866.8321 | 8.7500 | 13.0000 | 100.0000% | 98.8542% | 21.6188 |
| analytic_optimal_hold | 825.7871 [818.6313, 832.9429] | 238.9685 | 347.8501 | 586.8186 | 837.2339 | 44.3750 | 15.6250 | 100.0000% | 98.8542% | 19.3406 |
| L0_MPC_matched | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_matched | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| L0_MPC_tuned | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_tuned | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| one_move_MPC | 803.9084 [790.9097, 816.9071] | 223.1068 | 357.6949 | 580.8016 | 834.0562 | 20.6250 | 15.5000 | 100.0000% | 98.8455% | 19.9116 |
| RL0_hybrid | 847.1486 [837.9147, 856.3824] | 234.7145 | 377.7197 | 612.4341 | 860.3864 | 51.0000 | 19.6250 | 100.0000% | 98.8628% | 20.3244 |
| RL1_hybrid | 846.8010 [837.9282, 855.6739] | 234.7241 | 377.3529 | 612.0770 | 872.8805 | 50.8750 | 21.8750 | 100.0000% | 98.8889% | 20.4484 |
| RL1_hybrid_plain | 844.0000 [836.0911, 851.9089] | 232.6529 | 378.6941 | 611.3471 | 853.5342 | 53.3750 | 20.3750 | 100.0000% | 98.8628% | 20.3511 |
| RL_drop_L0 | 837.6760 [828.9777, 846.3744] | 244.2579 | 349.1603 | 593.4182 | 844.3954 | 54.0000 | 18.5000 | 100.0000% | 98.8542% | 19.3493 |
| RL_drop_L1 | 837.0391 [828.6041, 845.4742] | 243.3759 | 350.2873 | 593.6632 | 856.8120 | 54.7500 | 18.0000 | 100.0000% | 98.8715% | 19.5346 |
| RL1_scratch72 | 817.0538 [805.4845, 828.6231] | 224.8586 | 367.3366 | 592.1952 | 870.5535 | 19.3750 | 20.2500 | 100.0000% | 98.8889% | 20.5342 |
| RL1_online24 | 815.2863 [804.3817, 826.1909] | 225.3494 | 364.5875 | 589.9369 | 837.8852 | 18.7500 | 15.2500 | 100.0000% | 98.8542% | 20.0016 |
| RL1_offline_only | 847.0423 [837.8684, 856.2161] | 234.5986 | 377.8450 | 612.4436 | 858.4575 | 50.8750 | 17.5000 | 100.0000% | 98.8715% | 20.2625 |
| BC_MPC_student | 803.8199 [791.2522, 816.3877] | 222.6826 | 358.4548 | 581.1374 | 829.8510 | 21.6250 | 14.0000 | 100.0000% | 98.8542% | 19.8054 |
| BC_MPC_student_L0 | 817.4635 [807.8630, 827.0640] | 232.6767 | 352.1101 | 584.7868 | 830.6246 | 34.8750 | 15.2500 | 100.0000% | 98.8542% | 19.4837 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition | MPC live | RL live | BC live | Dropout live | BC1 Y | RL1 Y |
|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | +5.4461 [+4.4372, +6.4550] | +17.4066 [+11.8781, +22.9351] | +1.9223 [+0.5147, +3.3299] | 716.93941 | 764.48962 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | +10.5258 [+8.5801, +12.4715] | +19.9238 [+14.2833, +25.5642] | +4.2884 [+2.5001, +6.0768] | 622.24203 | 673.47273 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +0.3664 [-0.2936, +1.0264] | +14.8893 [+8.5649, +21.2137] | -0.4439 [-2.2939, +1.4062] | 811.63678 | 855.50651 |
| launch | +8.4014 [+5.8533, +10.9494] | +4.7575 [+3.6393, +5.8757] | +18.9127 [+14.8222, +23.0032] | +1.0452 [-1.1799, +3.2704] | 706.30059 | 756.16018 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | +9.1985 [+7.1299, +11.2671] | +21.6479 [+17.4874, +25.8083] | +2.1113 [-1.2291, +5.4518] | 611.31523 | 665.48820 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +0.3164 [-0.4385, +1.0713] | +16.1775 [+11.2860, +21.0691] | -0.0208 [-2.6992, +2.6575] | 801.28594 | 846.83216 |
| fixed | +0.0000 [+0.0000, +0.0000] | -6.1360 [-10.2086, -2.0635] | +3.4556 [+1.6536, +5.2576] | +0.5618 [+0.1794, +0.9443] | 811.63439 | 848.60021 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | -7.7376 [-10.4453, -5.0299] | +3.1172 [+1.7675, +4.4668] | +1.1603 [+0.4036, +1.9170] | 690.49078 | 729.94301 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | -4.5345 [-10.4325, +1.3635] | +3.7940 [+0.3670, +7.2210] | -0.0367 [-0.2939, +0.2206] | 932.77799 | 967.25742 |
| split | +0.0000 [+0.0000, +0.0000] | -6.1208 [-10.1787, -2.0628] | +3.4556 [+1.6536, +5.2576] | +0.5655 [+0.1802, +0.9509] | 811.63439 | 848.64158 |
| split H360 | +0.0000 [+0.0000, +0.0000] | -7.7070 [-10.3844, -5.0297] | +3.1172 [+1.7675, +4.4668] | +1.1677 [+0.4072, +1.9282] | 690.49078 | 730.02574 |
| split H600 | +0.0000 [+0.0000, +0.0000] | -4.5345 [-10.4325, +1.3635] | +3.7940 [+0.3670, +7.2210] | -0.0367 [-0.2939, +0.2206] | 932.77799 | 967.25742 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 756.08742 | 756.93449 | +0.8471 [+0.0664, +1.6277] | +3.9985 [+3.1550, +4.8421] |
| BC_MPC_student | 709.14150 | 715.16789 | +6.0264 [+3.1709, +8.8818] | +10.0843 [+4.8671, +15.3015] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid retained a positive gain after shuffling (+4.84562 to +3.99854 s/pax).

BC_MPC_student retained a positive gain after shuffling (+16.11070 to +10.08432 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 33.96042 | 28.93082 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 40.01242 | 37.19651 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 37.57415 | 43.34358 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 35.80008 | 39.70057 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 42.12344 | 29.74358 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 52.06504 | 38.39609 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 37.67884 | 43.95252 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 36.13230 | 40.00755 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 37.59776 | 40.49566 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 36.55007 | 44.45069 | 0.00000 | -0.03472 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 39.14952 | 46.12297 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 38.32591 | 50.21285 | 0.00000 | -0.01736 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 42.74056 | 41.54225 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 44.14043 | 44.86415 | 0.00000 | -0.03472 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 36.51183 | 46.63932 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 40.21966 | 50.59644 | 0.00000 | -0.01736 |
| BC | (360, 'sigma_45', 0.5, 0.6) | -0.29323 | 0.84887 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 1.49441 | -1.23646 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | 1.30807 | 1.93681 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.50441 | 0.56240 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 1.50254 | 0.37899 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 1.15434 | -0.70135 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 1.58548 | 2.16536 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.02762 | 0.63906 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | -0.61675 | 5.37471 | 0.00000 | 0.04340 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 1.81569 | 2.21372 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 1.17676 | 1.57451 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.57142 | 2.00842 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.69390 | 4.51939 | 0.00000 | 0.04340 |
| BC | (600, 'sigma_120', 0.5, 1.0) | 1.15931 | 1.83464 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 1.18500 | 1.37399 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 2.26022 | 1.93394 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

As a post-fit diagnostic, we recomputed the core residual at the selected final RL1 offline weights on the behavior archive. The residual averaged -24.60339 s/pax with SD 24.15637. It was negative on 83.705% of decisions. The 12,634 reference actions had a mean target of -25.80029 and the remaining actions -22.89858 s/pax. The reference prediction is always zero.

RL1 Panel A stressed starts use first-decision mean values plus measured initial costs. Mean signed error was -24.72183 s/pax. Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference action and the reference share a restored prefix, traffic tape and greedy continuation. RL1 predicted lower costs for 128 of 128 alternatives. Observed outcomes included 45 beneficial alternatives and 73 harmful outside ±0.05 s/pax. Coverage was 92.188%. Mean two-action regret was 0.851108 s/pax. Audit time was 12.80 s including 8 full episodes, 8 prefix replays and 256 suffixes.

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The deadline column counts requests exceeding one simulation second.

| Controller | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.723639 | 0.404410 | 1.024757 | 1.217512 | 1.363997 | 0 |
| one_move_MPC | 0.560269 | 0.262121 | 0.359894 | 0.449075 | 0.693813 | 0 |
| BC_MPC_student_L0 | 2.116101 | 0.406205 | 0.521930 | 0.685284 | 0.990522 | 0 |
| BC_MPC_student | 0.567221 | 0.381404 | 0.476075 | 0.607442 | 0.816360 | 0 |
| RL1_hybrid | 0.519110 | 0.370542 | 0.473843 | 0.573177 | 0.894544 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions. The original six-policy check and the additional restricted student check have separate ledgers.

| Group | Exact | Visit differences | Passenger differences | Max abs ΔY | Premature | Missed | Teleports | Warnings | Metric differences | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| Original six arms | 48/48 | 0/53760 | 0/215040 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 11.79 |
| BC restricted | 8/8 | 0/8960 | 0/35840 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 3.48 |

The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denial counts. Native stop and trip outputs are also reconciled independently.

The 3,888 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

## Training seed 43

### Decision scorecard

| Pair | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 48/48 exact, 0 fast violations, 7/7 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | PASS | A, B +8.932419, +7.858395 |
| RL | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -16.067035, -7.957234, -24.176836 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 -11.535169 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -27.108162 |
| RL | Best low-compute rival | FAIL | BC_MPC_student minus RL1 -26.240615 |
| RL | Engineering margin | FAIL | RL1 loss +27.108162, p99 0.688740 vs 1.220489 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +26.240615 vs BC_MPC_student |
| RL | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 58.440937 s/pax vs one_move_MPC at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 23.291840 s/pax vs L0_MPC_matched at (600, 'sigma_120', 0.5, 1.0), limit 5 |
| RL | Start value | PASS | MAPE 3.5126% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 53.6720%, 119/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 48/48 + 8/8 exact, 0 fast violations, 7/7 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.297432, +2.018674 |
| BC | Numerical 80% retention | PASS | Pooled, H360, H600 margins +0.355582, +0.602844, +0.108320 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -0.832812 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.867547 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +0.520564 |
| BC | Engineering margin | PASS | BC1 loss +0.867547, p99 0.696763 vs 1.220489 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -0.520564 vs one_move_MPC |
| BC | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.028935 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| BC | Core harm | PASS | 2.813737 s/pax vs L_MPC_matched at (360, 'sigma_75', 0.5, 0.6), limit 5 |
| BC | Background harm | FAIL | 8.523727 s/pax vs L_MPC_matched at (600, 'sigma_75', 0.5, 0.6), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | -199.987% | -23.586% | -557.040% | +33.38520 | +11.67232 | +3.76353 | +27.10816 |
| BC | 86.196% | 87.848% | 82.854% | +0.40723 | +0.38926 | +0.08902 | +0.86755 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The training pool had run for 404.50 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Updates | Wall s |
|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 832.76942 | 26.9618 | 10000 | 135.69 |
| RL0_hybrid | 0.05 | 827.88226 | 28.3312 | 10000 | 140.50 |
| RL1_hybrid | 0.01 | 832.32497 | 27.9007 | 10000 | 157.74 |
| RL1_hybrid | 0.05 | 892.14013 | 28.6562 | 10000 | 162.81 |
| RL1_hybrid_plain | 0.01 | 821.06934 | 28.6965 | 10000 | 156.43 |
| RL1_hybrid_plain | 0.05 | 822.20380 | 28.7532 | 10000 | 158.86 |
| RL_drop | 0.01 | 830.37546 | 28.3233 | 10000 | 159.10 |
| RL_drop | 0.05 | 833.04913 | 28.1714 | 10000 | 164.57 |
| BC_MPC_student | BC | 782.54819 | — | 10000 | 115.60 |
| BC_MPC_student_L0 | BC | 786.23632 | — | 10000 | 114.37 |


| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 827.88226 | 1 | 817.23792 | 24 | 10752 | 58 | 900 | 78.77 |
| RL1_hybrid | 0.01 | 832.32497 | 1 | 808.87119 | 24 | 10752 | 49 | 900 | 78.63 |
| RL1_hybrid_plain | 0.01 | 821.06934 | 1 | 804.55895 | 24 | 10752 | 53 | 900 | 78.52 |
| RL_drop | 0.01 | 830.37546 | 1 | 814.24862 | 24 | 10752 | 50 | 900 | 98.75 |
| RL1_scratch72 | none | 800.87422 | 1 | 794.72778 | 72 | 32256 | 61 | 2700 | 293.73 |
| RL1_online24 | none | 800.87422 | 3 | 795.20595 | 24 | 10752 | 61 | 900 | 93.59 |


| Frozen checkpoint | SHA-256 |
|---|---|
| RL0_hybrid | cc981ca1df3b328a7b23776ce5c5399a65c2fba6de15e99905daf8784ec46b46 |
| RL1_hybrid | a22facc55fac1d1bed203d598fc4feec61bdcaa91ab4570c02877715874e7ff7 |
| RL1_hybrid_plain | 6d5668c56a33e602bf174005a78f8c8ce9c2f0b23b850282052e3b5b884ff3de |
| RL_drop | 38d5ac714b937b108d3ad54dc4b9379e7853240c208e6a696c4c49436a5ddf80 |
| RL1_scratch72 | 22ae0d5becf9f380f513a2a05600b6470e7eece6c2b6e10415b60ce4841f054b |
| RL1_online24 | 96b16ded1d6ffc9cecb81a2f12d6b245d769b4babc884ae78161a151a1944c10 |
| RL1_offline_only | 4d42983d3cd014238823c2ca9f2f17c1261a0bc5ee9d1609e8e80728bb57a5c2 |
| BC_MPC_student | e5a5a0fab33caf74bbf4471cd911680e1ee09b3201a80a01433c827121f1dfac |
| BC_MPC_student_L0 | a0e1f85a8f1fc6b1cf948cc2195816a861aa679bdf2f7a02c6b8cd0a3c509b22 |

### Paired differences in seconds per passenger


| Contrast | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +8.3954 [+4.8227, +11.9681] | +8.9324 [+1.3515, +16.5134] | +7.8584 [+0.8960, +14.8207] | -11.4762 [-18.9735, -3.9790] | -1.8118 [-11.0190, +7.3954] | -21.1407 [-28.6095, -13.6719] |
| BC live | +1.6581 [+1.0754, +2.2407] | +1.2974 [+0.3470, +2.2479] | +2.0187 [+0.9756, +3.0618] | +4.9464 [+2.7540, +7.1388] | +6.7483 [+4.6595, +8.8371] | +3.1445 [-0.1890, +6.4779] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | +2.2496 [+1.6923, +2.8069] | +2.1695 [+1.3216, +3.0174] | +2.3296 [+0.9646, +3.6947] | +4.8914 [+3.2166, +6.5663] | +0.8186 [-1.0179, +2.6552] | +8.9643 [+4.7955, +13.1330] |
| Prior gain | -5.4770 [-8.6900, -2.2640] | -4.3401 [-12.2544, +3.5743] | -6.6139 [-10.6010, -2.6268] | -21.1877 [-26.5418, -15.8336] | -14.0308 [-17.2577, -10.8039] | -28.3447 [-37.6024, -19.0869] |
| Online gain | +21.1788 [+18.4644, +23.8932] | +22.5399 [+17.6309, +27.4488] | +19.8177 [+14.7509, +24.8845] | +32.5055 [+25.2838, +39.7272] | +63.8474 [+54.8085, +72.8864] | +1.1636 [-5.5261, +7.8533] |
| Warm vs 24 | -11.5793 [-12.7259, -10.4327] | -11.4148 [-12.8077, -10.0219] | -11.7437 [-14.7421, -8.7454] | -16.5412 [-20.0622, -13.0203] | -18.3305 [-21.6586, -15.0024] | -14.7520 [-20.3989, -9.1050] |
| Warm vs 72 | -13.2524 [-14.9096, -11.5951] | -13.1520 [-16.2104, -10.0935] | -13.3528 [-17.0668, -9.6388] | -26.7384 [-31.2973, -22.1795] | -32.1980 [-37.0402, -27.3559] | -21.2788 [-26.9516, -15.6061] |
| L0_MPC_matched minus RL1 | -24.9898 [-26.8550, -23.1246] | -23.9542 [-27.3927, -20.5157] | -26.0254 [-29.2414, -22.8094] | -48.6367 [-54.9423, -42.3311] | -50.7373 [-56.9990, -44.4756] | -46.5361 [-57.2668, -35.8054] |
| L_MPC_matched minus RL1 | -27.1082 [-29.1431, -25.0732] | -25.9268 [-29.3600, -22.4936] | -28.2895 [-32.0035, -24.5755] | -54.3752 [-60.7063, -48.0441] | -58.4191 [-63.8526, -52.9856] | -50.3312 [-61.5647, -39.0978] |
| one_move_MPC minus RL1 | -25.7201 [-27.6772, -23.7629] | -24.7118 [-28.2301, -21.1936] | -26.7283 [-30.3528, -23.1038] | -53.7622 [-60.3760, -47.1484] | -58.4409 [-64.1421, -52.7397] | -49.0835 [-59.7488, -38.4181] |
| BC_MPC_student minus RL1 | -26.2406 [-28.0425, -24.4387] | -25.1450 [-28.3570, -21.9330] | -27.3362 [-30.3401, -24.3323] | -53.1937 [-59.7169, -46.6705] | -57.8668 [-62.6266, -53.1069] | -48.5207 [-59.2083, -37.8331] |
| own_skip6 minus RL1 | -10.2791 [-15.0020, -5.5562] | -8.3964 [-17.3321, +0.5393] | -12.1618 [-21.3687, -2.9549] | -42.2749 [-49.5423, -35.0075] | -45.8600 [-52.6426, -39.0775] | -38.6898 [-49.6210, -27.7587] |
| L0_MPC_matched minus BC1 | +1.2508 [+0.9315, +1.5702] | +1.1909 [+0.8199, +1.5618] | +1.3108 [+0.4740, +2.1475] | +4.5570 [+3.4764, +5.6377] | +7.1295 [+3.9965, +10.2624] | +1.9846 [-1.0367, +5.0059] |
| L_MPC_matched minus BC1 | -0.8675 [-1.4207, -0.3143] | -0.7818 [-1.4466, -0.1169] | -0.9533 [-2.4008, +0.4941] | -1.1814 [-2.6403, +0.2774] | -0.5523 [-2.6858, +1.5811] | -1.8105 [-5.5871, +1.9660] |
| one_move_MPC minus BC1 | +0.5206 [+0.0667, +0.9744] | +0.4332 [-0.5802, +1.4466] | +0.6079 [-0.2061, +1.4220] | -0.5685 [-1.9448, +0.8078] | -0.5742 [-2.4763, +1.3279] | -0.5628 [-3.7657, +2.6402] |
| own_skip6 minus BC1 | +15.9615 [+12.3329, +19.5901] | +16.7486 [+8.5478, +24.9494] | +15.1744 [+8.8608, +21.4880] | +10.9188 [+5.7690, +16.0686] | +12.0067 [+8.5527, +15.4608] | +9.8309 [+2.3024, +17.3593] |
| Restricted MPC minus RL0 | -33.3852 [-36.3049, -30.4655] | -32.8866 [-38.9943, -26.7789] | -33.8838 [-39.6348, -28.1328] | -37.1604 [-43.2520, -31.0689] | -48.9255 [-57.1810, -40.6700] | -25.3954 [-34.3726, -16.4182] |
| Restricted MPC minus BC0 | -0.4072 [-0.9508, +0.1364] | -0.1066 [-1.1726, +0.9595] | -0.7079 [-1.5746, +0.1588] | -0.3893 [-1.9477, +1.1691] | +0.3812 [-1.2330, +1.9953] | -1.1598 [-5.1528, +2.8331] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | +14.9449 [+12.6821, +17.2077] | +15.4212 [+10.8303, +20.0120] | +14.4685 [+9.9218, +19.0153] | +1.5359 [-2.9792, +6.0510] | +9.7571 [+4.0506, +15.4637] | -6.6854 [-10.8701, -2.5006] |
| Retention margin | +6.7007 [+2.9244, +10.4770] | +7.3543 [-0.2752, +14.9838] | +6.0471 [-1.6633, +13.7575] | -16.0670 [-23.3286, -8.8055] | -7.9572 [-16.6277, +0.7132] | -24.1768 [-31.1471, -17.2066] |
| BC live W + V | +0.9710 [+0.3990, +1.5430] | +0.6464 [+0.1136, +1.1791] | +1.2956 [-0.0348, +2.6261] | +2.5180 [+0.9079, +4.1280] | +4.2053 [+2.7610, +5.6496] | +0.8307 [-1.2471, +2.9084] |
| BC retention margin | -0.0366 [-0.4989, +0.4256] | -0.2807 [-1.2269, +0.6656] | +0.2074 [-0.5060, +0.9208] | +0.3556 [-0.8043, +1.5154] | +0.6028 [-1.3486, +2.5543] | +0.1083 [-3.0747, +3.2913] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm | A mean Y | B mean Y | Stressed Y |
|---|---|---|---|
| zero | 786.53185 | 791.21787 | 745.82954 |
| own_line_h_H | 794.05881 | 795.35186 | 722.78710 |
| own_skip6 | 789.55022 | 790.79984 | 720.09583 |
| corridor_merge_pacing | 820.71594 | 822.90231 | 733.61245 |
| analytic_optimal_hold | 781.41079 | 784.83396 | 729.53301 |
| L0_MPC_matched | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_matched | 772.01986 | 774.67209 | 707.99560 |
| L0_MPC_tuned | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_tuned | 772.01986 | 774.67209 | 707.99560 |
| one_move_MPC | 773.23484 | 776.23334 | 708.60857 |
| RL0_hybrid | 806.87908 | 810.82002 | 750.89453 |
| RL1_hybrid | 797.94666 | 802.96162 | 762.37077 |
| RL1_hybrid_plain | 793.60661 | 796.34770 | 741.18303 |
| RL_drop_L0 | 805.37425 | 808.40820 | 751.51001 |
| RL_drop_L1 | 803.20471 | 806.07855 | 746.61856 |
| RL1_scratch72 | 784.79470 | 789.60884 | 735.63233 |
| RL1_online24 | 786.53185 | 791.21787 | 745.82954 |
| RL1_offline_only | 820.48654 | 822.77934 | 794.87629 |
| BC_MPC_student | 772.80162 | 775.62542 | 709.17704 |
| BC_MPC_student_L0 | 774.09905 | 777.64410 | 714.12342 |

#### Broad

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 788.8749 [784.9909, 792.7588] | 200.5937 | 387.6874 | 588.2811 | 817.0314 | 22.3281 | 21.8750 | 100.0000% | 98.7412% | 24.1578 |
| own_line_h_H | 794.7053 [790.1379, 799.2728] | 188.6198 | 417.4658 | 606.0856 | 830.7754 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.6288 |
| own_skip6 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| corridor_merge_pacing | 821.8091 [814.4711, 829.1471] | 179.2353 | 463.3386 | 642.5739 | 861.0930 | 1.5938 | 23.8047 | 100.0000% | 98.7506% | 27.3380 |
| analytic_optimal_hold | 783.1224 [779.5004, 786.7444] | 197.2623 | 388.5979 | 585.8601 | 816.3713 | 15.6328 | 21.4141 | 100.0000% | 98.7412% | 24.2627 |
| L0_MPC_matched | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_matched | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| L0_MPC_tuned | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_tuned | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| one_move_MPC | 774.7341 [771.5724, 777.8958] | 190.2897 | 394.1546 | 584.4443 | 816.5399 | 6.4375 | 22.6406 | 100.0000% | 98.7419% | 24.7036 |
| RL0_hybrid | 808.8495 [803.8716, 813.8275] | 194.1336 | 420.5824 | 614.7160 | 857.0094 | 21.1953 | 29.6797 | 100.0000% | 98.7455% | 25.9681 |
| RL1_hybrid | 800.4541 [796.8642, 804.0441] | 200.6830 | 399.0881 | 599.7711 | 826.5991 | 29.4297 | 25.6875 | 100.0000% | 98.7459% | 24.6050 |
| RL1_hybrid_plain | 794.9772 [790.5682, 799.3861] | 191.5071 | 411.9630 | 603.4701 | 855.7751 | 15.8594 | 26.0391 | 100.0000% | 98.7549% | 25.6573 |
| RL_drop_L0 | 806.8912 [802.5876, 811.1948] | 193.9753 | 418.9406 | 612.9159 | 834.1072 | 20.1250 | 24.4609 | 100.0000% | 98.7459% | 25.4300 |
| RL_drop_L1 | 804.6416 [800.6793, 808.6040] | 193.4572 | 417.7272 | 611.1844 | 831.4803 | 19.3047 | 24.1875 | 100.0000% | 98.7448% | 25.3679 |
| RL1_scratch72 | 787.2018 [783.6738, 790.7297] | 197.7061 | 391.7896 | 589.4957 | 825.5100 | 15.8516 | 23.1250 | 100.0000% | 98.7448% | 24.5720 |
| RL1_online24 | 788.8749 [784.9909, 792.7588] | 200.5937 | 387.6874 | 588.2811 | 817.0314 | 22.3281 | 21.8750 | 100.0000% | 98.7412% | 24.1578 |
| RL1_offline_only | 821.6329 [816.7600, 826.5059] | 195.0055 | 431.6219 | 626.6274 | 846.1700 | 43.2500 | 27.9531 | 100.0000% | 98.7470% | 25.9727 |
| BC_MPC_student | 774.2135 [770.9757, 777.4513] | 189.4000 | 395.4136 | 584.8135 | 815.8970 | 7.6016 | 21.8672 | 100.0000% | 98.7401% | 24.6468 |
| BC_MPC_student_L0 | 775.8716 [772.4368, 779.3064] | 190.0870 | 395.6975 | 585.7846 | 814.7646 | 9.5703 | 22.0078 | 100.0000% | 98.7401% | 24.6315 |

#### H360

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 653.4192 [645.6281, 661.2102] | 150.9892 | 351.4407 | 502.4300 | 666.4298 | 159.0000 | 150.0000 | 100.0000% | 99.4167% | 31.9849 |
| own_line_h_H | 629.4330 [625.1078, 633.7582] | 131.9753 | 365.4825 | 497.4578 | 669.9606 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 33.3619 |
| own_skip6 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| corridor_merge_pacing | 638.7576 [631.9546, 645.5606] | 115.3846 | 407.9884 | 523.3730 | 705.1592 | 9.2500 | 165.0000 | 100.0000% | 99.4167% | 35.8980 |
| analytic_optimal_hold | 633.2789 [627.7896, 638.7682] | 142.3507 | 348.5776 | 490.9282 | 664.4816 | 96.7500 | 145.7500 | 100.0000% | 99.4167% | 32.0682 |
| L0_MPC_matched | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_matched | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| L0_MPC_tuned | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_tuned | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| one_move_MPC | 613.3088 [610.1627, 616.4548] | 129.7091 | 353.8905 | 483.5996 | 665.3224 | 31.8750 | 153.3750 | 100.0000% | 99.4167% | 32.7814 |
| RL0_hybrid | 669.9379 [657.9268, 681.9489] | 142.4143 | 385.1093 | 527.5236 | 708.7684 | 157.5000 | 201.0000 | 100.0000% | 99.4167% | 34.5670 |
| RL1_hybrid | 671.7497 [665.0107, 678.4886] | 153.9832 | 363.7832 | 517.7664 | 674.0719 | 208.2500 | 167.3750 | 100.0000% | 99.4167% | 32.5388 |
| RL1_hybrid_plain | 657.7189 [650.9162, 664.5216] | 141.4589 | 374.8010 | 516.2599 | 699.0989 | 137.1250 | 175.3750 | 100.0000% | 99.4167% | 33.7614 |
| RL_drop_L0 | 664.8998 [657.7988, 672.0007] | 143.4925 | 377.9148 | 521.4073 | 678.3949 | 151.3750 | 166.8750 | 100.0000% | 99.4167% | 33.3860 |
| RL_drop_L1 | 664.0811 [657.5662, 670.5960] | 143.1746 | 377.7318 | 520.9065 | 676.0655 | 149.5000 | 166.1250 | 100.0000% | 99.4167% | 33.3324 |
| RL1_scratch72 | 639.5516 [635.4950, 643.6083] | 143.2239 | 353.1038 | 496.3277 | 668.0642 | 101.3750 | 156.8750 | 100.0000% | 99.4167% | 32.3781 |
| RL1_online24 | 653.4192 [645.6281, 661.2102] | 150.9892 | 351.4407 | 502.4300 | 666.4298 | 159.0000 | 150.0000 | 100.0000% | 99.4167% | 31.9849 |
| RL1_offline_only | 735.5971 [726.0057, 745.1885] | 154.0780 | 427.4412 | 581.5191 | 693.9870 | 338.0000 | 200.1250 | 100.0000% | 99.4167% | 35.3099 |
| BC_MPC_student | 613.8829 [610.4726, 617.2932] | 129.1984 | 355.4862 | 484.6846 | 661.2481 | 42.8750 | 149.5000 | 100.0000% | 99.4167% | 32.5992 |
| BC_MPC_student_L0 | 620.6312 [615.6292, 625.6332] | 131.7414 | 357.1485 | 488.8898 | 660.4844 | 63.1250 | 149.6250 | 100.0000% | 99.4167% | 32.5916 |

#### H600

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 838.2399 [831.7448, 844.7350] | 245.4482 | 347.3436 | 592.7917 | 839.0503 | 54.8750 | 16.7500 | 100.0000% | 98.8542% | 19.2112 |
| own_line_h_H | 816.1411 [805.5181, 826.7642] | 223.3560 | 369.4292 | 592.7852 | 840.3896 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.2271 |
| own_skip6 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| corridor_merge_pacing | 828.4673 [818.0603, 838.8743] | 209.2477 | 409.9720 | 619.2197 | 866.8321 | 8.7500 | 13.0000 | 100.0000% | 98.8542% | 21.6188 |
| analytic_optimal_hold | 825.7871 [818.6313, 832.9429] | 238.9685 | 347.8501 | 586.8186 | 837.2339 | 44.3750 | 15.6250 | 100.0000% | 98.8542% | 19.3406 |
| L0_MPC_matched | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_matched | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| L0_MPC_tuned | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_tuned | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| one_move_MPC | 803.9084 [790.9097, 816.9071] | 223.1068 | 357.6949 | 580.8016 | 834.0562 | 20.6250 | 15.5000 | 100.0000% | 98.8455% | 19.9116 |
| RL0_hybrid | 831.8512 [821.1987, 842.5036] | 233.2107 | 365.4297 | 598.6404 | 872.8641 | 41.2500 | 22.6250 | 100.0000% | 98.8715% | 20.2588 |
| RL1_hybrid | 852.9919 [844.7740, 861.2097] | 247.6661 | 357.6597 | 605.3258 | 851.3082 | 68.6250 | 24.2500 | 100.0000% | 98.8628% | 19.6301 |
| RL1_hybrid_plain | 824.6472 [813.2162, 836.0782] | 228.2661 | 368.1150 | 596.3811 | 875.7668 | 29.1250 | 20.7500 | 100.0000% | 98.8889% | 20.4803 |
| RL_drop_L0 | 838.1202 [827.4455, 848.7950] | 234.0572 | 370.0059 | 604.0631 | 848.0446 | 44.0000 | 17.7500 | 100.0000% | 98.8628% | 20.0021 |
| RL_drop_L1 | 829.1560 [819.2858, 839.0262] | 231.5230 | 366.1099 | 597.6329 | 841.3071 | 37.7500 | 15.8750 | 100.0000% | 98.8542% | 19.8601 |
| RL1_scratch72 | 831.7130 [825.6549, 837.7712] | 240.9537 | 349.8056 | 590.7593 | 841.7498 | 48.6250 | 17.0000 | 100.0000% | 98.8542% | 19.4284 |
| RL1_online24 | 838.2399 [831.7448, 844.7350] | 245.4482 | 347.3436 | 592.7917 | 839.0503 | 54.8750 | 16.7500 | 100.0000% | 98.8542% | 19.2112 |
| RL1_offline_only | 854.1555 [844.2151, 864.0959] | 236.2986 | 381.5582 | 617.8568 | 855.3951 | 58.3750 | 18.7500 | 100.0000% | 98.8628% | 20.3932 |
| BC_MPC_student | 804.4712 [791.5890, 817.3533] | 222.8255 | 358.8201 | 581.6456 | 828.8539 | 22.0000 | 14.0000 | 100.0000% | 98.8455% | 19.8056 |
| BC_MPC_student_L0 | 807.6156 [796.1025, 819.1288] | 225.1393 | 357.3370 | 582.4763 | 828.8502 | 27.3750 | 14.3750 | 100.0000% | 98.8455% | 19.6621 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition | MPC live | RL live | BC live | Dropout live | BC1 Y | RL1 Y |
|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | -13.2209 [-21.0869, -5.3549] | +5.3187 [+3.0752, +7.5622] | +5.4414 [+2.8804, +8.0024] | 716.80143 | 771.29273 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | -2.8772 [-11.4408, +5.6865] | +7.4880 [+4.7202, +10.2557] | +0.4448 [-0.9598, +1.8494] | 621.28184 | 680.85023 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | -23.5646 [-31.9102, -15.2189] | +3.1494 [-0.1967, +6.4955] | +10.4381 [+4.2012, +16.6750] | 812.32103 | 861.73522 |
| launch | +8.4014 [+5.8533, +10.9494] | -10.7699 [-19.2010, -2.3388] | +8.0674 [+4.7526, +11.3822] | +4.7813 [+3.3861, +6.1765] | 706.22763 | 761.76513 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | -1.2371 [-11.9190, +9.4448] | +10.4670 [+7.3858, +13.5481] | +0.5955 [-1.4157, +2.6067] | 610.67785 | 671.35402 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | -20.3027 [-27.8522, -12.7533] | +5.6679 [+0.6897, +10.6461] | +8.9671 [+4.5198, +13.4144] | 801.77741 | 852.17624 |
| fixed | +0.0000 [+0.0000, +0.0000] | -5.1886 [-16.6251, +6.2479] | -8.1930 [-10.9394, -5.4466] | +2.8900 [+2.1179, +3.6621] | 818.18281 | 868.72794 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +49.8285 [+43.2082, +56.4488] | -10.3440 [-14.7484, -5.9396] | +5.7989 [+3.5623, +8.0355] | 698.92004 | 718.08777 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | -60.2057 [-77.3312, -43.0802] | -6.0420 [-9.2597, -2.8243] | -0.0189 [-2.0494, +2.0115] | 937.44557 | 1019.36810 |
| split | +0.0000 [+0.0000, +0.0000] | -5.1283 [-16.6213, +6.3648] | -8.1930 [-10.9394, -5.4466] | +2.9494 [+2.1866, +3.7122] | 818.18281 | 868.85645 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +50.1578 [+43.4679, +56.8477] | -10.3440 [-14.7484, -5.9396] | +5.9178 [+3.6391, +8.1964] | 698.92004 | 718.13613 |
| split H600 | +0.0000 [+0.0000, +0.0000] | -60.4144 [-77.5677, -43.2610] | -6.0420 [-9.2597, -2.8243] | -0.0189 [-2.0494, +2.0115] | 937.44557 | 1019.57676 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 762.37077 | 762.42970 | +0.0589 [-2.5511, +2.6689] | -11.5352 [-17.9671, -5.1032] |
| BC_MPC_student | 709.17704 | 714.95623 | +5.7792 [+2.5789, +8.9795] | -0.8328 [-3.8161, +2.1505] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid had no positive gain to remove (-11.47624 to -11.53517 s/pax).

BC_MPC_student lost its positive gain after shuffling (+4.94637 to -0.83281 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 35.26960 | 7.87439 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 44.62969 | 10.98682 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 8.95508 | 11.35998 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 6.14480 | 6.76193 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 47.22708 | 9.10929 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 58.44094 | 12.82385 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 11.72565 | 11.32908 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 10.43094 | 6.71354 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 33.17101 | 10.49450 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 35.82279 | 21.93854 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 7.31608 | 11.84057 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 20.19147 | 18.80069 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 39.01671 | 11.87355 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 50.33125 | 23.29184 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 7.92459 | 11.13267 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 21.28079 | 18.85486 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | 0.84844 | 0.73368 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 1.46031 | -0.71057 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | 1.33848 | 1.53707 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.51449 | 0.85292 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 2.81374 | -0.10503 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.57418 | -0.38109 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 1.05156 | 1.81771 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.13660 | 0.83729 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | -1.06500 | 8.52373 | 0.00000 | 0.02894 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 2.14290 | 2.21476 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 1.11719 | 1.47208 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.85833 | 2.88490 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -1.67459 | 8.38281 | 0.00000 | 0.02894 |
| BC | (600, 'sigma_120', 0.5, 1.0) | 1.81055 | 0.83759 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.91840 | 1.24986 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.95794 | 2.60816 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

As a post-fit diagnostic, we recomputed the core residual at the selected final RL1 offline weights on the behavior archive. The residual averaged -28.20235 s/pax with SD 25.44320. It was negative on 84.728% of decisions. The 12,634 reference actions had a mean target of -29.48425 and the remaining actions -26.37646 s/pax. The reference prediction is always zero.

RL1 Panel A stressed starts use first-decision mean values plus measured initial costs. Mean signed error was -24.81291 s/pax. Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference action and the reference share a restored prefix, traffic tape and greedy continuation. RL1 predicted lower costs for 48 of 128 alternatives. Observed outcomes included 43 beneficial alternatives and 76 harmful outside ±0.05 s/pax. Coverage was 92.969%. Mean two-action regret was 0.504472 s/pax. Audit time was 11.05 s including 8 full episodes, 8 prefix replays and 256 suffixes.

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The deadline column counts requests exceeding one simulation second.

| Controller | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.405832 | 0.416978 | 0.988297 | 1.220489 | 1.327583 | 0 |
| one_move_MPC | 0.356138 | 0.267927 | 0.396601 | 0.538865 | 0.569618 | 0 |
| BC_MPC_student_L0 | 1.224114 | 0.408687 | 0.644579 | 0.769718 | 1.062288 | 0 |
| BC_MPC_student | 0.635689 | 0.386382 | 0.624201 | 0.696763 | 1.011113 | 0 |
| RL1_hybrid | 0.538901 | 0.377837 | 0.616779 | 0.688740 | 0.740415 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions. The original six-policy check and the additional restricted student check have separate ledgers.

| Group | Exact | Visit differences | Passenger differences | Max abs ΔY | Premature | Missed | Teleports | Warnings | Metric differences | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| Original six arms | 48/48 | 0/53760 | 0/215040 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 14.06 |
| BC restricted | 8/8 | 0/8960 | 0/35840 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 2.61 |

The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denial counts. Native stop and trip outputs are also reconciled independently.

The 3,888 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

The fixed nonlearned comparisons share the seed-42 runs from this replication after checking the manifest, forecast, layout and donor. Every learned policy, native comparison and CPU benchmark ran separately for this seed.

## Training seed 44

### Decision scorecard

| Pair | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 48/48 exact, 0 fast violations, 7/7 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | PASS | A, B +6.501368, +6.557503 |
| RL | Numerical 80% retention | FAIL | Pooled, H360, H600 margins +13.855563, +28.968820, -1.257695 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 +15.995332 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -19.952281 |
| RL | Best low-compute rival | FAIL | BC_MPC_student minus RL1 -18.952334 |
| RL | Engineering margin | FAIL | RL1 loss +19.952281, p99 0.481219 vs 0.996964 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +18.952334 vs BC_MPC_student |
| RL | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.014468 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 25.456055 s/pax vs BC_MPC_student at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| RL | Background harm | FAIL | 32.041042 s/pax vs BC_MPC_student at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Start value | PASS | MAPE 1.2886% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 60.2381%, 122/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 48/48 + 8/8 exact, 0 fast violations, 7/7 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +2.064907, +1.996712 |
| BC | Numerical 80% retention | PASS | Pooled, H360, H600 margins +1.254326, +0.470383, +2.038268 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -0.571660 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.999947 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +0.388165 |
| BC | Engineering margin | PASS | BC1 loss +0.999947, p99 0.494517 vs 0.996964 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -0.388165 vs one_move_MPC |
| BC | CPU measurement | PASS | 5 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.043403 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| BC | Core harm | PASS | 2.661263 s/pax vs L_MPC_matched at (360, 'sigma_75', 0.5, 0.6), limit 5 |
| BC | Background harm | PASS | 4.981047 s/pax vs L_MPC_matched at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | 321.450% | 457.110% | 46.861% | +24.36334 | +2.91313 | +14.12601 | +19.95228 |
| BC | 101.858% | 86.123% | 133.707% | +0.91238 | +0.45654 | +0.08688 | +0.99995 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The training pool had run for 442.61 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Updates | Wall s |
|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 826.93970 | 32.3809 | 10000 | 159.68 |
| RL0_hybrid | 0.05 | 853.81681 | 35.4079 | 10000 | 159.95 |
| RL1_hybrid | 0.01 | 822.73937 | 35.5643 | 10000 | 158.15 |
| RL1_hybrid | 0.05 | 854.88369 | 35.6814 | 10000 | 153.78 |
| RL1_hybrid_plain | 0.01 | 820.48413 | 29.6881 | 10000 | 130.94 |
| RL1_hybrid_plain | 0.05 | 820.89378 | 29.4909 | 10000 | 127.96 |
| RL_drop | 0.01 | 897.45068 | 34.4134 | 10000 | 129.52 |
| RL_drop | 0.05 | 911.47636 | 37.2956 | 10000 | 130.99 |
| BC_MPC_student | BC | 783.50574 | — | 10000 | 105.27 |
| BC_MPC_student_L0 | BC | 786.41407 | — | 10000 | 103.07 |


| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 826.93970 | 1 | 806.93553 | 24 | 10752 | 53 | 900 | 36.71 |
| RL1_hybrid | 0.01 | 822.73937 | 1 | 799.86819 | 24 | 10752 | 61 | 900 | 36.29 |
| RL1_hybrid_plain | 0.01 | 820.48413 | 1 | 811.99435 | 24 | 10752 | 43 | 900 | 36.22 |
| RL_drop | 0.01 | 897.45068 | 1 | 800.87422 | 24 | 10752 | 60 | 900 | 56.94 |
| RL1_scratch72 | none | 800.87422 | 1 | 800.36678 | 72 | 32256 | 61 | 2700 | 254.46 |
| RL1_online24 | none | 800.87422 | 1 | 792.68591 | 24 | 10752 | 61 | 900 | 112.39 |


| Frozen checkpoint | SHA-256 |
|---|---|
| RL0_hybrid | d75f2a291651a8c3e825bb455bc967067b861b3d316b9f774eadaf9e2d47e8a8 |
| RL1_hybrid | e79c9383da4a5595a32cd9b5c5e64b7e157e67bbfc9ab4b1eb1cb0d1e4c29b92 |
| RL1_hybrid_plain | 0047c2ef4f5e9fcc7e9c8c810ae067d986b5974ca0dd6ef180da285d50ca8c64 |
| RL_drop | aa9381b32c15436f4533f1e0ba2b0392b4e701ba2409505eb2f45b1210e7cfd5 |
| RL1_scratch72 | 7895de3cf1183052a79d98f3be0764f5d4fb9c6a13a0f715922189222d296b55 |
| RL1_online24 | d49a771755108bd3f351b1ba882c50343323c1c5958d55f1debfe95630951b40 |
| RL1_offline_only | b588c10414ba689ec142c62c050b09f0f4093e7cc693e3916e6aed7c40808c09 |
| BC_MPC_student | c6e3e45d08e470d2890155b4d5458bb11dcd4550a0d79de2377bfa92c9da7acb |
| BC_MPC_student_L0 | cd0c605a17f8696df4a8435e254a70c21b304e3f229a707e48ba86c721f38375 |

### Paired differences in seconds per passenger


| Contrast | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +6.5294 [+3.9763, +9.0826] | +6.5014 [-0.8266, +13.8293] | +6.5575 [+5.3755, +7.7395] | +18.4464 [+14.1784, +22.7143] | +35.1143 [+30.0585, +40.1700] | +1.7785 [-4.8378, +8.3947] |
| BC live | +2.0308 [+1.1770, +2.8847] | +2.0649 [+0.3925, +3.7373] | +1.9967 [+0.1642, +3.8292] | +5.8451 [+3.0705, +8.6197] | +6.6158 [+4.6204, +8.6113] | +5.0744 [+0.2258, +9.9230] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| Prior gain | +11.0140 [+8.7282, +13.2998] | +10.3836 [+5.0428, +15.7243] | +11.6444 [+8.0446, +15.2443] | +24.1393 [+20.9956, +27.2829] | +42.9177 [+37.6163, +48.2191] | +5.3609 [+1.5900, +9.1317] |
| Online gain | +22.2579 [+20.4941, +24.0217] | +23.3005 [+19.6937, +26.9072] | +21.2153 [+18.7762, +23.6544] | +29.1816 [+25.9148, +32.4484] | +31.8542 [+26.6333, +37.0751] | +26.5090 [+22.7064, +30.3115] |
| Warm vs 24 | -7.6439 [-11.0393, -4.2486] | -7.4795 [-16.5713, +1.6123] | -7.8084 [-11.6299, -3.9869] | -5.4190 [-7.6646, -3.1734] | -1.6582 [-4.8968, +1.5804] | -9.1798 [-15.1731, -3.1865] |
| Warm vs 72 | -2.3802 [-7.0194, +2.2590] | -1.3697 [-12.6327, +9.8934] | -3.3907 [-10.3316, +3.5502] | -5.0282 [-9.5346, -0.5219] | -0.5478 [-1.9717, +0.8761] | -9.5087 [-19.2457, +0.2283] |
| L0_MPC_matched minus RL1 | -17.8339 [-20.3493, -15.3185] | -17.4138 [-22.1912, -12.6364] | -18.2540 [-23.6823, -12.8257] | -14.2040 [-18.9401, -9.4680] | -8.2868 [-12.4416, -4.1321] | -20.1212 [-29.2775, -10.9649] |
| L_MPC_matched minus RL1 | -19.9523 [-22.7404, -17.1641] | -19.3864 [-23.7702, -15.0027] | -20.5181 [-27.1763, -13.8599] | -19.9425 [-25.1201, -14.7650] | -15.9686 [-19.9425, -11.9948] | -23.9164 [-33.8390, -13.9938] |
| one_move_MPC minus RL1 | -18.5642 [-21.0976, -16.0308] | -18.1715 [-22.3664, -13.9765] | -18.9569 [-24.9245, -12.9892] | -19.3295 [-24.7016, -13.9575] | -15.9905 [-19.8233, -12.1577] | -22.6686 [-32.1782, -13.1590] |
| BC_MPC_student minus RL1 | -18.9523 [-21.5601, -16.3446] | -18.7270 [-23.8209, -13.6331] | -19.1777 [-24.7626, -13.5928] | -18.5134 [-23.7693, -13.2574] | -15.1698 [-18.9059, -11.4338] | -21.8569 [-30.6607, -13.0531] |
| own_skip6 minus RL1 | -3.1232 [-8.1084, +1.8619] | -1.8561 [-13.1083, +9.3962] | -4.3904 [-12.9118, +4.1311] | -7.8423 [-11.7956, -3.8890] | -3.4096 [-5.7372, -1.0820] | -12.2750 [-20.9511, -3.5989] |
| L0_MPC_matched minus BC1 | +1.1184 [+0.6382, +1.5987] | +1.3132 [+0.9390, +1.6874] | +0.9237 [-0.3227, +2.1700] | +4.3093 [+2.2024, +6.4163] | +6.8830 [+3.7812, +9.9848] | +1.7357 [-2.8136, +6.2850] |
| L_MPC_matched minus BC1 | -0.9999 [-1.7035, -0.2964] | -0.6594 [-1.7869, +0.4680] | -1.3405 [-2.7999, +0.1190] | -1.4291 [-4.0148, +1.1565] | -0.7988 [-2.6068, +1.0092] | -2.0595 [-7.3170, +3.1979] |
| one_move_MPC minus BC1 | +0.3882 [-0.1782, +0.9545] | +0.5555 [-0.8588, +1.9699] | +0.2208 [-0.5015, +0.9431] | -0.8162 [-3.1227, +1.4904] | -0.8206 [-2.3952, +0.7539] | -0.8117 [-5.2720, +3.6485] |
| own_skip6 minus BC1 | +15.8291 [+12.2471, +19.4111] | +16.8709 [+8.5737, +25.1681] | +14.7873 [+9.1053, +20.4693] | +10.6711 [+5.1859, +16.1563] | +11.7603 [+7.9801, +15.5405] | +9.5819 [+1.8274, +17.3364] |
| Restricted MPC minus RL0 | -24.3633 [-27.0978, -21.6289] | -23.9152 [-29.3392, -18.4912] | -24.8115 [-30.5063, -19.1168] | -32.6504 [-39.3291, -25.9717] | -43.4011 [-46.7596, -40.0426] | -21.8997 [-33.4143, -10.3850] |
| Restricted MPC minus BC0 | -0.9124 [-1.7268, -0.0979] | -0.7517 [-2.4726, +0.9692] | -1.0731 [-2.6452, +0.4991] | -1.5358 [-2.8731, -0.1984] | +0.2672 [-1.6405, +2.1748] | -3.3387 [-7.6559, +0.9784] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | +4.1577 [+2.1350, +6.1803] | +4.6278 [-1.1189, +10.3746] | +3.6875 [+3.4354, +3.9397] | +10.4666 [+7.7386, +13.1947] | +22.2541 [+19.1367, +25.3714] | -1.3208 [-5.3420, +2.7004] |
| Retention margin | +4.8347 [+2.3094, +7.3601] | +4.9233 [-2.2030, +12.0495] | +4.7462 [+2.9943, +6.4982] | +13.8556 [+10.4977, +17.2135] | +28.9688 [+24.6316, +33.3060] | -1.2577 [-7.2531, +4.7377] |
| BC live W + V | +1.4716 [+0.7454, +2.1978] | +1.4856 [+0.3946, +2.5765] | +1.4577 [-0.3496, +3.2649] | +2.9769 [+1.1134, +4.8404] | +4.2604 [+3.0269, +5.4939] | +1.6934 [-1.1177, +4.5046] |
| BC retention margin | +0.3361 [-0.3842, +1.0564] | +0.4868 [-1.4243, +2.3979] | +0.1854 [-0.5764, +0.9472] | +1.2543 [-1.0410, +3.5497] | +0.4704 [-1.2331, +2.1739] | +2.0383 [-2.3332, +6.4097] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm | A mean Y | B mean Y | Stressed Y |
|---|---|---|---|
| zero | 786.53185 | 791.21787 | 745.82954 |
| own_line_h_H | 794.05881 | 795.35186 | 722.78710 |
| own_skip6 | 789.55022 | 790.79984 | 720.09583 |
| corridor_merge_pacing | 820.71594 | 822.90231 | 733.61245 |
| analytic_optimal_hold | 781.41079 | 784.83396 | 729.53301 |
| L0_MPC_matched | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_matched | 772.01986 | 774.67209 | 707.99560 |
| L0_MPC_tuned | 773.99250 | 776.93620 | 713.73409 |
| L_MPC_tuned | 772.01986 | 774.67209 | 707.99560 |
| one_move_MPC | 773.23484 | 776.23334 | 708.60857 |
| RL0_hybrid | 797.90767 | 801.74772 | 746.38447 |
| RL1_hybrid | 791.40630 | 795.19021 | 727.93812 |
| RL1_hybrid_plain | 801.78985 | 806.83463 | 752.07740 |
| RL_drop_L0 | 789.55022 | 790.79984 | 720.09583 |
| RL_drop_L1 | 789.55022 | 790.79984 | 720.09583 |
| RL1_scratch72 | 790.03662 | 791.79952 | 722.90987 |
| RL1_online24 | 783.92682 | 787.38186 | 722.51911 |
| RL1_offline_only | 814.70677 | 816.40554 | 757.11970 |
| BC_MPC_student | 772.67930 | 776.01255 | 709.42475 |
| BC_MPC_student_L0 | 774.74421 | 778.00926 | 715.26986 |

#### Broad

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 788.8749 [784.9909, 792.7588] | 200.5937 | 387.6874 | 588.2811 | 817.0314 | 22.3281 | 21.8750 | 100.0000% | 98.7412% | 24.1578 |
| own_line_h_H | 794.7053 [790.1379, 799.2728] | 188.6198 | 417.4658 | 606.0856 | 830.7754 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.6288 |
| own_skip6 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| corridor_merge_pacing | 821.8091 [814.4711, 829.1471] | 179.2353 | 463.3386 | 642.5739 | 861.0930 | 1.5938 | 23.8047 | 100.0000% | 98.7506% | 27.3380 |
| analytic_optimal_hold | 783.1224 [779.5004, 786.7444] | 197.2623 | 388.5979 | 585.8601 | 816.3713 | 15.6328 | 21.4141 | 100.0000% | 98.7412% | 24.2627 |
| L0_MPC_matched | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_matched | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| L0_MPC_tuned | 775.4643 [772.2443, 778.6844] | 189.6338 | 396.1967 | 585.8305 | 814.3759 | 9.4531 | 22.4766 | 100.0000% | 98.7419% | 24.6698 |
| L_MPC_tuned | 773.3460 [770.1948, 776.4972] | 189.0107 | 395.3245 | 584.3353 | 814.5317 | 7.2500 | 22.2500 | 100.0000% | 98.7410% | 24.6562 |
| one_move_MPC | 774.7341 [771.5724, 777.8958] | 190.2897 | 394.1546 | 584.4443 | 816.5399 | 6.4375 | 22.6406 | 100.0000% | 98.7419% | 24.7036 |
| RL0_hybrid | 799.8277 [795.5609, 804.0945] | 194.2956 | 411.2365 | 605.5321 | 833.5561 | 19.1016 | 24.1328 | 100.0000% | 98.7459% | 25.2523 |
| RL1_hybrid | 793.2983 [789.9558, 796.6407] | 191.9239 | 409.4506 | 601.3744 | 831.2887 | 9.2734 | 32.7266 | 100.0000% | 98.7430% | 25.1159 |
| RL1_hybrid_plain | 804.3122 [799.8615, 808.7630] | 197.5502 | 409.2119 | 606.7621 | 833.8799 | 26.2109 | 27.7891 | 100.0000% | 98.7412% | 25.0754 |
| RL_drop_L0 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.0010 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.2978 |
| RL_drop_L1 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| RL1_scratch72 | 790.9181 [786.4064, 795.4297] | 189.2686 | 412.3810 | 601.6495 | 826.2932 | 6.4375 | 22.5234 | 100.0000% | 98.7448% | 25.2807 |
| RL1_online24 | 785.6543 [781.6651, 789.6436] | 191.5792 | 402.4959 | 594.0751 | 825.6489 | 8.3438 | 22.5703 | 100.0000% | 98.7448% | 25.0191 |
| RL1_offline_only | 815.5562 [811.8264, 819.2859] | 193.6721 | 428.2119 | 621.8840 | 836.8273 | 19.0703 | 29.0547 | 100.0000% | 98.7448% | 25.6235 |
| BC_MPC_student | 774.3459 [770.8893, 777.8025] | 189.4673 | 395.4114 | 584.8787 | 814.9035 | 7.5547 | 21.6016 | 100.0000% | 98.7383% | 24.6045 |
| BC_MPC_student_L0 | 776.3767 [772.9493, 779.8042] | 190.0264 | 396.3239 | 586.3503 | 814.5721 | 9.7578 | 22.0938 | 100.0000% | 98.7419% | 24.6430 |

#### H360

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 653.4192 [645.6281, 661.2102] | 150.9892 | 351.4407 | 502.4300 | 666.4298 | 159.0000 | 150.0000 | 100.0000% | 99.4167% | 31.9849 |
| own_line_h_H | 629.4330 [625.1078, 633.7582] | 131.9753 | 365.4825 | 497.4578 | 669.9606 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 33.3619 |
| own_skip6 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| corridor_merge_pacing | 638.7576 [631.9546, 645.5606] | 115.3846 | 407.9884 | 523.3730 | 705.1592 | 9.2500 | 165.0000 | 100.0000% | 99.4167% | 35.8980 |
| analytic_optimal_hold | 633.2789 [627.7896, 638.7682] | 142.3507 | 348.5776 | 490.9282 | 664.4816 | 96.7500 | 145.7500 | 100.0000% | 99.4167% | 32.0682 |
| L0_MPC_matched | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_matched | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| L0_MPC_tuned | 621.0124 [615.4399, 626.5849] | 131.7834 | 357.4456 | 489.2290 | 661.6292 | 64.8750 | 152.1250 | 100.0000% | 99.4167% | 32.6168 |
| L_MPC_tuned | 613.3306 [609.7253, 616.9358] | 129.1008 | 355.1289 | 484.2298 | 662.7327 | 41.5000 | 151.8750 | 100.0000% | 99.4167% | 32.6168 |
| one_move_MPC | 613.3088 [610.1627, 616.4548] | 129.7091 | 353.8905 | 483.5996 | 665.3224 | 31.8750 | 153.3750 | 100.0000% | 99.4167% | 32.7814 |
| RL0_hybrid | 664.4135 [657.3111, 671.5159] | 143.9800 | 376.4534 | 520.4334 | 678.7383 | 154.3750 | 166.6250 | 100.0000% | 99.4167% | 33.3627 |
| RL1_hybrid | 629.2992 [625.1319, 633.4666] | 131.1198 | 367.0595 | 498.1794 | 693.0060 | 54.6250 | 213.8750 | 100.0000% | 99.4167% | 33.3742 |
| RL1_hybrid_plain | 672.2169 [665.4943, 678.9395] | 148.3070 | 375.6030 | 523.9100 | 685.9933 | 191.7500 | 187.5000 | 100.0000% | 99.4167% | 33.3683 |
| RL_drop_L0 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| RL_drop_L1 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| RL1_scratch72 | 628.7514 [624.7228, 632.7801] | 133.6709 | 361.4096 | 495.0805 | 667.6153 | 48.5000 | 151.6250 | 100.0000% | 99.4167% | 32.9293 |
| RL1_online24 | 627.6410 [623.4434, 631.8387] | 135.0630 | 357.5151 | 492.5780 | 667.3551 | 53.5000 | 151.8750 | 100.0000% | 99.4167% | 32.7590 |
| RL1_offline_only | 661.1534 [653.9267, 668.3801] | 136.2768 | 388.5999 | 524.8766 | 709.7789 | 117.7500 | 198.2500 | 100.0000% | 99.4167% | 34.4534 |
| BC_MPC_student | 614.1294 [610.5852, 617.6735] | 129.2837 | 355.5620 | 484.8457 | 660.9650 | 43.2500 | 147.2500 | 100.0000% | 99.4167% | 32.5845 |
| BC_MPC_student_L0 | 620.7452 [615.5987, 625.8917] | 131.6391 | 357.4670 | 489.1061 | 660.6680 | 62.2500 | 150.1250 | 100.0000% | 99.4167% | 32.6075 |

#### H600

| Arm | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 838.2399 [831.7448, 844.7350] | 245.4482 | 347.3436 | 592.7917 | 839.0503 | 54.8750 | 16.7500 | 100.0000% | 98.8542% | 19.2112 |
| own_line_h_H | 816.1411 [805.5181, 826.7642] | 223.3560 | 369.4292 | 592.7852 | 840.3896 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.2271 |
| own_skip6 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| corridor_merge_pacing | 828.4673 [818.0603, 838.8743] | 209.2477 | 409.9720 | 619.2197 | 866.8321 | 8.7500 | 13.0000 | 100.0000% | 98.8542% | 21.6188 |
| analytic_optimal_hold | 825.7871 [818.6313, 832.9429] | 238.9685 | 347.8501 | 586.8186 | 837.2339 | 44.3750 | 15.6250 | 100.0000% | 98.8542% | 19.3406 |
| L0_MPC_matched | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_matched | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| L0_MPC_tuned | 806.4558 [793.6004, 819.3112] | 224.5627 | 357.3304 | 581.8931 | 828.0163 | 27.5000 | 15.5000 | 100.0000% | 98.8455% | 19.6592 |
| L_MPC_tuned | 802.6606 [789.2458, 816.0754] | 222.3021 | 358.0564 | 580.3585 | 829.1879 | 22.6250 | 15.0000 | 100.0000% | 98.8455% | 19.7772 |
| one_move_MPC | 803.9084 [790.9097, 816.9071] | 223.1068 | 357.6949 | 580.8016 | 834.0562 | 20.6250 | 15.5000 | 100.0000% | 98.8455% | 19.9116 |
| RL0_hybrid | 828.3555 [820.1294, 836.5815] | 234.3389 | 359.6777 | 594.0166 | 846.7780 | 37.6250 | 15.8750 | 100.0000% | 98.8628% | 19.7439 |
| RL1_hybrid | 826.5770 [819.7041, 833.4499] | 231.2396 | 364.0977 | 595.3374 | 846.5702 | 35.6250 | 21.1250 | 100.0000% | 98.8542% | 19.9256 |
| RL1_hybrid_plain | 831.9379 [826.5352, 837.3405] | 234.9546 | 362.0286 | 596.9833 | 853.5614 | 43.0000 | 21.7500 | 100.0000% | 98.8542% | 19.8728 |
| RL_drop_L0 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| RL_drop_L1 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| RL1_scratch72 | 817.0683 [805.5721, 828.5645] | 224.9507 | 367.1669 | 592.1176 | 837.9741 | 19.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0569 |
| RL1_online24 | 817.3972 [808.4812, 826.3132] | 229.5051 | 358.3869 | 587.8921 | 837.9005 | 24.1250 | 15.3750 | 100.0000% | 98.8542% | 19.8181 |
| RL1_offline_only | 853.0860 [844.1950, 861.9770] | 237.4593 | 378.1674 | 615.6267 | 850.2932 | 59.2500 | 17.8750 | 100.0000% | 98.8542% | 20.1059 |
| BC_MPC_student | 804.7201 [792.3253, 817.1149] | 223.0283 | 358.6636 | 581.6919 | 828.8184 | 22.2500 | 14.0000 | 100.0000% | 98.8455% | 19.7785 |
| BC_MPC_student_L0 | 809.7945 [799.0114, 820.5777] | 226.4092 | 356.9760 | 583.3853 | 827.8635 | 29.7500 | 14.2500 | 100.0000% | 98.8455% | 19.6186 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition | MPC live | RL live | BC live | Dropout live | BC1 Y | RL1 Y |
|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | +19.1999 [+14.5244, +23.8753] | +5.9334 [+3.4504, +8.4164] | +0.0000 [+0.0000, +0.0000] | 717.12201 | 734.69156 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | +34.4703 [+29.6469, +39.2937] | +6.5185 [+4.5331, +8.5039] | +0.0000 [+0.0000, +0.0000] | 622.03484 | 637.56645 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +3.9294 [-2.4818, +10.3407] | +5.3483 [+1.7759, +8.9207] | +0.0000 [+0.0000, +0.0000] | 812.20918 | 831.81667 |
| launch | +8.4014 [+5.8533, +10.9494] | +19.7718 [+15.4681, +24.0754] | +8.9305 [+5.1283, +12.7328] | +0.0000 [+0.0000, +0.0000] | 706.68990 | 726.22366 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | +33.2753 [+28.1163, +38.4344] | +10.3665 [+7.4627, +13.2703] | +0.0000 [+0.0000, +0.0000] | 611.01605 | 630.28332 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +6.2682 [-0.2618, +12.7983] | +7.4946 [+1.8073, +13.1819] | +0.0000 [+0.0000, +0.0000] | 802.36374 | 822.16400 |
| fixed | +0.0000 [+0.0000, +0.0000] | +55.9242 [+44.2493, +67.5991] | -4.9920 [-7.2231, -2.7610] | +0.0000 [+0.0000, +0.0000] | 814.56439 | 822.43357 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +35.8379 [+27.3007, +44.3751] | -6.0600 [-9.8020, -2.3180] | +0.0000 [+0.0000, +0.0000] | 692.65145 | 695.52320 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +76.0105 [+58.7764, +93.2446] | -3.9240 [-9.2198, +1.3718] | +0.0000 [+0.0000, +0.0000] | 936.47734 | 949.34395 |
| split | +0.0000 [+0.0000, +0.0000] | +56.1194 [+44.4317, +67.8071] | -4.9997 [-7.2299, -2.7695] | +0.0000 [+0.0000, +0.0000] | 814.57207 | 822.43357 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +35.9959 [+27.4145, +44.5773] | -6.0754 [-9.8170, -2.3337] | +0.0000 [+0.0000, +0.0000] | 692.66680 | 695.52320 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +76.2429 [+58.9852, +93.5006] | -3.9240 [-9.2198, +1.3718] | +0.0000 [+0.0000, +0.0000] | 936.47734 | 949.34395 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 727.93812 | 730.38914 | +2.4510 [+0.0297, +4.8723] | +15.9953 [+13.0652, +18.9255] |
| BC_MPC_student | 709.42475 | 715.84152 | +6.4168 [+2.8319, +10.0016] | -0.5717 [-2.7804, +1.6371] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid retained a positive gain after shuffling (+18.44635 to +15.99533 s/pax).

BC_MPC_student lost its positive gain after shuffling (+5.84512 to -0.57166 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 16.41406 | 19.99965 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 17.18055 | 31.92391 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 19.43743 | 14.65747 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 23.02410 | 22.05458 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 17.88398 | 20.57543 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 15.99047 | 32.04104 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 24.33678 | 15.14705 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 22.73074 | 21.29552 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 25.26519 | 9.73741 | 0.00000 | 0.01447 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 23.24974 | 19.42101 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 13.14355 | 7.63310 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 19.61549 | 16.25052 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 25.45605 | 9.75506 | 0.00000 | 0.01447 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 23.91641 | 18.55391 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 14.26161 | 7.27922 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 18.95977 | 15.58142 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | 0.37539 | -0.27986 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 1.14281 | -0.99656 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | 1.02773 | 0.17300 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.33125 | 0.52286 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 2.66126 | -0.94167 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.82063 | -0.66417 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.93711 | 0.45052 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.14031 | 0.51609 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | 0.35308 | 4.61458 | 0.00000 | 0.04340 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 2.18939 | 1.65885 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 1.33051 | 1.26157 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.25749 | 1.85130 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.40441 | 4.98105 | 0.00000 | 0.04340 |
| BC | (600, 'sigma_120', 0.5, 1.0) | 2.05951 | 0.80208 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 1.70226 | 1.17405 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.63112 | 1.73620 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

As a post-fit diagnostic, we recomputed the core residual at the selected final RL1 offline weights on the behavior archive. The residual averaged -26.77681 s/pax with SD 29.86019. It was negative on 80.185% of decisions. The 12,634 reference actions had a mean target of -27.93151 and the remaining actions -25.13212 s/pax. The reference prediction is always zero.

RL1 Panel A stressed starts use first-decision mean values plus measured initial costs. Mean signed error was -1.04762 s/pax. Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference action and the reference share a restored prefix, traffic tape and greedy continuation. RL1 predicted lower costs for 36 of 128 alternatives. Observed outcomes included 42 beneficial alternatives and 80 harmful outside ±0.05 s/pax. Coverage was 95.312%. Mean two-action regret was 0.360702 s/pax. Audit time was 12.32 s including 8 full episodes, 8 prefix replays and 256 suffixes.

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The deadline column counts requests exceeding one simulation second.

| Controller | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.401206 | 0.376814 | 0.948807 | 0.996964 | 1.566381 | 0 |
| one_move_MPC | 0.389207 | 0.257115 | 0.342581 | 0.375551 | 0.481322 | 0 |
| BC_MPC_student_L0 | 1.073861 | 0.394417 | 0.463093 | 0.506247 | 0.914061 | 0 |
| BC_MPC_student | 0.680629 | 0.377982 | 0.455974 | 0.494517 | 0.589290 | 0 |
| RL1_hybrid | 0.553405 | 0.370025 | 0.448951 | 0.481219 | 0.543690 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions. The original six-policy check and the additional restricted student check have separate ledgers.

| Group | Exact | Visit differences | Passenger differences | Max abs ΔY | Premature | Missed | Teleports | Warnings | Metric differences | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| Original six arms | 48/48 | 0/53760 | 0/215040 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 9.56 |
| BC restricted | 8/8 | 0/8960 | 0/35840 | 0.000000000 | 0 | 0 | 0 | 0 | 0 | 2.65 |

The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denial counts. Native stop and trip outputs are also reconciled independently.

The 3,888 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

The fixed nonlearned comparisons share the seed-42 runs from this replication after checking the manifest, forecast, layout and donor. Every learned policy, native comparison and CPU benchmark ran separately for this seed.

### Merge correction audit

The initial seed-42 verification matched 47 of 48 episodes. On day 12001 at H360, a westbound bus leaving premerge one second later had priority in SUMO. FIFO admission in the original fast simulator changed 71 visits and 257 passenger records. The absolute welfare difference was 2.946250 s/pax. Two-bus fixtures with offsets from −6 to +6 s in each direction established the right-of-way rule. The pilot applies the rule to all single-berth runs, independently of forecast and policy. Legacy configurations retain their original admission order.

Replaying the original frozen checkpoints with corrected physics matched 48/48 episodes. The current study retains that physical correction and applies the revised learning and selection protocol above. Panel A was used to diagnose simulator parity and remains development evidence. The separate merge_audit.json retains the discrepancy, the matched replay and the original checkpoint digests.


### Reproduction

Run in the pinned LSTM-RL environment from the repository worktree.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42 43 44
```

Generated archives and checkpoints are under `diagnostics/artifacts/`. The JSON includes seed partition hashes, source hashes, training schedules, checkpoint digests, per-day results, comparisons, forks and gate decisions.

## 3-seed scorecard

Trajectory-only Architecture A is RL. The two search-distilled SetEncoders are BC. Expansion decisions are **RL HOLD** and **BC HOLD**. Each gate requires a pass for every training seed.

Entries show the mean ± sample SD over training seeds. Each seed has the same eight evaluation days. The day-paired intervals above capture a separate source of variation.

### Core cost in seconds per passenger

| Arm | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| zero | 788.8749 ± 0.0000 | 786.5319 ± 0.0000 | 791.2179 ± 0.0000 | 745.8295 ± 0.0000 | 653.4192 ± 0.0000 | 838.2399 ± 0.0000 |
| own_line_h_H | 794.7053 ± 0.0000 | 794.0588 ± 0.0000 | 795.3519 ± 0.0000 | 722.7871 ± 0.0000 | 629.4330 ± 0.0000 | 816.1411 ± 0.0000 |
| own_skip6 | 790.1750 ± 0.0000 | 789.5502 ± 0.0000 | 790.7998 ± 0.0000 | 720.0958 ± 0.0000 | 625.8896 ± 0.0000 | 814.3020 ± 0.0000 |
| corridor_merge_pacing | 821.8091 ± 0.0000 | 820.7159 ± 0.0000 | 822.9023 ± 0.0000 | 733.6124 ± 0.0000 | 638.7576 ± 0.0000 | 828.4673 ± 0.0000 |
| analytic_optimal_hold | 783.1224 ± 0.0000 | 781.4108 ± 0.0000 | 784.8340 ± 0.0000 | 729.5330 ± 0.0000 | 633.2789 ± 0.0000 | 825.7871 ± 0.0000 |
| L0_MPC_matched | 775.4643 ± 0.0000 | 773.9925 ± 0.0000 | 776.9362 ± 0.0000 | 713.7341 ± 0.0000 | 621.0124 ± 0.0000 | 806.4558 ± 0.0000 |
| L_MPC_matched | 773.3460 ± 0.0000 | 772.0199 ± 0.0000 | 774.6721 ± 0.0000 | 707.9956 ± 0.0000 | 613.3306 ± 0.0000 | 802.6606 ± 0.0000 |
| L0_MPC_tuned | 775.4643 ± 0.0000 | 773.9925 ± 0.0000 | 776.9362 ± 0.0000 | 713.7341 ± 0.0000 | 621.0124 ± 0.0000 | 806.4558 ± 0.0000 |
| L_MPC_tuned | 773.3460 ± 0.0000 | 772.0199 ± 0.0000 | 774.6721 ± 0.0000 | 707.9956 ± 0.0000 | 613.3306 ± 0.0000 | 802.6606 ± 0.0000 |
| one_move_MPC | 774.7341 ± 0.0000 | 773.2348 ± 0.0000 | 776.2333 ± 0.0000 | 708.6086 ± 0.0000 | 613.3088 ± 0.0000 | 803.9084 ± 0.0000 |
| RL0_hybrid | 807.1566 ± 6.6461 | 805.3088 ± 6.7543 | 809.0043 ± 6.5406 | 752.7373 ± 7.4473 | 669.6896 ± 5.1565 | 835.7851 ± 9.9951 |
| RL1_hybrid | 802.1074 ± 9.7415 | 800.1005 ± 9.9476 | 804.1143 ± 9.5527 | 748.7988 ± 18.3370 | 655.4742 ± 22.8913 | 842.1233 ± 13.8147 |
| RL1_hybrid_plain | 802.8278 ± 7.2237 | 800.8773 ± 6.8601 | 804.7783 ± 7.6136 | 748.3101 ± 6.1756 | 663.0918 ± 7.9440 | 833.5284 ± 9.7739 |
| RL_drop_L0 | 795.6896 ± 9.7013 | 794.1693 ± 9.7534 | 797.2098 ± 9.7319 | 739.0829 ± 16.7029 | 648.1330 ± 20.0734 | 830.0328 ± 13.6250 |
| RL_drop_L1 | 794.9114 ± 8.4276 | 793.3918 ± 8.5647 | 796.4310 ± 8.3939 | 736.5212 ± 14.3491 | 646.2100 ± 19.2132 | 826.8324 ± 11.5453 |
| RL1_scratch72 | 789.6621 ± 2.1308 | 788.2608 ± 3.0020 | 791.0634 ± 1.2597 | 727.1847 ± 7.3161 | 632.4243 ± 6.1734 | 821.9450 ± 8.4593 |
| RL1_online24 | 788.1438 ± 2.2163 | 786.4458 ± 2.4771 | 789.8418 ± 2.1354 | 729.8993 ± 13.8084 | 636.1574 ± 14.9496 | 823.6411 ± 12.6869 |
| RL1_offline_only | 816.5290 ± 4.6937 | 815.3766 ± 4.8101 | 817.6814 ± 4.5948 | 769.5387 ± 21.9445 | 687.6494 ± 41.6005 | 851.4279 ± 3.8355 |
| BC_MPC_student | 774.2443 ± 0.0903 | 772.6706 ± 0.1356 | 775.8180 ± 0.1936 | 709.2478 ± 0.1543 | 614.1585 ± 0.2912 | 804.3371 ± 0.4648 |
| BC_MPC_student_L0 | 777.6003 ± 2.5692 | 775.9137 ± 2.6044 | 779.2869 ± 2.5357 | 718.2152 ± 6.1212 | 624.8058 ± 7.1321 | 811.6245 ± 5.1727 |

### Paired differences in seconds per passenger

| Contrast | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| RL live | 5.0492 ± 4.2827 | 5.2083 ± 4.5118 | 4.8900 ± 4.0671 | 3.9386 ± 14.9819 | 14.2154 ± 18.9389 | -6.3382 ± 12.8392 |
| BC live | 3.3560 ± 2.6248 | 3.2431 ± 2.7325 | 3.4689 ± 2.5309 | 8.9674 ± 6.2026 | 10.6473 ± 6.8684 | 7.2875 ± 5.5885 |
| Tuned MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| Dropout live | 0.7781 ± 1.2750 | 0.7775 ± 1.2083 | 0.7788 ± 1.3431 | 2.5617 ± 2.4540 | 1.9230 ± 2.6535 | 3.2004 ± 5.0018 |
| Prior gain | 0.7204 ± 8.9762 | 0.7768 ± 8.3256 | 0.6641 ± 9.6759 | -0.4887 ± 22.9175 | 7.6175 ± 30.8312 | -8.5949 ± 17.5839 |
| Online gain | 14.4216 ± 12.6498 | 15.2761 ± 13.2454 | 13.5672 ± 12.0569 | 20.7399 ± 17.5788 | 32.1752 ± 31.5130 | 9.3046 ± 14.9066 |
| Warm vs 24 | -13.9636 ± 7.7905 | -13.6547 ± 7.5487 | -14.2725 ± 8.0328 | -18.8995 ± 14.8012 | -19.3168 ± 18.1719 | -18.4822 ± 11.6253 |
| Warm vs 72 | -12.4453 ± 9.6868 | -11.8397 ± 9.8795 | -13.0509 ± 9.5129 | -21.6141 ± 14.7091 | -23.0499 ± 19.6006 | -20.1783 ± 10.1641 |
| L0_MPC_matched minus RL1 | -26.6430 ± 9.7415 | -26.1080 ± 9.9476 | -27.1780 ± 9.5527 | -35.0647 ± 18.3370 | -34.4618 ± 22.8913 | -35.6675 ± 13.8147 |
| L_MPC_matched minus RL1 | -28.7614 ± 9.7415 | -28.0807 ± 9.9476 | -29.4422 ± 9.5527 | -40.8032 ± 18.3370 | -42.1436 ± 22.8913 | -39.4627 ± 13.8147 |
| one_move_MPC minus RL1 | -27.3733 ± 9.7415 | -26.8657 ± 9.9476 | -27.8809 ± 9.5527 | -40.1902 ± 18.3370 | -42.1655 ± 22.8913 | -38.2149 ± 13.8147 |
| BC_MPC_student minus RL1 | -27.8631 ± 9.8230 | -27.4299 ± 10.0423 | -28.2963 ± 9.6346 | -39.5510 ± 18.4850 | -41.3158 ± 22.9086 | -37.7862 ± 14.0705 |
| own_skip6 minus RL1 | -11.9323 ± 9.7415 | -10.5503 ± 9.9476 | -13.3144 ± 9.5527 | -28.7029 ± 18.3370 | -29.5846 ± 22.8913 | -27.8213 ± 13.8147 |
| L0_MPC_matched minus BC1 | 1.2201 ± 0.0903 | 1.3219 ± 0.1356 | 1.1182 ± 0.1936 | 4.4863 ± 0.1543 | 6.8539 ± 0.2912 | 2.1187 ± 0.4648 |
| L_MPC_matched minus BC1 | -0.8983 ± 0.0903 | -0.6507 ± 0.1356 | -1.1459 ± 0.1936 | -1.2522 ± 0.1543 | -0.8279 ± 0.2912 | -1.6765 ± 0.4648 |
| one_move_MPC minus BC1 | 0.4898 ± 0.0903 | 0.5643 ± 0.1356 | 0.4154 ± 0.1936 | -0.6392 ± 0.1543 | -0.8497 ± 0.2912 | -0.4287 ± 0.4648 |
| own_skip6 minus BC1 | 15.9307 ± 0.0903 | 16.8796 ± 0.1356 | 14.9819 ± 0.1936 | 10.8481 ± 0.1543 | 11.7312 ± 0.2912 | 9.9650 ± 0.4648 |
| Restricted MPC minus RL0 | -31.6922 ± 6.6461 | -31.3163 ± 6.7543 | -32.0681 ± 6.5406 | -39.0033 ± 7.4473 | -48.6772 ± 5.1565 | -29.3293 ± 9.9951 |
| Restricted MPC minus BC0 | -2.1360 ± 2.5692 | -1.9212 ± 2.6044 | -2.3507 ± 2.5357 | -4.4811 ± 6.1212 | -3.7934 ± 7.1321 | -5.1687 ± 5.1727 |
| MPC live W + V | 1.4953 ± 0.0000 | 1.4402 ± 0.0000 | 1.5504 ± 0.0000 | 3.2669 ± 0.0000 | 4.9992 ± 0.0000 | 1.5346 ± 0.0000 |
| RL live W + V | 5.9082 ± 8.3010 | 6.2388 ± 8.4923 | 5.5776 ± 8.1127 | 4.5676 ± 5.1094 | 11.6849 ± 9.7493 | -2.5497 ± 3.6786 |
| Retention margin | 3.3545 ± 4.2827 | 3.6302 ± 4.5118 | 3.0788 ± 4.0671 | -0.6522 ± 14.9819 | 8.0700 ± 18.9389 | -9.3744 ± 12.8392 |
| BC live W + V | 1.1520 ± 0.2776 | 1.0565 ± 0.4199 | 1.2475 ± 0.2379 | 3.8142 ± 1.8619 | 5.5706 ± 2.3173 | 2.0578 ± 1.4443 |
| BC retention margin | 1.6613 ± 2.6248 | 1.6650 ± 2.7325 | 1.6576 ± 2.5309 | 4.3766 ± 6.2026 | 4.5019 ± 6.8684 | 4.2513 ± 5.5885 |

### Retention and negative controls

Retention divides the paired live gain by the matched MPC gain within each seed. A nonpositive denominator leaves the ratio undefined. Fixed and split are restricted minus live costs. Shuffle loss is shuffled minus live. Residual is restricted minus shuffled. All four control columns use seconds per passenger.

| Pair | Stressed | H360 | H600 | Fixed | Split | Shuffle loss | Residual |
|---|---|---|---|---|---|---|---|
| RL | 68.634% ± 261.078% | 185.053% ± 246.543% | -167.007% ± 338.304% | 14.8665 ± 35.5601 | 14.9568 ± 35.6513 | 1.1190 ± 1.2190 | 2.8196 ± 13.8031 |
| BC | 156.268% ± 108.087% | 138.605% ± 89.411% | 192.019% ± 147.252% | -3.2431 ± 6.0180 | -3.2457 ± 6.0191 | 6.0741 ± 0.3215 | 2.8933 ± 6.2290 |

RL1 start MAPE was 2.715% ± 1.238% with a signed error of -16.8608 ± 13.6947 s/pax. Balanced action-sign accuracy was 54.637% ± 5.187% and mean regret was 0.5721 ± 0.2521 s/pax.

A post-fit check on the offline mixture found a mean training target of -27.7387 ± 1.8495 s/pax on reference actions and -24.8024 ± 1.7622 on other actions. The model fixes the reference score at zero. Subtracting the mean value from an expectile-bootstrapped return can leave a common offset in the targets. These two logged groups contain different states and cannot identify the effect of switching actions.

### Gate decisions

The critic and counterfactual action-sign gates apply only to RL. BC learns teacher actions and has no fitted value target.

| Pair | Gate | 42 | 43 | 44 | All |
|---|---|---|---|---|---|
| RL | Physical integrity | PASS | PASS | PASS | PASS |
| RL | Matched MPC information | PASS | PASS | PASS | PASS |
| RL | Learned live gain | PASS | PASS | PASS | PASS |
| RL | Numerical 80% retention | FAIL | FAIL | FAIL | FAIL |
| RL | Day-shuffle falsification | FAIL | FAIL | FAIL | FAIL |
| RL | Point superiority | FAIL | FAIL | FAIL | FAIL |
| RL | Best low-compute rival | FAIL | FAIL | FAIL | FAIL |
| RL | Engineering margin | FAIL | FAIL | FAIL | FAIL |
| RL | 1 s/pax vs low-compute rivals | FAIL | FAIL | FAIL | FAIL |
| RL | CPU measurement | PASS | PASS | PASS | PASS |
| RL | Core completion | PASS | PASS | PASS | PASS |
| RL | Strict core completion | PASS | PASS | PASS | PASS |
| RL | Background completion | PASS | PASS | PASS | PASS |
| RL | Core harm | FAIL | FAIL | FAIL | FAIL |
| RL | Background harm | FAIL | FAIL | FAIL | FAIL |
| RL | Start value | PASS | PASS | PASS | PASS |
| RL | Action sign | FAIL | FAIL | FAIL | FAIL |
| RL | Three training seeds | PASS | PASS | PASS | PASS |
| RL | Independent review for expansion | FAIL | FAIL | FAIL | FAIL |
| BC | Physical integrity | PASS | PASS | PASS | PASS |
| BC | Matched MPC information | PASS | PASS | PASS | PASS |
| BC | Learned live gain | PASS | PASS | PASS | PASS |
| BC | Numerical 80% retention | PASS | PASS | PASS | PASS |
| BC | Day-shuffle falsification | FAIL | PASS | PASS | FAIL |
| BC | Point superiority | FAIL | FAIL | FAIL | FAIL |
| BC | Best low-compute rival | PASS | PASS | PASS | PASS |
| BC | Engineering margin | PASS | PASS | PASS | PASS |
| BC | 1 s/pax vs low-compute rivals | PASS | PASS | PASS | PASS |
| BC | CPU measurement | PASS | PASS | PASS | PASS |
| BC | Core completion | PASS | PASS | PASS | PASS |
| BC | Strict core completion | PASS | PASS | PASS | PASS |
| BC | Background completion | PASS | PASS | PASS | PASS |
| BC | Core harm | PASS | PASS | PASS | PASS |
| BC | Background harm | FAIL | FAIL | PASS | FAIL |
| BC | Three training seeds | PASS | PASS | PASS | PASS |
| BC | Independent review for expansion | FAIL | FAIL | FAIL | FAIL |
