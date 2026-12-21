# Network B Pilot 1C falsification study

**Expansion decision — HOLD**

Base commit `24eae77d0f21928db5319ccc14baa57680a3457f` with working-tree source hashes in the JSON. Torch 2.4.1 on CPU. SUMO 1.25.0. The primary forecast extrapolates the measured first approach link only. No closed development or sealed confirmation days entered this pilot.

The primary cost is 2W + V in seconds per core passenger. Positive differences favor the second policy. Each of the 16 recurring cells has weight 1/16 within a day. Intervals use two-sided Student t limits on whole-day paired means, with eight days overall and four days in each panel. Intervals describe traffic-day variation for each fixed training seed. All outcomes are developmental.

### Training choices

The 48 synthetic behavior days and separate teacher days use the same traffic tapes. The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic and uniform feasible commands. Each logged transition has both observation masks. All arms use the same integer menu except the historical own_line_h_H sensitivity, which retains stop 6. The merge and analytic rules use nearest feasible projection. The common MPC price minimizes mean training Y across the two planners.


| Penalty | Restricted Y | Live Y | Mean Y |
|---|---|---|---|
| 0.0 | 777.869950 | 776.498961 | 777.184455 |
| 0.25 | 777.805930 | 776.426997 | 777.116463 |
| 1.0 | 777.725847 | 776.343792 | 777.034820 |
| 4.0 | 777.435205 | 775.947212 | 776.691209 |

Shared price 4.0, individual prices 4.0 and 4.0. Search used 384 fast episodes in 17.88 s.

| Archive | Days | Decisions | Wall s | SHA-256 |
|---|---|---|---|---|
| offline | 48 | 21504 | 1.28 | d7731e602ca5a17555320bb16e6e191bb381e90b01e72c7e492e97291a33f0b7 |
| teacher | 48 | 21504 | 1.89 | f533db4a455aff9688a41bcf60b22c3013863a787ea8eaa644f347fbc77ce88f |

The four heads use fixed offline return means and standard deviations, including for the two random-initialization controls. Greedy decisions minimize core cost. The other heads supply auxiliary training targets. The local prior divides by 60 times capacity. Conservative learning uses temperature 1, 10,000 Adam updates at 0.0003 with batch size 256, and a frozen behavior expectation refreshed every 250 updates. The supervised student receives only teacher labels. Each online batch uses four new days, 500 updates, 75% physical-time trace loss with 600 s decay and 25% complete return loss. Exploration falls from 10% to 2%. Only days 11201–11208 select the regularizer and best post-batch checkpoint. Dropout validation averages both masks. No fresh outcomes enter fitting, and forks provide diagnostics only.

## Training seed 42

### Decision scorecard

| Gate | Status | Evidence |
|---|---|---|
| Physical integrity | PASS | 48/48 exact, 0 fast violations, 5/5 information and trace checks |
| Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| Learned live gain | PASS | A, B +1.082989, +4.209002 |
| Numerical 80% retention | PASS | Pooled, H360, H600 margins +10.022945, +5.357102, +14.688789 |
| Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 +12.914759 s/pax |
| Point superiority | FAIL | Full MPC minus RL1 -28.585651 |
| Best low-compute rival | FAIL | BC_MPC_student minus RL1 -27.778813 |
| Engineering margin | FAIL | RL1 loss +28.585651, p99 0.572310 vs 1.165317 ms |
| 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +27.778813 vs BC_MPC_student |
| CPU measurement | PASS | 4 arms, 1,000 warm requests each, one thread |
| Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| Background completion | PASS | 0.014468 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| Core harm | FAIL | 48.771376 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 0.6), limit 5 |
| Background harm | FAIL | 39.600608 s/pax vs L_MPC_matched at (360, 'sigma_75', 2.0, 0.6), limit 5 |
| Start value | FAIL | MAPE 22.6598% over 16 starts |
| Action sign | FAIL | Balanced accuracy 55.7615%, 122/128 outside band |
| Three training seeds | FAIL | Only seed 42 completed |
| Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Stressed retention is 254.662%. The matched planner gains +5.738490 s/pax and the learned twin gains +14.613737 s/pax. The broad restricted learner costs +29.113273 s/pax relative to the restricted planner.

Relative to full MPC, RL1 changes waiting time by -0.740836 and in-vehicle time by +30.067322 s/pax. Weighting waiting twice gives a net change of +28.585651 s/pax. The student costs +0.806838 s/pax relative to full MPC.

The negative controls undermine attribution to live information. The learned gap remains +12.914759 s/pax after donor shuffling and grows to +24.376100 and +24.376100 in the two captive layouts. Separate training can produce a large difference between policies even where rival timing has little physical relevance. The numerical retention ratio therefore overstates the evidence for the learned mechanism.

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. A weak restricted learner cannot establish competitiveness.

### Validation and interaction budget

Training elapsed time was 174.59 s with concurrent jobs. The following times include each candidate’s own validation overhead.

| Offline arm | Alpha | Validation Y | Updates | Wall s |
|---|---|---|---|---|
| RL0_hybrid | 0.05 | 802.78212 | 10000 | 89.40 |
| RL0_hybrid | 0.2 | 801.56255 | 10000 | 91.08 |
| RL1_hybrid | 0.05 | 801.31242 | 10000 | 90.13 |
| RL1_hybrid | 0.2 | 797.34339 | 10000 | 91.26 |
| RL1_hybrid_plain | 0.05 | 799.10282 | 10000 | 89.76 |
| RL1_hybrid_plain | 0.2 | 802.31654 | 10000 | 88.24 |
| RL_drop | 0.05 | 802.38342 | 10000 | 95.28 |
| RL_drop | 0.2 | 801.09994 | 10000 | 96.42 |
| BC_MPC_student | BC | 782.71205 | 10000 | 82.16 |


| Online arm | Alpha | Best batch | Validation Y | Days | Decisions | Unique holds | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.2 | 2 | 815.45413 | 24 | 10752 | 61 | 3000 | 46.50 |
| RL1_hybrid | 0.2 | 2 | 812.03028 | 24 | 10752 | 61 | 3000 | 46.69 |
| RL1_hybrid_plain | 0.05 | 2 | 814.26114 | 24 | 10752 | 61 | 3000 | 46.57 |
| RL_drop | 0.2 | 3 | 819.49485 | 24 | 10752 | 61 | 3000 | 67.09 |
| RL1_scratch72 | none | 2 | 800.81915 | 72 | 32256 | 61 | 9000 | 174.20 |
| RL1_online24 | none | 2 | 801.57185 | 24 | 10752 | 61 | 3000 | 82.16 |


| Frozen checkpoint | SHA-256 |
|---|---|
| RL0_hybrid | 48b8c5e60bf91f670b3637f66fe92ba776bf49de9aadc12be2fdf751fe27c5a1 |
| RL1_hybrid | 0937634d81b46b3f503df56528a03ed7e016aecba5726e28b876d37497239e02 |
| RL1_hybrid_plain | 8c93b6921dd3782ad32a4ea46dd94a3d26e67cde5d3b7e484b404548d160db78 |
| RL_drop | b4ecd7a52ce610472251614e2626fc2bc359f3f76158700899be171c8a35a75c |
| RL1_scratch72 | b137b8511260fe4014287f5057d722fb8e94c397cc387aed7e9cb3c98f0b774b |
| RL1_online24 | 696f0aac4080f30cdd102e2f3075befe4fd270ecf5fd48a481a78e9c317df4ba |
| RL1_offline_only | d50615b286167b222859e724411796a158d411ad6474800ab5efccc49e423b28 |
| BC_MPC_student | 8b6a89054533bd77c6c9daab66bbb89884298f9f737ca4be45051111b8b2d5f6 |

### Paired differences in seconds per passenger


| Contrast | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +2.6460 [+0.4590, +4.8330] | +1.0830 [-2.4748, +4.6408] | +4.2090 [+0.8510, +7.5670] | +14.6137 [+9.6497, +19.5777] | +11.5025 [+4.7450, +18.2601] | +17.7249 [+10.0765, +25.3733] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | -1.3705 [-2.1225, -0.6186] | -1.3095 [-2.5989, -0.0200] | -1.4316 [-3.1899, +0.3267] | -5.2039 [-7.5202, -2.8876] | -4.0085 [-5.7823, -2.2347] | -6.3993 [-11.1020, -1.6965] |
| Prior gain | +4.0070 [+1.1419, +6.8720] | +5.1244 [+0.8354, +9.4134] | +2.8895 [-3.6341, +9.4131] | -2.6504 [-8.2313, +2.9306] | +10.3193 [+2.5935, +18.0451] | -15.6201 [-20.7201, -10.5200] |
| Online gain | -12.1245 [-15.6182, -8.6307] | -13.5099 [-18.1848, -8.8350] | -10.7390 [-19.0071, -2.4709] | -6.9521 [-9.9817, -3.9225] | -6.5219 [-10.8238, -2.2199] | -7.3823 [-14.7333, -0.0313] |
| Warm vs 24 | -8.6014 [-11.5843, -5.6185] | -9.1141 [-15.0843, -3.1438] | -8.0888 [-14.2364, -1.9412] | -10.7230 [-14.5669, -6.8792] | -11.5123 [-14.7241, -8.3006] | -9.9337 [-16.0767, -3.7907] |
| Warm vs 72 | -11.7896 [-14.6351, -8.9441] | -12.0390 [-16.0619, -8.0160] | -11.5403 [-18.7400, -4.3405] | -13.6606 [-17.0560, -10.2652] | -13.2131 [-16.5391, -9.8872] | -14.1081 [-18.9960, -9.2201] |
| L_MPC_matched minus RL1 | -28.5857 [-29.5206, -27.6507] | -29.1172 [-31.3734, -26.8610] | -28.0541 [-28.6792, -27.4289] | -24.3340 [-28.0213, -20.6467] | -25.4533 [-30.1313, -20.7753] | -23.2147 [-28.9958, -17.4336] |
| one_move_MPC minus RL1 | -27.1975 [-28.3110, -26.0841] | -27.9022 [-30.5255, -25.2790] | -26.4928 [-26.9879, -25.9977] | -23.7210 [-27.7072, -19.7349] | -25.4752 [-30.2002, -20.7501] | -21.9669 [-27.6571, -16.2768] |
| BC_MPC_student minus RL1 | -27.7788 [-28.7121, -26.8456] | -28.5455 [-30.2101, -26.8810] | -27.0121 [-27.8007, -26.2235] | -24.2072 [-28.1602, -20.2542] | -25.8990 [-30.2104, -21.5876] | -22.5154 [-28.4703, -16.5605] |
| own_skip6 minus RL1 | -11.7566 [-14.8914, -8.6218] | -11.5869 [-18.4087, -4.7650] | -11.9263 [-17.9542, -5.8984] | -12.2338 [-15.1277, -9.3399] | -12.8943 [-15.8776, -9.9109] | -11.5733 [-16.8515, -6.2951] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | +0.7747 [-0.6806, +2.2301] | -0.1407 [-2.7557, +2.4743] | +1.6902 [-0.6351, +4.0155] | +9.1720 [+6.0983, +12.2458] | +8.6541 [+4.2558, +13.0525] | +9.6899 [+5.4505, +13.9293] |
| Retention margin | +0.9513 [-1.0485, +2.9511] | -0.4951 [-3.8283, +2.8380] | +2.3977 [-0.5294, +5.3249] | +10.0229 [+6.0458, +14.0001] | +5.3571 [-0.0366, +10.7508] | +14.6888 [+7.4971, +21.8805] |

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
| RL0_hybrid | 802.22007 | 806.93518 | 746.94335 |
| RL1_hybrid | 801.13708 | 802.72618 | 732.32962 |
| RL1_hybrid_plain | 806.26147 | 805.61572 | 729.67926 |
| RL_drop_L0 | 808.84666 | 810.93299 | 739.29579 |
| RL_drop_L1 | 810.15614 | 812.36460 | 744.49969 |
| RL1_scratch72 | 789.09813 | 791.18591 | 718.66902 |
| RL1_online24 | 792.02302 | 794.63739 | 721.60658 |
| RL1_offline_only | 787.62715 | 791.98717 | 725.37753 |
| BC_MPC_student | 772.59154 | 775.71409 | 708.12241 |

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
| RL0_hybrid | 804.5776 [799.4153, 809.7399] | 190.1411 | 424.2953 | 614.4365 | 846.9298 | 12.8281 | 24.1875 | 100.0000% | 98.7401% | 25.7382 |
| RL1_hybrid | 801.9316 [798.5140, 805.3493] | 188.2699 | 425.3919 | 613.6617 | 839.8098 | 9.7500 | 25.3516 | 100.0000% | 98.7419% | 25.7789 |
| RL1_hybrid_plain | 805.9386 [801.4712, 810.4060] | 185.7147 | 434.5091 | 620.2239 | 857.1601 | 8.0156 | 36.2188 | 100.0000% | 98.7477% | 26.7872 |
| RL_drop_L0 | 809.8898 [805.9958, 813.7838] | 186.7641 | 436.3615 | 623.1257 | 877.3323 | 9.0391 | 41.9297 | 100.0000% | 98.7509% | 26.6317 |
| RL_drop_L1 | 811.2604 [807.2169, 815.3038] | 187.4140 | 436.4325 | 623.8464 | 880.2029 | 11.2109 | 44.4922 | 100.0000% | 98.7426% | 26.5651 |
| RL1_scratch72 | 790.1420 [785.1284, 795.1557] | 186.3440 | 417.4540 | 603.7980 | 841.3782 | 5.8828 | 26.5312 | 100.0000% | 98.7459% | 25.7587 |
| RL1_online24 | 793.3302 [788.7044, 797.9560] | 187.5250 | 418.2802 | 605.8052 | 844.0759 | 5.0312 | 30.5781 | 100.0000% | 98.7383% | 25.7374 |
| RL1_offline_only | 789.8072 [785.2401, 794.3742] | 192.0200 | 405.7671 | 597.7871 | 819.7084 | 9.1094 | 21.3281 | 100.0000% | 98.7401% | 24.8313 |
| BC_MPC_student | 774.1528 [770.7167, 777.5889] | 189.1367 | 395.8794 | 585.0161 | 815.7343 | 7.0469 | 21.8359 | 100.0000% | 98.7394% | 24.6614 |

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
| RL0_hybrid | 650.2864 [641.6198, 658.9531] | 135.8900 | 378.5064 | 514.3964 | 685.4021 | 92.3750 | 162.5000 | 100.0000% | 99.4167% | 33.6098 |
| RL1_hybrid | 638.7839 [634.5495, 643.0183] | 133.0416 | 372.7007 | 505.7423 | 685.4164 | 70.0000 | 165.8750 | 100.0000% | 99.4167% | 33.5943 |
| RL1_hybrid_plain | 649.1032 [642.4770, 655.7295] | 126.3582 | 396.3868 | 522.7450 | 729.3260 | 59.8750 | 247.7500 | 100.0000% | 99.4167% | 35.9838 |
| RL_drop_L0 | 648.3313 [639.4711, 657.1915] | 131.1868 | 385.9577 | 517.1445 | 727.5720 | 79.6250 | 256.8750 | 100.0000% | 99.4167% | 34.9045 |
| RL_drop_L1 | 652.3398 [643.6781, 661.0015] | 133.7753 | 384.7893 | 518.5645 | 729.5603 | 95.2500 | 262.5000 | 100.0000% | 99.4167% | 34.6368 |
| RL1_scratch72 | 625.5708 [620.5157, 630.6259] | 129.0712 | 367.4284 | 496.4996 | 689.2799 | 45.8750 | 179.1250 | 100.0000% | 99.4167% | 33.7259 |
| RL1_online24 | 627.2716 [622.6136, 631.9296] | 128.2520 | 370.7676 | 499.0196 | 691.9527 | 36.1250 | 196.6250 | 100.0000% | 99.4167% | 33.7893 |
| RL1_offline_only | 632.2620 [628.4811, 636.0429] | 136.7654 | 358.7312 | 495.4966 | 665.1032 | 61.8750 | 145.6250 | 100.0000% | 99.4167% | 32.5295 |
| BC_MPC_student | 612.8849 [609.1985, 616.5713] | 128.5426 | 355.7998 | 484.3423 | 661.3393 | 37.5000 | 149.6250 | 100.0000% | 99.4167% | 32.6394 |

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
| RL0_hybrid | 843.6003 [833.2188, 853.9817] | 231.6397 | 380.3208 | 611.9605 | 867.4155 | 48.0000 | 19.3750 | 100.0000% | 98.8368% | 20.3983 |
| RL1_hybrid | 825.8753 [815.3365, 836.4141] | 223.6047 | 378.6660 | 602.2706 | 848.1223 | 29.8750 | 21.0000 | 100.0000% | 98.8455% | 20.4112 |
| RL1_hybrid_plain | 810.2553 [797.6028, 822.9077] | 222.5710 | 365.1133 | 587.6843 | 843.3893 | 19.1250 | 16.6250 | 100.0000% | 98.8542% | 20.1492 |
| RL_drop_L0 | 830.2603 [820.9261, 839.5945] | 220.6053 | 389.0496 | 609.6549 | 891.5286 | 24.8750 | 39.0000 | 100.0000% | 98.8715% | 21.0148 |
| RL_drop_L1 | 836.6596 [829.8287, 843.4904] | 222.6619 | 391.3357 | 613.9977 | 894.9769 | 33.1250 | 41.5000 | 100.0000% | 98.8281% | 21.0164 |
| RL1_scratch72 | 811.7673 [800.1812, 823.3533] | 222.0242 | 367.7188 | 589.7430 | 852.5796 | 19.3750 | 17.0000 | 100.0000% | 98.8628% | 20.3452 |
| RL1_online24 | 815.9416 [805.2933, 826.5899] | 222.9355 | 370.0706 | 593.0061 | 852.0278 | 20.1250 | 23.5000 | 100.0000% | 98.8455% | 20.2701 |
| RL1_offline_only | 818.4930 [807.9133, 829.0728] | 227.0393 | 364.4144 | 591.4537 | 835.2814 | 20.0000 | 13.8750 | 100.0000% | 98.8455% | 19.8791 |
| BC_MPC_student | 803.3599 [790.9422, 815.7776] | 222.1012 | 359.1576 | 581.2587 | 830.0880 | 21.2500 | 14.2500 | 100.0000% | 98.8542% | 19.8559 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum.

| Condition | MPC live | RL live | Dropout live | BC Y | RL1 Y |
|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | +16.1162 [+9.8554, +22.3769] | -6.5207 [-9.2321, -3.8093] | 715.85217 | 739.73292 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | +12.3877 [+5.9575, +18.8179] | -5.1942 [-6.8547, -3.5337] | 620.74242 | 646.89207 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +19.8446 [+9.8040, +29.8852] | -7.8472 [-13.4691, -2.2253] | 810.96191 | 832.57376 |
| launch | +8.4014 [+5.8533, +10.9494] | +17.3648 [+11.4009, +23.3286] | -9.4105 [-12.0358, -6.7852] | 705.74855 | 731.43539 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | +15.3050 [+8.6189, +21.9911] | -11.1916 [-13.5655, -8.8178] | 610.84496 | 637.97078 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +19.4245 [+11.1094, +27.7397] | -7.6294 [-12.8502, -2.4086] | 800.65215 | 824.90000 |
| fixed | +0.0000 [+0.0000, +0.0000] | +24.3761 [+22.3269, +26.4253] | +10.6607 [+7.7451, +13.5763] | 811.89639 | 834.17772 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +23.1863 [+21.6250, +24.7475] | +17.3901 [+13.1923, +21.5878] | 691.92246 | 709.97992 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +25.5660 [+21.7522, +29.3797] | +3.9314 [-0.4734, +8.3362] | 931.87031 | 958.37552 |
| split | +0.0000 [+0.0000, +0.0000] | +24.3761 [+22.3269, +26.4253] | +10.8137 [+7.8412, +13.7862] | 811.89639 | 834.17772 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +23.1863 [+21.6250, +24.7475] | +17.6961 [+13.3487, +22.0435] | 691.92246 | 709.97992 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +25.5660 [+21.7522, +29.3797] | +3.9314 [-0.4734, +8.3362] | 931.87031 | 958.37552 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost when a twin exists.

| Arm | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| RL1_hybrid | 732.32962 | 734.02859 | +1.6990 [-0.1909, +3.5888] | +12.91476 |
| BC_MPC_student | 708.12241 | 715.09742 | +6.9750 [+3.6912, +10.2588] | n/a |
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.74375 |

RL1_hybrid retained a positive gain after shuffling (+14.61374 to +12.91476 s/pax).

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

### Safeguards by operating cell

Each entry is RL1’s worst mean loss across the matched restricted and live planners, one-move planner, student and own_skip6 over eight days. Background completion is shown separately. The JSON lists all comparator-level losses.

| Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|
| (360, 'sigma_45', 0.5, 0.6) | 20.85632 | 28.93455 | 0.00000 | 0.00000 |
| (360, 'sigma_45', 0.5, 1.0) | 20.65105 | 24.50193 | 0.00000 | 0.00000 |
| (360, 'sigma_45', 2.0, 0.6) | 33.38783 | 38.93611 | 0.00000 | 0.00000 |
| (360, 'sigma_45', 2.0, 1.0) | 23.82934 | 15.07016 | 0.00000 | 0.00000 |
| (360, 'sigma_75', 0.5, 0.6) | 23.09681 | 28.15521 | 0.00000 | 0.00000 |
| (360, 'sigma_75', 0.5, 1.0) | 25.89898 | 24.07708 | 0.00000 | 0.00000 |
| (360, 'sigma_75', 2.0, 0.6) | 36.70384 | 39.60061 | 0.00000 | 0.00000 |
| (360, 'sigma_75', 2.0, 1.0) | 29.70227 | 14.12641 | 0.00000 | 0.00000 |
| (600, 'sigma_75', 0.5, 0.6) | 23.29959 | 27.99277 | 0.00000 | 0.01447 |
| (600, 'sigma_75', 0.5, 1.0) | 16.71445 | 19.32691 | 0.00000 | 0.00868 |
| (600, 'sigma_75', 2.0, 0.6) | 42.62522 | 33.93157 | 0.00000 | 0.00000 |
| (600, 'sigma_75', 2.0, 1.0) | 26.95391 | 18.33446 | 0.00000 | 0.00000 |
| (600, 'sigma_120', 0.5, 0.6) | 31.53277 | 28.66927 | 0.00000 | 0.01447 |
| (600, 'sigma_120', 0.5, 1.0) | 23.21471 | 20.10599 | 0.00000 | 0.00868 |
| (600, 'sigma_120', 2.0, 0.6) | 48.77138 | 35.60648 | 0.00000 | 0.00000 |
| (600, 'sigma_120', 2.0, 1.0) | 33.65924 | 19.33776 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

Panel A stressed starts use first-decision values plus measured initial costs. Mean signed error was -170.89518 s/pax. Each day-cell contributes 16 evenly spaced core decisions. A uniform non-reference action and the reference share a restored prefix, traffic tape and greedy continuation. Among 128 pairs, 39 alternatives were beneficial and 83 harmful outside ±0.05 s/pax. Coverage was 95.312%. Mean two-action regret was 0.373556 s/pax. Audit time was 11.46 s including 8 full episodes, 8 prefix replays and 256 suffixes.

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The deadline column counts requests exceeding one simulation second.

| Controller | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.659706 | 0.410647 | 1.007691 | 1.165317 | 1.277055 | 0 |
| one_move_MPC | 0.460182 | 0.267988 | 0.361333 | 0.408376 | 0.492048 | 0 |
| BC_MPC_student | 2.195959 | 0.423992 | 0.511849 | 0.681003 | 0.915901 | 0 |
| RL1_hybrid | 0.789064 | 0.391966 | 0.487879 | 0.572310 | 0.698278 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions. There were 0 different visits out of 53760 and 0 different passenger records out of 215040. The maximum absolute ΔY was 0.000000000. Native execution and paired replay took 16.29 s. The JSON retains per-episode scores and ledger digests.

| Premature | Missed | Teleports | Warnings | Metric differences |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |

The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denial counts. Native stop and trip outputs are also reconciled independently.

All 3,696 fast evaluation episodes checked per-direction passenger costs and fleet time through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

### Merge correction audit

The initial seed-42 verification matched 47 of 48 episodes. On day 12001 at H360, a westbound bus leaving premerge one second later had priority in SUMO. FIFO admission in the original fast simulator changed 71 visits and 257 passenger records. The absolute welfare difference was 2.946250 s/pax. Two-bus fixtures with offsets from −6 to +6 s in each direction established the right-of-way rule. The pilot applies the rule to all single-berth runs, independently of forecast and policy. Legacy configurations retain their original admission order.

Replaying the original frozen checkpoints with corrected physics matched 48/48 episodes. The reported study then repeated price selection, archive generation, training and evaluation under the same corrected physics, with no changes to the learning or selection protocol. Panel A was used to diagnose simulator parity and remains development evidence. The separate merge_audit.json retains the discrepancy, the matched replay and the original checkpoint digests.


### Reproduction

Run in the pinned LSTM-RL environment from the repository worktree.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42
```

Generated archives and checkpoints are under `diagnostics/artifacts/`. The JSON includes seed partition hashes, source hashes, training schedules, checkpoint digests, per-day results, comparisons, forks and gate decisions.
