# Network B Pilot 1C falsification study, Round 3D

**Expansion decision — HOLD**

- **RL** — Architecture A, unbranched trajectory-only RL
- **BC** — Supervised search distillation from matched MPC
- **ArchB** — Architecture B, paired-branch simulator RL without an MPC teacher

Base commit `c4c683523b353ae49ae34bb4b1fd80ac4ea05abf` with working-tree source hashes in the JSON. Torch 2.4.1 on CPU. SUMO 1.25.0. The primary link_one forecast extrapolates the measured first approach link only. All choices used training and validation days. Panel A (12001–12004) and Panel B (12101–12104) entered the evaluation only after freezing the policies. No closed development or sealed confirmation days entered this pilot.

The primary cost is 2W + V in seconds per core passenger. Positive differences favor the second policy. Each of the 16 recurring cells has weight 1/16 within a day. Intervals use two-sided Student t limits on whole-day paired means, with eight days overall and four days in each panel. Intervals describe traffic-day variation for each fixed training seed. All outcomes are developmental.

## Live policies on the 16-cell mixture

Each row shows core cost, the gain against full matched MPC and the gain against one_move_MPC in s/pax. A positive gain favors the learner. The CPU p99 uses batch size one. The final scorecard gives every gate by seed.

| Policy (ArchB = paired-branch simulator RL) | Y | G_learn vs full MPC | Gain vs one move | CPU p99 ms | Decision |
|---|---|---|---|---|---|
| RL1_hybrid | 801.1044 ± 3.8426 | -27.7585 ± 3.8426 | -26.3704 ± 3.8426 | 0.6336 ± 0.0724 | HOLD |
| BC_MPC_student_L1 | 773.5786 ± 0.2048 | -0.2327 ± 0.2048 | 1.1554 ± 0.2048 | 0.6319 ± 0.0700 | HOLD |
| ArchB_L1 | 777.7737 ± 1.2176 | -4.4277 ± 1.2176 | -3.0396 ± 1.2176 | 0.6493 ± 0.0853 | HOLD |

## Training choices

The behavior mixture and each matched teacher use the same 48 traffic tapes. The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic and uniform feasible commands. Each logged transition has both observation masks. All arms use the same integer menu except the historical own_line_h_H sensitivity, which retains stop 6. The merge and analytic rules use nearest feasible projection. The common MPC price minimizes mean training Y across the two planners. When an individual price equals the common price, both rows report the same rollout for that planner and observation mask.


| Penalty | Restricted Y | Live Y | Mean Y |
|---|---|---|---|
| 0.0 | 777.869950 | 776.498961 | 777.184455 |
| 0.25 | 777.805930 | 776.426997 | 777.116463 |
| 1.0 | 777.725847 | 776.343792 | 777.034820 |
| 4.0 | 777.435205 | 775.947212 | 776.691209 |

Shared price 4.0, individual prices 4.0 and 4.0. Search used 384 fast episodes in 15.18 s.

| Archive | Teacher | Teacher Y | Days | Decisions | Wall s | SHA-256 |
|---|---|---|---|---|---|---|
| offline | none | — | 48 | 21504 | 1.30 | 6fc24305bcb2471d3ad9709462cdb254a3a177ef67a7653e2e0df08ae74774af |
| teacher | L_MPC_matched | 775.947212 | 48 | 21504 | 2.19 | 155748719720ccf1e30be62c98d99b68d419ecc4197e91117d57a5b0af0d1a11 |
| teacher_L0 | L0_MPC_matched | 777.435205 | 48 | 21504 | 2.02 | 90c82d44d518bbba16157b7a0b88ed0997a1a079736347f76561d9ecfe1003fc |

All three archives contain 21,504 decisions with two byte-identical 19-element local vectors per decision. The published nominal rate and stop-specific captive and shared rates are scaled by headway and capacity. The tracker removes pressure and shocks before computing the priors. Both the plain and quadratic actors use all 19 inputs. Two Linear, LayerNorm and SiLU stages encode each input block. The actor combines 19 local features with 64 pooled vehicle features. The separate critic combines the 19 local features with two clock features. Linear layers use standard PyTorch initialization. Subtracting the reference score gives an exact zero at own_skip6 for every head.

### BC students

BC_MPC_student_L1 (JSON key BC_MPC_student) learns L_MPC_matched decisions. BC_MPC_student_L0 uses the restricted mask and L0_MPC_matched labels. The two students use the same architecture. The teacher cost averages daily core passenger costs. Both use 10,000 AdamW updates in batches of 256 with weight decay 0.0001 and cosine decay from 0.001 to 0.0001, retaining the lowest validation cost across evaluations every 2,000 updates.

The scores below separate final training fit from validation-based selection. Intermediate holds count predictions at 15, 30 and 45 seconds out of 21,504 training decisions.

| Seed | Student | Final CE | Train accuracy | Intermediate holds | Selected step | Validation Y |
|---|---|---|---|---|---|---|
| 42 | BC_MPC_student_L1 | 0.068503 | 97.256% | 1582 | 6000 | 781.93157 |
| 42 | BC_MPC_student_L0 | 0.056541 | 97.698% | 1575 | 8000 | 784.29926 |
| 43 | BC_MPC_student_L1 | 0.064690 | 97.405% | 1610 | 8000 | 782.83920 |
| 43 | BC_MPC_student_L0 | 0.053050 | 98.065% | 1552 | 2000 | 784.36443 |
| 44 | BC_MPC_student_L1 | 0.061738 | 97.600% | 1497 | 6000 | 782.30183 |
| 44 | BC_MPC_student_L0 | 0.057962 | 97.545% | 1509 | 8000 | 784.22492 |

### Architecture A, unbranched trajectory-only RL

RL fits only logged trajectories. Its action forks are held-out diagnostics. Only the value branches receive the normalized clock and remaining core fraction. The critic uses the same local information under both masks. The actor also receives the masked vehicle set. Mean calibration under greedy deployment is an empirical check. The mean head fits complete returns and the lower cost expectile (0.25) supplies offline continuation values for physical-time λ-returns with a 600 s decay horizon. The action head subtracts the same frozen value used in continuation. Offline and older replay use the lower expectile, and fresh online rows use the mean. Each cost is standardized by its own residual SD. Greedy decisions minimize core cost. The three other costs provide auxiliary targets.

Offline RL fitting uses 10,000 Adam updates at 0.0003 with batch size 256. RL refreshes frozen targets every 500 updates. The conservative penalty uses temperature 1 in advantage units and α in {0.01, 0.05} for offline fitting only. Online training adds four new days per batch with exploration falling from 10% to 2%. Each batch uses 150 AdamW updates at learning rate and weight decay 0.0001, with gradient norm clipped at 1 throughout RL fitting. New days use on-policy traces with frozen mean continuation and complete returns for the mean head. Earlier trajectories receive fresh one-step targets with mean continuation for the mean head and lower expectile continuation for the other heads. Warm starts carry no offline transitions into replay. Only days 11201–11208 select the regularizer and the best checkpoint, including batch zero. The two cold arms validate own_skip6 before fitting and explore around it on the first batch. They deploy own_skip6 if no later batch improves its validation cost. Dropout validation averages both masks.

### Architecture B, paired-branch simulator RL

The first base and continuation policies use own_skip6. Three iterations use eight disjoint ONLINE days each, covering 11101–11124. Each iteration covers the complete headway × demand ratio × pressure factorial. Each day contributes the second visit in each of 64 strata crossing direction, control stop and 900 s core interval. A singleton contributes its only visit. Missing strata stop the run. After the full tape is drawn the simulator separates the two directions, whose routes, queues, passengers and observations are disjoint. Both interacting lines remain together. Each base episode covers both directions. Only the affected direction is simulated and charged again in each suffix. Every feasible hold, including the reference, runs to the horizon on the same traffic tape under that arm's frozen continuation. Differences from the reference use directional core and background passenger costs, unfinished core fraction and active bus-hours. No MPC teacher or fluid surrogate enters this training. The stationary ResidualQ actor uses the same masked vehicle set and menu at deployment with no simulator calls.

ArchB_L0 uses only its own restricted continuation. ArchB_L1 uses live observations with the local quadratic feature, and ArchB_plain removes that feature. ArchB_drop shares weights across masks and randomizes the rival channel with probability 0.5, using common bus-stop mask draws for paired continuations. All training tapes are coupled. The uncoupled controls test unseen layouts.

The first target is ΔY_stationary = ΔY_core + (N_bg / N_core) × ΔY_bg. This prices every passenger's 2W + V equally in seconds per core passenger. Whenever ΔY_bg is zero it recovers ΔY_core exactly. The three auxiliary targets remain ΔY_bg, Δu and ΔB. Training standardizes each target over all feasible actions in the cumulative buffer. Sampling weights are 1, 0.5 and 0.25 from newest to oldest. The final buffer contains 1,536 states per fit. The loss adds stationary MSE, 0.1 times mean auxiliary MSE and 0.1 times regret-weighted softmin cross-entropy. The temperature is 0.25 in stationary SD units and the range weight is capped at 2. A separate mean head fits normalized Monte Carlo returns from all base trajectories collected so far. Start MAPE tests how these estimates transfer to the selected greedy policy. Each iteration uses 3,000 AdamW updates in batches of 64 with cosine decay from 0.001 to 0.0001, weight decay 0.001 and gradient norm clipping at 1. The eight validation days select the lowest core cost at updates 1,000, 2,000 and 3,000. Each iteration's winner supplies the next continuation. The best of all nine checkpoints is deployed. Dropout selection averages the two validation masks.

## Training seed 42

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | FAIL | A, B -11.125615, -8.361751 |
| RL | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -14.450375, -18.744031, -10.156719 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 -8.166458 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -26.861197 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -26.862715 |
| RL | Engineering margin | FAIL | RL1 loss +26.861197, p99 0.576553 vs 1.197510 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +26.862715 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.043403 pp vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 42.545156 s/pax vs BC_MPC_student_L1 at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 35.708623 s/pax vs L0_MPC_matched at (600, 'sigma_120', 2.0, 0.6), limit 5 |
| RL | Start value | PASS | MAPE 2.5233% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 54.7078%, 121/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +2.252432, +2.063690 |
| BC | Numerical 80% retention | PASS | Pooled, H360, H600 margins +1.349130, +1.862727, +0.835534 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -1.191777 s/pax |
| BC | Point superiority | PASS | Full MPC minus BC1 +0.001517 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.389629 |
| BC | Engineering margin | PASS | BC1 loss -0.001517, p99 0.562154 vs 1.197510 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.389629 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.008681 pp vs own_skip6 at (600, 'sigma_75', 0.5, 1.0), limit 0.1 |
| BC | Core harm | PASS | 1.792513 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 1.124653 s/pax vs L0_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | FAIL | A, B -0.049642, -0.004230 |
| ArchB | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -3.258891, -5.554422, -0.963359 |
| ArchB | Day-shuffle falsification | PASS | Restricted minus shuffled ArchB1 -3.041927 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -3.328563 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -3.330080 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +3.328563, p99 0.565780 vs 1.197510 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +3.330080 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 7.702582 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 0.6), limit 5 |
| ArchB | Background harm | FAIL | 35.465712 s/pax vs BC_MPC_student_L1 at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 1.7523% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 62.6829%, 122/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | -171.815% | -164.006% | -187.621% | +14.99914 | +1.30041 | +24.26037 | +26.86120 |
| BC | 103.510% | 104.249% | 102.016% | +0.03817 | -0.11587 | +0.23021 | -0.00152 |
| ArchB | 23.210% | 7.694% | 54.616% | +1.18325 | -3.35890 | +10.04636 | +3.32856 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 413.25 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 816.31373 | 10.4983 | 12634 | -1.1636348625758086 | -15.089555572158922 | 10000 | 171.43 |
| RL0_hybrid | 0.05 | 817.54476 | 12.5657 | 12634 | -2.815559115483804 | -17.830615059513804 | 10000 | 172.91 |
| RL1_hybrid | 0.01 | 830.45475 | 11.6375 | 12634 | -2.0244844103966044 | -14.499936591337232 | 10000 | 170.80 |
| RL1_hybrid | 0.05 | 826.35431 | 12.5147 | 12634 | -1.4994458791587815 | -19.489580140850016 | 10000 | 168.82 |
| RL1_hybrid_plain | 0.01 | 830.18329 | 11.4964 | 12634 | -0.41130916939533774 | -30.60165787927233 | 10000 | 168.12 |
| RL1_hybrid_plain | 0.05 | 829.66892 | 10.1419 | 12634 | -1.0490500740073048 | -16.791711316290808 | 10000 | 167.72 |
| RL_drop | 0.01 | 831.02354 | 13.1847 | 12634 | -2.346561704053064 | -22.44662633542352 | 10000 | 177.62 |
| RL_drop | 0.05 | 816.31888 | 12.7553 | 12634 | -1.1275417336593356 | -27.456435720346654 | 10000 | 174.23 |
| BC_MPC_student_L1 | BC | 781.93157 | — | — | — | — | 10000 | 166.24 |
| BC_MPC_student_L0 | BC | 784.29926 | — | — | — | — | 10000 | 165.80 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 816.31373 | 1 | 799.98426 | 24 | 10752 | 61 | 840 | 0.31041127304954524 | 0.31041127304954524 | 900 | 69.07 |
| RL1_hybrid | 0.05 | 826.35431 | 3 | 809.78860 | 24 | 10752 | 61 | 2789 | 0.49976416332698537 | -5.964912139380778 | 900 | 68.65 |
| RL1_hybrid_plain | 0.05 | 829.66892 | 1 | 808.88015 | 24 | 10752 | 61 | 944 | 0.15953804639845584 | 0.15953804639845584 | 900 | 69.85 |
| RL_drop | 0.05 | 816.31888 | 3 | 809.07566 | 24 | 10752 | 61 | 3134 | 0.37517377959039994 | -5.604487418230189 | 900 | 91.80 |
| RL1_scratch72 | none | 800.87422 | 3 | 793.79769 | 72 | 32256 | 61 | 4094 | 1.886959314138393 | -72.58335989615077 | 2700 | 248.84 |
| RL1_online24 | none | 800.87422 | 5 | 793.26298 | 24 | 10752 | 61 | 5824 | 2.3980649081702516 | -71.81912218468418 | 900 | 91.87 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 783.04958 | 782.21642 | **781.93157** | 782.76604 | 782.91265 | 6000 |
| BC_MPC_student_L0 | 785.46316 | 784.52312 | 785.20819 | **784.29926** | 784.65833 | 8000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.068503 | 97.256% | 18586 | 829 | 434 | 319 | 705 | 631 |
| BC_MPC_student_L0 | 0.056541 | 97.698% | 18456 | 745 | 553 | 277 | 613 | 860 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.83236 | 791.63612 | 791.84460 | 1000 | — | 194.18 | 20.39 | 15.77 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2784 | 1.2302626 | 0.0 | 786.51311 | 786.64579 | 787.33990 | 1000 | yes | 246.82 | 19.19 | 14.13 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2758 | 1.2039109 | 0.0 | 786.59461 | 787.60295 | 789.65803 | 1000 | — | 248.09 | 19.48 | 14.81 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 792.89520 | 792.97645 | 796.39341 | 1000 | — | 196.43 | 21.21 | 14.61 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2793 | 1.2281510 | 0.0 | 786.43444 | 787.48693 | 787.34740 | 1000 | — | 254.45 | 17.73 | 15.41 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2734 | 1.2086886 | 0.0 | 786.27005 | 787.73836 | 787.53479 | 1000 | yes | 247.95 | 19.59 | 14.86 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 792.86993 | 792.53487 | 795.63160 | 2000 | — | 199.15 | 21.46 | 13.62 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2786 | 1.2435368 | 0.0 | 785.36307 | 788.89532 | 789.36298 | 1000 | — | 255.85 | 18.58 | 14.82 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2745 | 1.2078955 | 0.0 | 782.95521 | 784.55667 | 786.45690 | 1000 | yes | 247.78 | 19.56 | 13.70 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 788.74129 | 792.77597 | 794.71888 | 1000 | — | 196.05 | 20.76 | 28.35 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2786 | 1.2690845 | 0.0 | 786.57035 | 788.82321 | 788.97253 | 1000 | yes | 253.66 | 20.23 | 28.02 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2761 | 1.2404115 | 0.0 | 788.16059 | 789.08110 | 789.31773 | 1000 | — | 242.97 | 15.06 | 21.62 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,346 | 232,149,687 | 2,617,668 | 2,564.99 | 72 | 6,524,058 | 72,576 | 9,000 | 792.92 |
| ArchB_L1 | 24 | 1,536 | 8,331 | 233,179,949 | 2,611,085 | 2,565.45 | 72 | 6,552,934 | 72,576 | 9,000 | 802.28 |
| ArchB_plain | 24 | 1,536 | 8,335 | 231,546,971 | 2,613,870 | 2,555.02 | 72 | 6,549,593 | 72,576 | 9,000 | 804.57 |
| ArchB_drop | 24 | 1,536 | 8,351 | 231,766,033 | 2,616,940 | 2,572.92 | 144 | 13,008,061 | 145,152 | 9,000 | 826.76 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 44 | 16.802 | 9.292 |
| 1 | 192 | 0 | 0 | 14.214 | 14.214 |
| 2 | 192 | 0 | 0 | 13.688 | 13.688 |
| 3 | 192 | 0 | 0 | 9.016 | 9.016 |
| 4 | 192 | 1 | 0 | 12.740 | 12.740 |
| 5 | 192 | 12 | 1 | 12.526 | 12.370 |
| 6 | 192 | 51 | 2 | 13.375 | 13.453 |
| 7 | 192 | 113 | 15 | 12.339 | 13.156 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | c114251434de09a3131055d447cfb4862dc90b6a8ca404bf445bf986c5d15492 |
| RL1_hybrid | dcefbfa6186c3219a019245a09465c77be22ce86948b052c7e24463775ee69dd |
| RL1_hybrid_plain | 54b2a8345f8d080845a690aa2ca3c87871490b179746a1eb17836ac3c1ea8a27 |
| RL_drop | 4e63994b6eaa187fe136167b516e1e659730c9831a75b5d66adf05a39d567985 |
| RL1_scratch72 | 13e7240af54798d496bdab28c33c332e024d9997ff0f852091526103a7ef13ee |
| RL1_online24 | 9c957fe7de346a7be60a01aca4b7c4527ab585b1cb3f3928a128a4736dfce0b4 |
| RL1_offline_only | c0806f5994999624ec3b50ace681a31874f9c5ff9cae41e9777675d579feafb1 |
| BC_MPC_student_L1 | 86153538493c5d8562530bb7190c5c1984304f88187bb7efe050ba66209d8738 |
| BC_MPC_student_L0 | 2c226db9db7b4926debf3d37e3c2aefdd3b8ac0a5d7d009b6ebe0d84102261a9 |
| ArchB_L0 | dc26ca742c80320d7873dfbdd55641d46e9cebe34122a963782df44f8ac726c5 |
| ArchB_L1 | 701a14b287bc62ecbd51d4d4c9570a7f56230379e5f4b2e884b8de3f6c96f153 |
| ArchB_plain | ed11295d3d69465650e28be77dc48d45a0ecbdbfb5db1f029b978e178527a557 |
| ArchB_drop | e87ee18e143f400c5ad51e2d1f3708986e9805845495b0171cbc8b51a70af718 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | -9.7437 [-12.8082, -6.6791] | -11.1256 [-18.2565, -3.9947] | -8.3618 [-12.3167, -4.4069] | -9.8596 [-13.5300, -6.1891] | -12.5986 [-18.3719, -6.8252] | -7.1206 [-12.5019, -1.7392] |
| BC live | +2.1581 [+1.6935, +2.6226] | +2.2524 [+1.1420, +3.3628] | +2.0637 [+1.3348, +2.7926] | +5.9399 [+4.1816, +7.6982] | +8.0082 [+5.2790, +10.7374] | +3.8717 [+1.9058, +5.8376] |
| ArchB live | -0.0269 [-1.2543, +1.2004] | -0.0496 [-2.4790, +2.3798] | -0.0042 [-2.6173, +2.6088] | +1.3319 [-1.5041, +4.1679] | +0.5910 [-2.8479, +4.0299] | +2.0728 [-1.0381, +5.1837] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | -0.3723 [-0.8689, +0.1242] | -0.3056 [-1.3451, +0.7339] | -0.4390 [-1.4256, +0.5477] | +2.8373 [+0.2626, +5.4121] | +2.9577 [-1.2918, +7.2073] | +2.7169 [-0.3423, +5.7762] |
| ArchB dropout live | +0.0840 [-0.4289, +0.5969] | -0.3214 [-1.2911, +0.6482] | +0.4894 [+0.0726, +0.9061] | -1.2566 [-3.9894, +1.4762] | -1.7658 [-3.8968, +0.3652] | -0.7475 [-4.7804, +3.2854] |
| ArchB prior gain | -1.2825 [-2.6686, +0.1035] | -1.3962 [-5.2146, +2.4222] | -1.1688 [-2.4225, +0.0848] | -0.8472 [-2.3920, +0.6977] | -1.6711 [-3.0250, -0.3173] | -0.0232 [-3.2853, +3.2390] |
| Prior gain | -3.8606 [-5.8690, -1.8522] | -3.7705 [-5.8388, -1.7023] | -3.9506 [-9.4062, +1.5051] | +9.1327 [+1.6981, +16.5672] | +2.7759 [-2.5326, +8.0844] | +15.4894 [+3.4532, +27.5256] |
| Online gain | +15.6501 [+10.4649, +20.8353] | +13.8620 [+5.7679, +21.9561] | +17.4381 [+5.5989, +29.2773] | -8.7505 [-13.5572, -3.9439] | -11.2400 [-16.2818, -6.1981] | -6.2611 [-15.8094, +3.2871] |
| Warm vs 24 | -13.5000 [-16.0534, -10.9466] | -14.4811 [-21.2701, -7.6920] | -12.5189 [-14.1066, -10.9313] | -20.8335 [-24.0425, -17.6244] | -27.5032 [-29.9654, -25.0410] | -14.1637 [-19.1092, -9.2183] |
| Warm vs 72 | -13.3447 [-16.2252, -10.4642] | -14.5918 [-21.6152, -7.5685] | -12.0977 [-15.3082, -8.8871] | -18.1476 [-20.5627, -15.7325] | -24.1950 [-26.2387, -22.1514] | -12.1001 [-16.0282, -8.1720] |
| L0_MPC_matched minus RL1 | -24.7428 [-27.8063, -21.6793] | -25.4261 [-32.1343, -18.7180] | -24.0595 [-29.6432, -18.4758] | -30.5792 [-36.1018, -25.0565] | -34.3428 [-39.3212, -29.3643] | -26.8156 [-35.9363, -17.6948] |
| L_MPC_matched minus RL1 | -26.8612 [-30.2476, -23.4748] | -27.3988 [-34.3597, -20.4379] | -26.3236 [-33.1448, -19.5025] | -36.3177 [-42.4279, -30.2074] | -42.0246 [-46.2196, -37.8295] | -30.6107 [-40.5829, -20.6386] |
| one_move_MPC minus RL1 | -25.4731 [-28.7928, -22.1534] | -26.1838 [-33.5036, -18.8639] | -24.7624 [-30.7759, -18.7489] | -35.7047 [-42.2103, -29.1990] | -42.0464 [-46.4654, -37.6274] | -29.3630 [-39.1160, -19.6100] |
| BC_MPC_student_L1 minus RL1 | -26.8627 [-30.2204, -23.5050] | -27.6653 [-35.1720, -20.1586] | -26.0601 [-31.9422, -20.1781] | -36.8075 [-42.6925, -30.9226] | -42.5452 [-46.6491, -38.4412] | -31.0699 [-40.4818, -21.6581] |
| own_skip6 minus RL1 | -10.0321 [-12.4482, -7.6161] | -9.8684 [-12.5427, -7.1941] | -10.1959 [-16.6772, -3.7146] | -24.2174 [-28.7740, -19.6608] | -29.4655 [-32.1062, -26.8248] | -18.9693 [-26.0700, -11.8687] |
| L0_MPC_matched minus BC1 | +2.1199 [+1.6685, +2.5712] | +2.2392 [+1.0909, +3.3874] | +2.0006 [+1.4462, +2.5550] | +6.2284 [+4.6199, +7.8368] | +8.2024 [+4.7472, +11.6576] | +4.2544 [+1.7258, +6.7829] |
| L_MPC_matched minus BC1 | +0.0015 [-0.4843, +0.4873] | +0.2665 [-0.3750, +0.9081] | -0.2635 [-1.3167, +0.7897] | +0.4899 [-0.3087, +1.2884] | +0.5206 [-0.2703, +1.3115] | +0.4592 [-1.0506, +1.9690] |
| one_move_MPC minus BC1 | +1.3896 [+1.1131, +1.6662] | +1.4815 [+0.9925, +1.9706] | +1.2977 [+0.7059, +1.8896] | +1.1029 [+0.1965, +2.0092] | +0.4988 [-0.5071, +1.5046] | +1.7070 [+0.3881, +3.0258] |
| own_skip6 minus BC1 | +16.8306 [+12.9256, +20.7356] | +17.7969 [+8.7977, +26.7961] | +15.8642 [+9.4139, +22.3146] | +12.5901 [+7.4406, +17.7396] | +13.0796 [+9.1479, +17.0114] | +12.1006 [+3.5360, +20.6652] |
| L0_MPC_matched minus ArchB1 | -1.2102 [-2.4275, +0.0071] | -1.3222 [-3.7174, +1.0731] | -1.0982 [-3.6872, +1.4908] | +5.9422 [+3.0261, +8.8582] | +7.7973 [+2.9997, +12.5950] | +4.0870 [+0.1847, +7.9893] |
| L_MPC_matched minus ArchB1 | -3.3286 [-4.8193, -1.8378] | -3.2948 [-6.1278, -0.4618] | -3.3623 [-6.6413, -0.0833] | +0.2037 [-2.5160, +2.9234] | +0.1155 [-4.0802, +4.3113] | +0.2919 [-3.0133, +3.5971] |
| one_move_MPC minus ArchB1 | -1.9405 [-3.3690, -0.5119] | -2.0798 [-4.9356, +0.7760] | -1.8011 [-4.7951, +1.1929] | +0.8167 [-1.3599, +2.9933] | +0.0937 [-3.1498, +3.3372] | +1.5396 [-1.3628, +4.4421] |
| BC_MPC_student_L1 minus ArchB1 | -3.3301 [-4.8424, -1.8178] | -3.5614 [-6.6449, -0.4778] | -3.0988 [-6.1750, -0.0226] | -0.2862 [-2.3772, +1.8048] | -0.4050 [-4.2137, +3.4036] | -0.1673 [-2.2323, +1.8976] |
| own_skip6 minus ArchB1 | +13.5005 [+9.5211, +17.4799] | +14.2355 [+4.3505, +24.1206] | +12.7654 [+7.0650, +18.4658] | +12.3039 [+6.3567, +18.2512] | +12.6746 [+7.1390, +18.2102] | +11.9333 [+3.6984, +20.1682] |
| Restricted MPC minus RL0 | -14.9991 [-17.2465, -12.7518] | -14.3005 [-18.1940, -10.4070] | -15.6978 [-20.6209, -10.7746] | -20.7196 [-25.2823, -16.1569] | -21.7442 [-28.5545, -14.9338] | -19.6950 [-28.5273, -10.8627] |
| Restricted MPC minus BC0 | -0.0382 [-0.1570, +0.0806] | -0.0133 [-0.1905, +0.1640] | -0.0631 [-0.3523, +0.2262] | +0.2885 [-0.6156, +1.1925] | +0.1942 [-0.8036, +1.1921] | +0.3827 [-1.7240, +2.4893] |
| Restricted MPC minus ArchB0 | -1.1833 [-1.6738, -0.6927] | -1.2725 [-1.5376, -1.0075] | -1.0940 [-2.4761, +0.2882] | +4.6103 [+0.6453, +8.5753] | +7.2063 [+1.1732, +13.2395] | +2.0143 [-0.8315, +4.8601] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | -13.9910 [-16.5861, -11.3958] | -14.7917 [-21.2683, -8.3150] | -13.1903 [-16.4540, -9.9265] | -10.6084 [-12.4319, -8.7848] | -15.3729 [-19.0532, -11.6926] | -5.8438 [-8.8292, -2.8584] |
| Retention margin | -11.4384 [-14.6203, -8.2565] | -12.7037 [-20.1166, -5.2908] | -10.1730 [-14.6249, -5.7212] | -14.4504 [-17.9099, -10.9909] | -18.7440 [-23.7720, -13.7160] | -10.1567 [-15.7644, -4.5490] |
| BC live W + V | +1.5796 [+1.1059, +2.0533] | +1.6019 [+0.9666, +2.2371] | +1.5573 [+0.3367, +2.7779] | +3.1378 [+2.0693, +4.2064] | +4.9124 [+3.0837, +6.7411] | +1.3632 [+0.4018, +2.3247] |
| BC retention margin | +0.4634 [+0.1051, +0.8216] | +0.6743 [-0.0424, +1.3910] | +0.2524 [-0.2681, +0.7729] | +1.3491 [+0.4541, +2.2442] | +1.8627 [+0.9383, +2.7871] | +0.8355 [-0.9762, +2.6473] |
| ArchB live W + V | -4.5398 [-5.4347, -3.6449] | -4.5230 [-6.5246, -2.5213] | -4.5566 [-6.2183, -2.8949] | -2.2411 [-3.3068, -1.1754] | -0.1869 [-1.5581, +1.1843] | -4.2953 [-5.6640, -2.9266] |
| ArchB retention margin | -1.7216 [-3.0321, -0.4112] | -1.6278 [-4.3541, +1.0986] | -1.8155 [-4.4657, +0.8347] | -3.2589 [-6.3794, -0.1384] | -5.5544 [-9.4919, -1.6170] | -0.9634 [-4.4717, +2.5450] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm (ArchB = paired-branch simulator RL) | A mean Y | B mean Y | Stressed Y |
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
| RL0_hybrid | 788.29300 | 792.63398 | 734.45367 |
| RL1_hybrid | 799.41862 | 800.99573 | 744.31326 |
| RL1_hybrid_plain | 795.64809 | 797.04514 | 753.44592 |
| RL_drop_L0 | 799.16340 | 802.32936 | 734.12862 |
| RL_drop_L1 | 799.46900 | 802.76835 | 731.29129 |
| RL1_scratch72 | 784.82680 | 788.89807 | 726.16567 |
| RL1_online24 | 784.93756 | 788.47679 | 723.47980 |
| RL1_offline_only | 813.28064 | 818.43384 | 735.56271 |
| BC_MPC_student_L1 | 771.75332 | 774.93560 | 707.50572 |
| BC_MPC_student_L0 | 774.00575 | 776.99929 | 713.44564 |
| ArchB_L0 | 775.26503 | 778.03017 | 709.12380 |
| ArchB_L1 | 775.31468 | 778.03440 | 707.79189 |
| ArchB_plain | 773.91849 | 776.86556 | 706.94474 |
| ArchB_drop_L0 | 774.86209 | 778.30542 | 710.96896 |
| ArchB_drop_L1 | 775.18352 | 777.81606 | 712.22558 |

#### Broad

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 790.4635 [786.7914, 794.1356] | 194.5584 | 401.3467 | 595.9051 | 832.1096 | 15.4219 | 28.0703 | 100.0000% | 98.7452% | 24.9674 |
| RL1_hybrid | 800.2072 [795.5333, 804.8810] | 190.3111 | 419.5849 | 609.8960 | 835.6555 | 14.6875 | 25.1406 | 100.0000% | 98.7405% | 25.4762 |
| RL1_hybrid_plain | 796.3466 [791.9142, 800.7790] | 194.8488 | 406.6490 | 601.4978 | 833.3968 | 20.3672 | 31.3203 | 100.0000% | 98.7448% | 25.1088 |
| RL_drop_L0 | 800.7464 [797.0888, 804.4040] | 191.2482 | 418.2500 | 609.4982 | 854.5671 | 10.1953 | 25.8750 | 100.0000% | 98.7462% | 25.8687 |
| RL_drop_L1 | 801.1187 [797.7824, 804.4550] | 190.3642 | 420.3902 | 610.7544 | 839.7049 | 8.1875 | 25.6797 | 100.0000% | 98.7448% | 25.6560 |
| RL1_scratch72 | 786.8624 [782.7244, 791.0004] | 194.5717 | 397.7189 | 592.2907 | 824.2283 | 9.0156 | 21.8594 | 100.0000% | 98.7433% | 24.7536 |
| RL1_online24 | 786.7072 [783.0440, 790.3704] | 192.8222 | 401.0628 | 593.8850 | 842.3947 | 8.1875 | 39.9922 | 100.0000% | 98.7401% | 25.0413 |
| RL1_offline_only | 815.8572 [811.2548, 820.4597] | 194.6234 | 426.6103 | 621.2338 | 835.7903 | 11.1875 | 25.8047 | 100.0000% | 98.7430% | 25.5395 |
| BC_MPC_student_L1 | 773.3445 [770.2310, 776.4579] | 188.8949 | 395.5548 | 584.4496 | 813.8914 | 7.0625 | 21.8516 | 100.0000% | 98.7437% | 24.6621 |
| BC_MPC_student_L0 | 775.5025 [772.2944, 778.7106] | 189.4733 | 396.5559 | 586.0292 | 813.6221 | 9.5000 | 22.4453 | 100.0000% | 98.7437% | 24.6668 |
| ArchB_L0 | 776.6476 [773.4266, 779.8686] | 190.1646 | 396.3183 | 586.4830 | 824.7979 | 5.4375 | 24.5781 | 100.0000% | 98.7509% | 24.8990 |
| ArchB_L1 | 776.6745 [773.1159, 780.2332] | 185.6518 | 405.3709 | 591.0227 | 832.2098 | 3.6094 | 27.4609 | 100.0000% | 98.7459% | 25.2335 |
| ArchB_plain | 775.3920 [772.6001, 778.1839] | 187.1383 | 401.1154 | 588.2537 | 840.5853 | 3.2266 | 43.9375 | 100.0000% | 98.7412% | 25.0897 |
| ArchB_drop_L0 | 776.5838 [773.0133, 780.1542] | 190.1936 | 396.1965 | 586.3901 | 818.3735 | 6.4766 | 23.0859 | 100.0000% | 98.7491% | 24.7478 |
| ArchB_drop_L1 | 776.4998 [772.7648, 780.2348] | 189.6847 | 397.1304 | 586.8151 | 817.9499 | 4.1875 | 23.0938 | 100.0000% | 98.7430% | 24.7687 |

#### H360

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 642.7566 [634.6108, 650.9024] | 140.5210 | 361.7146 | 502.2356 | 682.4072 | 106.3750 | 184.7500 | 100.0000% | 99.4167% | 33.0362 |
| RL1_hybrid | 655.3552 [651.4413, 659.2690] | 137.7467 | 379.8618 | 517.6085 | 681.1771 | 106.1250 | 168.7500 | 100.0000% | 99.4167% | 33.4744 |
| RL1_hybrid_plain | 658.1311 [649.7523, 666.5099] | 139.1270 | 379.8770 | 519.0041 | 683.7213 | 118.1250 | 200.0000 | 100.0000% | 99.4167% | 33.6617 |
| RL_drop_L0 | 636.3473 [630.2424, 642.4523] | 132.5328 | 371.2818 | 503.8146 | 689.1534 | 57.3750 | 171.2500 | 100.0000% | 99.4167% | 33.7112 |
| RL_drop_L1 | 633.3896 [627.1023, 639.6769] | 129.5508 | 374.2880 | 503.8388 | 682.5729 | 35.3750 | 168.7500 | 100.0000% | 99.4167% | 33.6030 |
| RL1_scratch72 | 631.1601 [627.0117, 635.3086] | 139.1164 | 352.9274 | 492.0437 | 668.1805 | 62.3750 | 145.8750 | 100.0000% | 99.4167% | 32.4544 |
| RL1_online24 | 627.8520 [623.3310, 632.3730] | 135.5617 | 356.7286 | 492.2903 | 697.1708 | 53.2500 | 234.6250 | 100.0000% | 99.4167% | 32.9223 |
| RL1_offline_only | 644.1152 [636.6338, 651.5966] | 136.2720 | 371.5713 | 507.8432 | 680.4392 | 80.1250 | 169.5000 | 100.0000% | 99.4167% | 33.2817 |
| BC_MPC_student_L1 | 612.8100 [609.5776, 616.0424] | 128.5404 | 355.7291 | 484.2696 | 661.5930 | 37.6250 | 149.2500 | 100.0000% | 99.4167% | 32.6474 |
| BC_MPC_student_L0 | 620.8182 [615.7713, 625.8651] | 131.6362 | 357.5458 | 489.1820 | 660.7962 | 66.0000 | 151.5000 | 100.0000% | 99.4167% | 32.6181 |
| ArchB_L0 | 613.8061 [607.2034, 620.4088] | 126.1377 | 361.5306 | 487.6683 | 675.6309 | 31.6250 | 162.8750 | 100.0000% | 99.4167% | 33.5736 |
| ArchB_L1 | 613.2150 [608.6307, 617.7994] | 125.3598 | 362.4954 | 487.8552 | 668.2105 | 18.5000 | 170.6250 | 100.0000% | 99.4167% | 33.1623 |
| ArchB_plain | 611.5439 [607.1373, 615.9505] | 124.6899 | 362.1641 | 486.8540 | 691.2878 | 14.8750 | 246.5000 | 100.0000% | 99.4167% | 33.3111 |
| ArchB_drop_L0 | 615.9066 [609.8736, 621.9396] | 127.5179 | 360.8708 | 488.3887 | 665.5634 | 39.8750 | 155.7500 | 100.0000% | 99.4167% | 33.1372 |
| ArchB_drop_L1 | 617.6724 [611.3076, 624.0372] | 125.9250 | 365.8224 | 491.7474 | 665.0600 | 16.0000 | 155.6250 | 100.0000% | 99.4167% | 33.3053 |

#### H600

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 826.1508 [816.4755, 835.8261] | 232.1078 | 361.9352 | 594.0430 | 853.9620 | 37.3750 | 22.7500 | 100.0000% | 98.8281% | 19.8797 |
| RL1_hybrid | 833.2714 [823.9944, 842.5483] | 233.3846 | 366.5022 | 599.8868 | 844.4070 | 38.8750 | 18.2500 | 100.0000% | 98.8628% | 19.8362 |
| RL1_hybrid_plain | 848.7607 [829.3570, 868.1645] | 238.8120 | 371.1368 | 609.9488 | 854.2091 | 65.2500 | 29.8750 | 100.0000% | 98.8542% | 20.0334 |
| RL_drop_L0 | 831.9099 [822.8710, 840.9488] | 238.1062 | 355.6975 | 593.8037 | 857.0530 | 42.5000 | 20.1250 | 100.0000% | 98.8368% | 19.7587 |
| RL_drop_L1 | 829.1930 [820.0854, 838.3005] | 236.4751 | 356.2427 | 592.7178 | 843.9151 | 40.3750 | 20.1250 | 100.0000% | 98.8542% | 19.6098 |
| RL1_scratch72 | 821.1712 [812.7180, 829.6245] | 234.2783 | 352.6146 | 586.8929 | 842.2790 | 30.5000 | 15.7500 | 100.0000% | 98.8628% | 19.6327 |
| RL1_online24 | 819.1076 [810.3145, 827.9008] | 232.4582 | 354.1912 | 586.6494 | 858.8996 | 28.5000 | 33.6250 | 100.0000% | 98.8455% | 19.7578 |
| RL1_offline_only | 827.0102 [812.7932, 841.2272] | 227.1166 | 372.7770 | 599.8936 | 845.7799 | 28.1250 | 18.3750 | 100.0000% | 98.8542% | 20.2172 |
| BC_MPC_student_L1 | 802.2014 [789.5453, 814.8575] | 222.0050 | 358.1914 | 580.1964 | 828.3313 | 21.7500 | 14.5000 | 100.0000% | 98.8455% | 19.7806 |
| BC_MPC_student_L0 | 806.0731 [792.4811, 819.6652] | 224.5135 | 357.0462 | 581.5596 | 827.5516 | 27.6250 | 16.2500 | 100.0000% | 98.8455% | 19.6542 |
| ArchB_L0 | 804.4415 [790.4967, 818.3864] | 221.4517 | 361.5382 | 582.9898 | 846.3840 | 19.0000 | 19.6250 | 100.0000% | 98.8889% | 20.1698 |
| ArchB_L1 | 802.3687 [790.9452, 813.7923] | 215.0836 | 372.2016 | 587.2852 | 856.1477 | 13.3750 | 27.7500 | 100.0000% | 98.8628% | 20.5873 |
| ArchB_plain | 802.3456 [793.0738, 811.6174] | 216.2251 | 369.8954 | 586.1205 | 871.9833 | 13.2500 | 48.3750 | 100.0000% | 98.8542% | 20.5619 |
| ArchB_drop_L0 | 806.0313 [793.5807, 818.4819] | 222.5533 | 360.9247 | 583.4780 | 834.8081 | 20.8750 | 15.8750 | 100.0000% | 98.8889% | 19.9742 |
| ArchB_drop_L1 | 806.7788 [790.8858, 822.6718] | 221.4256 | 363.9276 | 585.3532 | 833.3368 | 17.8750 | 15.8750 | 100.0000% | 98.8542% | 20.0369 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | -9.1754 [-13.9681, -4.3827] | +5.8073 [+4.0797, +7.5349] | +1.6376 [-2.2306, +5.5057] | +3.9964 [+0.1457, +7.8471] | -1.5857 [-3.7707, +0.5993] | 752.69195 | 715.82731 | 715.68001 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | -12.4820 [-19.6074, -5.3566] | +8.3186 [+5.5235, +11.1136] | +1.0049 [-2.5706, +4.5805] | +3.5103 [-2.7128, +9.7334] | -2.3650 [-4.8864, +0.1564] | 664.21887 | 620.39766 | 621.73176 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | -5.8688 [-9.8296, -1.9080] | +3.2961 [+1.1263, +5.4659] | +2.2702 [-2.7938, +7.3341] | +4.4825 [+0.4733, +8.4917] | -0.8064 [-3.6011, +1.9882] | 841.16504 | 811.25697 | 809.62826 |
| launch | +8.4014 [+5.8533, +10.9494] | -7.6234 [-12.4274, -2.8194] | +8.4889 [+5.6813, +11.2965] | +1.4581 [-1.3248, +4.2410] | +2.7612 [-1.4339, +6.9563] | +0.9508 [-1.4780, +3.3796] | 742.48404 | 705.17148 | 707.81331 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | -9.0013 [-14.9818, -3.0209] | +10.9389 [+7.2537, +14.6240] | +0.9399 [-1.4422, +3.3219] | +2.7270 [-3.2425, +8.6966] | +0.0095 [-1.6982, +1.7173] | 651.84289 | 610.36816 | 613.15879 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | -6.2455 [-11.9670, -0.5240] | +6.0389 [+1.8920, +10.1859] | +1.9763 [-1.8350, +5.7876] | +2.7954 [-1.1993, +6.7901] | +1.8921 [-1.5262, +5.3103] | 833.12520 | 799.97480 | 802.46784 |
| fixed | +0.0000 [+0.0000, +0.0000] | +5.8983 [+1.3910, +10.4055] | +0.3843 [-1.4886, +2.2573] | -0.7327 [-4.3050, +2.8396] | +9.0597 [+5.2674, +12.8520] | -0.2979 [-2.0250, +1.4291] | 825.00785 | 811.16447 | 816.45378 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +2.3187 [-2.3802, +7.0175] | -1.8327 [-2.9548, -0.7106] | -1.5683 [-3.2916, +0.1551] | +8.1417 [+3.2350, +13.0483] | -0.0878 [-0.8849, +0.7093] | 702.36328 | 691.29008 | 690.84578 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +9.4779 [+3.5242, +15.4315] | +2.6014 [-1.4226, +6.6253] | +0.1029 [-5.9863, +6.1920] | +9.9777 [+6.3521, +13.6034] | -0.5081 [-3.9377, +2.9215] | 947.65241 | 931.03887 | 942.06178 |
| split | +0.0000 [+0.0000, +0.0000] | +5.8983 [+1.3910, +10.4055] | +0.3843 [-1.4886, +2.2573] | -0.7327 [-4.3050, +2.8396] | +8.9640 [+4.9428, +12.9852] | -0.2979 [-2.0250, +1.4291] | 825.00785 | 811.16447 | 816.45378 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +2.3187 [-2.3802, +7.0175] | -1.8327 [-2.9548, -0.7106] | -1.5683 [-3.2916, +0.1551] | +7.9480 [+2.5441, +13.3519] | -0.0878 [-0.8849, +0.7093] | 702.36328 | 691.29008 | 690.84578 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +9.4779 [+3.5242, +15.4315] | +2.6014 [-1.4226, +6.6253] | +0.1029 [-5.9863, +6.1920] | +9.9800 [+6.2929, +13.6672] | -0.5081 [-3.9377, +2.9215] | 947.65241 | 931.03887 | 942.06178 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 744.31326 | 742.62013 | -1.6931 [-3.7872, +0.4010] | -8.1665 [-10.8880, -5.4450] |
| BC_MPC_student_L1 | 707.50572 | 714.63742 | +7.1317 [+4.4582, +9.8052] | -1.1918 [-3.7576, +1.3740] |
| ArchB_L1 | 707.79189 | 712.16572 | +4.3738 [+2.6909, +6.0567] | -3.0419 [-6.4128, +0.3289] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid had no positive gain to remove (-9.85958 to -8.16646 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+5.93992 to -1.19178 s/pax).

ArchB_L1 lost its positive gain after shuffling (+1.33190 to -3.04193 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 29.86120 | 25.27214 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 31.76555 | 19.73391 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 30.52650 | 27.10017 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 16.17113 | 12.24005 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 31.75625 | 25.44549 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 42.54516 | 19.58417 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 36.42441 | 27.54158 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 21.18156 | 12.26172 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 19.21582 | 27.42708 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 21.12005 | 16.50712 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 33.04796 | 35.60590 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 15.11992 | 11.70807 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 23.19727 | 28.83738 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 31.06992 | 16.39071 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 33.85384 | 35.70862 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 18.03294 | 12.11354 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | -0.10482 | -0.78611 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.20625 | -0.64307 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | -0.25124 | -0.50252 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.49328 | 0.44406 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 0.28314 | -1.31823 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | -0.49875 | -0.03620 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.02845 | -0.58793 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | -0.15238 | 0.53516 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | -0.46300 | 0.11806 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 1.0) | -0.01035 | 1.08299 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.66656 | 0.36675 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.52852 | 0.94670 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -1.78353 | -0.71137 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 1.0) | -0.45918 | 0.31502 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.58062 | 0.31887 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.79251 | 1.12465 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 3.51159 | 12.31441 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 1.06488 | 7.51677 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 1.73320 | 16.56302 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 1.27273 | 7.79323 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 1.88138 | 12.60955 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | 0.40504 | 6.61755 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 5.62676 | 16.73620 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 3.10883 | 7.43396 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 4.19477 | 35.35865 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 3.55391 | 29.12726 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 6.43631 | 25.10807 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 7.30215 | 16.70078 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 3.05849 | 35.46571 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | 0.16732 | 28.13142 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 7.70258 | 24.37688 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 7.34740 | 16.49314 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -1.59688 s/pax with SD 11.11245. It was negative on 50.595% of decisions. The 12,634 reference actions had a mean residual of **-1.4994458791587815 s/pax** and the remaining actions -1.73567 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -19.489580 s/pax on reference actions. The measured expectile minus mean was -17.990134 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 2.523% | -12.03077 | 128 | 44 | 77 | 47 | 94.531% | 54.708% | 2.407683 | 0.457722 |
| ArchB_L1 | 16 | 1.752% | -10.30959 | 128 | 40 | 82 | 28 | 95.312% | 62.683% | 0.701408 | 0.162334 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 120 | 54.863% | 2.455869 |
| ArchB_L1 | 128 | 119 | 64.881% | 0.695141 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 10.93 |
| ArchB_L1 | 8 | 8 | 256 | 11.38 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.659108 | 0.379350 | 0.989074 | 1.197510 | 1.325484 | 0 |
| one_move_MPC | 0.466288 | 0.264473 | 0.353659 | 0.398528 | 0.436057 | 0 |
| BC_MPC_student_L0 | 2.265399 | 0.452889 | 0.523348 | 0.580288 | 1.052939 | 0 |
| BC_MPC_student_L1 | 0.664809 | 0.437177 | 0.517391 | 0.562154 | 0.669973 | 0 |
| RL1_hybrid | 0.611342 | 0.428667 | 0.521469 | 0.576553 | 1.154797 | 0 |
| ArchB_L1 | 0.758263 | 0.426445 | 0.518103 | 0.565780 | 0.737142 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions on both highlighted cells on each of the four Panel A days under link_one. The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denials. Native stop and trip outputs are reconciled independently.

| Arm (ArchB = paired-branch simulator RL) | Episodes | Visit diffs | Passenger diffs | Premature | Missed | Teleports | Warnings | Metric diffs | Max abs ΔY |
|---|---|---|---|---|---|---|---|---|---|
| L0_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| L_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| one_move_MPC | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL0_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL1_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 16.98 s.

The 4,864 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

## Training seed 43

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | FAIL | A, B -0.257519, +0.397031 |
| RL | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -24.462849, -25.325945, -23.599753 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 -22.633301 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -24.443838 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -24.065831 |
| RL | Engineering margin | FAIL | RL1 loss +24.443838, p99 0.715126 vs 1.096433 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +24.065831 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 38.950547 s/pax vs one_move_MPC at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 55.403212 s/pax vs BC_MPC_student_L1 at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| RL | Start value | PASS | MAPE 2.8937% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 45.1603%, 119/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.757836, +1.892414 |
| BC | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -0.707647, -0.857664, -0.557630 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -2.969837 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.378007 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.010104 |
| BC | Engineering margin | PASS | BC1 loss +0.378007, p99 0.702225 vs 1.096433 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.010104 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.008681 pp vs own_skip6 at (600, 'sigma_75', 0.5, 1.0), limit 0.1 |
| BC | Core harm | PASS | 1.847461 s/pax vs L_MPC_matched at (600, 'sigma_75', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 0.995660 s/pax vs L0_MPC_matched at (600, 'sigma_75', 0.5, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | FAIL | A, B -3.724019, -3.011022 |
| ArchB | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -6.332927, -8.024305, -4.641549 |
| ArchB | Day-shuffle falsification | FAIL | Restricted minus shuffled ArchB1 -5.775436 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -5.736596 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -5.358589 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +5.736596, p99 0.736219 vs 1.096433 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +5.358589 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 10.995312 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| ArchB | Background harm | FAIL | 16.020110 s/pax vs BC_MPC_student_L1 at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 2.5356% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 56.2500%, 120/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | -346.294% | -249.688% | -541.834% | +22.39522 | +0.07462 | +24.29460 | +24.44384 |
| BC | 67.668% | 68.835% | 65.307% | +0.08476 | +0.25049 | -0.12298 | +0.37801 |
| ArchB | -30.359% | -24.459% | -42.301% | +0.25070 | -1.29895 | +8.33450 | +5.73660 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 413.26 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 826.36486 | 10.4231 | 12634 | 0.13446514024611547 | -29.673611343568098 | 10000 | 170.89 |
| RL0_hybrid | 0.05 | 820.64208 | 10.0066 | 12634 | -1.983987131311119 | -9.638376039732375 | 10000 | 171.27 |
| RL1_hybrid | 0.01 | 853.28860 | 10.4455 | 12634 | -0.7438722101078659 | -24.76056927108103 | 10000 | 151.43 |
| RL1_hybrid | 0.05 | 822.62680 | 10.1886 | 12634 | -0.8155371437041381 | -21.41819899392369 | 10000 | 156.82 |
| RL1_hybrid_plain | 0.01 | 827.08085 | 13.3542 | 12634 | -1.2831610122630557 | -31.134132714269885 | 10000 | 147.20 |
| RL1_hybrid_plain | 0.05 | 814.48738 | 12.2235 | 12634 | 1.1441490651189343 | -43.02132128704184 | 10000 | 148.80 |
| RL_drop | 0.01 | 834.07876 | 12.7794 | 12634 | -0.2601225569186341 | -37.076596909862886 | 10000 | 151.62 |
| RL_drop | 0.05 | 834.63451 | 10.6383 | 12634 | -1.0812185340704357 | -21.974557262723494 | 10000 | 149.45 |
| BC_MPC_student_L1 | BC | 782.83920 | — | — | — | — | 10000 | 138.39 |
| BC_MPC_student_L0 | BC | 784.36443 | — | — | — | — | 10000 | 138.53 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 820.64208 | 1 | 808.96342 | 24 | 10752 | 61 | 851 | -0.16406761492058133 | -0.16406761492058133 | 900 | 68.86 |
| RL1_hybrid | 0.05 | 822.62680 | 1 | 807.98747 | 24 | 10752 | 61 | 765 | 0.3390072110143336 | 0.3390072110143336 | 900 | 68.41 |
| RL1_hybrid_plain | 0.05 | 814.48738 | 1 | 806.80461 | 24 | 10752 | 61 | 1092 | -0.12603053453627025 | -0.12603053453627025 | 900 | 69.29 |
| RL_drop | 0.01 | 834.07876 | 1 | 805.50257 | 24 | 10752 | 61 | 627 | 0.11717088753071157 | 0.11717088753071157 | 900 | 90.39 |
| RL1_scratch72 | none | 800.87422 | 0 | 800.87422 | 72 | 32256 | 61 | — | — | — | 2700 | 246.25 |
| RL1_online24 | none | 800.87422 | 4 | 796.15924 | 24 | 10752 | 61 | 5085 | 2.7783225719545577 | -59.83092856928884 | 900 | 93.72 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 783.19270 | 783.00637 | 783.05424 | **782.83920** | 783.09891 | 8000 |
| BC_MPC_student_L0 | **784.36443** | 784.85731 | 785.24097 | 785.06908 | 784.93911 | 2000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.064690 | 97.405% | 18466 | 841 | 462 | 307 | 732 | 696 |
| BC_MPC_student_L0 | 0.053050 | 98.065% | 18390 | 776 | 519 | 257 | 605 | 957 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 791.12626 | 792.08840 | 791.48794 | 1000 | — | 194.47 | 20.00 | 15.71 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2805 | 1.2317123 | 0.0 | 788.20747 | 790.36546 | 790.67840 | 1000 | — | 245.40 | 18.47 | 14.52 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2758 | 1.2486102 | 0.0 | 783.53470 | 783.99380 | 786.31710 | 1000 | yes | 239.71 | 18.56 | 13.40 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.53270 | 791.88418 | 794.41158 | 1000 | — | 199.16 | 21.41 | 14.56 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2785 | 1.2928569 | 0.0 | 787.55484 | 787.31086 | 789.56909 | 2000 | — | 253.02 | 18.61 | 15.67 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2730 | 1.2867302 | 0.0 | 786.62022 | 787.37715 | 788.44711 | 1000 | yes | 247.26 | 19.99 | 14.61 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.65112 | 791.29851 | 791.62130 | 1000 | — | 194.53 | 21.24 | 15.99 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2783 | 1.2265258 | 0.0 | 786.53964 | 788.58028 | 788.05785 | 1000 | yes | 252.92 | 18.27 | 15.25 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2735 | 1.2201221 | 0.0 | 790.00807 | 788.57932 | 790.51366 | 2000 | — | 243.64 | 19.41 | 14.57 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 792.63655 | 791.64749 | 791.63063 | 3000 | — | 196.99 | 20.49 | 27.61 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2778 | 1.1967722 | 0.0 | 784.75715 | 788.49641 | 788.20345 | 1000 | yes | 253.59 | 20.82 | 27.78 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2747 | 1.1561548 | 0.0 | 785.30867 | 786.69804 | 787.91021 | 1000 | — | 248.91 | 14.57 | 20.54 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,367 | 233,900,998 | 2,623,369 | 2,570.54 | 72 | 6,525,068 | 72,576 | 9,000 | 780.29 |
| ArchB_L1 | 24 | 1,536 | 8,319 | 232,006,613 | 2,606,737 | 2,557.85 | 72 | 6,533,914 | 72,576 | 9,000 | 804.35 |
| ArchB_plain | 24 | 1,536 | 8,322 | 230,383,564 | 2,606,058 | 2,552.03 | 72 | 6,515,773 | 72,576 | 9,000 | 795.88 |
| ArchB_drop | 24 | 1,536 | 8,329 | 233,230,151 | 2,611,727 | 2,561.48 | 144 | 13,144,709 | 145,152 | 9,000 | 831.35 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 53 | 19.172 | 10.979 |
| 1 | 192 | 0 | 0 | 13.964 | 13.964 |
| 2 | 192 | 0 | 0 | 13.302 | 13.302 |
| 3 | 192 | 0 | 0 | 10.198 | 10.198 |
| 4 | 192 | 3 | 0 | 12.302 | 12.302 |
| 5 | 192 | 12 | 0 | 15.000 | 15.000 |
| 6 | 192 | 43 | 1 | 11.792 | 11.714 |
| 7 | 192 | 114 | 14 | 9.760 | 10.802 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | 24933135290daf2ea8bd9a02734c0b5eaa9e87559d29cf4305737bd0e48c6846 |
| RL1_hybrid | 505d7d24be69237d92f8c7d3246a0d45f0fd5c46476bbfdeec03d70069b2f320 |
| RL1_hybrid_plain | e7418ae661226403d5cd58791cb66f8a65a2361558699adc33d510aa16b186a1 |
| RL_drop | cdb63dc8f1837813d8bb4e557860db1f057beea42957669fa11a24e75565072e |
| RL1_scratch72 | e7dc4db3815edde554cc4a75c8d24e0ef0c17e3fa0afa6fd5a80e8e859980e4d |
| RL1_online24 | 714a1f754c7819b8b06d3ce5ae3291fe371ddb689123d659b1cfa6840fef2d0d |
| RL1_offline_only | 562efeadd956183be0ae91448945baa1956a7cf9132e67d219f0e42d680ffca1 |
| BC_MPC_student_L1 | 06eea3e4ccc71a8fbc154d60caef67ebdb91a9698edde060e6d8e421541a8dab |
| BC_MPC_student_L0 | 1137043e2874180c3165501e6b7687836e00a57a0c07937390ffc8aebb279983 |
| ArchB_L0 | 9cbc7657fbe89d95f828948e90a7193423832a969398bfc265e0da1090d3c474 |
| ArchB_L1 | 30c58a98a2c2b2318fab49e62317e59966900fccbae43aa945fc16b26c6c4252 |
| ArchB_plain | 7546964025c0d74d5fb4b22dce3086462ef15d5e17fe66c49c1527c0b472a01d |
| ArchB_drop | 01a5e3f1f8d8f98d278979d26cd560b6b7af80296d7b5fa0172764cf68a80600 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +0.0698 [-1.7240, +1.8635] | -0.2575 [-3.2393, +2.7243] | +0.3970 [-3.7963, +4.5903] | -19.8721 [-26.6703, -13.0738] | -19.1805 [-27.6066, -10.7545] | -20.5636 [-27.3738, -13.7534] |
| BC live | +1.8251 [+1.4121, +2.2382] | +1.7578 [+0.8337, +2.6820] | +1.8924 [+1.1459, +2.6390] | +3.8831 [+1.9416, +5.8247] | +5.2878 [+1.2456, +9.3300] | +2.4785 [+1.1688, +3.7883] |
| ArchB live | -3.3675 [-4.3000, -2.4351] | -3.7240 [-6.0751, -1.3729] | -3.0110 [-3.9927, -2.0293] | -1.7421 [-4.6151, +1.1308] | -1.8789 [-6.2682, +2.5105] | -1.6054 [-5.9446, +2.7338] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | +0.3246 [-0.4416, +1.0907] | +0.4938 [+0.0807, +0.9070] | +0.1553 [-1.9888, +2.2995] | +0.6403 [-0.9355, +2.2162] | -0.2686 [-1.3706, +0.8334] | +1.5493 [-0.6761, +3.7747] |
| ArchB dropout live | -0.2542 [-0.9707, +0.4624] | -0.1148 [-1.7950, +1.5654] | -0.3936 [-1.5707, +0.7835] | -1.1782 [-3.8569, +1.5006] | +0.5648 [-2.5617, +3.6912] | -2.9211 [-6.6091, +0.7669] |
| ArchB prior gain | -3.8335 [-4.6919, -2.9750] | -4.3659 [-5.8790, -2.8529] | -3.3010 [-4.7241, -1.8778] | -2.9361 [-4.0289, -1.8432] | -1.6705 [-3.6825, +0.3414] | -4.2016 [-6.4019, -2.0013] |
| Prior gain | -0.6785 [-2.1781, +0.8211] | -0.8331 [-2.3522, +0.6860] | -0.5239 [-4.5909, +3.5430] | -21.9546 [-25.7150, -18.1942] | -21.1695 [-24.6642, -17.6748] | -22.7398 [-28.4932, -16.9864] |
| Online gain | +13.2871 [+10.4073, +16.1669] | +12.5869 [+4.9858, +20.1881] | +13.9872 [+10.9847, +16.9898] | -3.9624 [-9.8564, +1.9315] | -4.2990 [-11.0867, +2.4886] | -3.6258 [-14.1827, +6.9310] |
| Warm vs 24 | -10.1712 [-13.1915, -7.1510] | -11.7181 [-13.9141, -9.5220] | -8.6244 [-16.1163, -1.1324] | -13.7101 [-18.2321, -9.1880] | -17.6489 [-24.6153, -10.6826] | -9.7712 [-17.9099, -1.6324] |
| Warm vs 72 | -7.6148 [-9.4972, -5.7324] | -7.3283 [-10.8777, -3.7790] | -7.9012 [-12.0000, -3.8024] | -24.0673 [-28.1803, -19.9543] | -26.3696 [-29.6183, -23.1210] | -21.7650 [-29.3033, -14.2266] |
| L0_MPC_matched minus RL1 | -22.3255 [-24.6446, -20.0063] | -22.8861 [-27.9586, -17.8135] | -21.7649 [-25.9615, -17.5682] | -30.4291 [-35.1385, -25.7196] | -31.2469 [-36.7422, -25.7516] | -29.6112 [-39.8880, -19.3344] |
| L_MPC_matched minus RL1 | -24.4438 [-26.6796, -22.2081] | -24.8587 [-30.2186, -19.4987] | -24.0290 [-27.5449, -20.5131] | -36.1675 [-41.8995, -30.4356] | -38.9287 [-44.4221, -33.4353] | -33.4064 [-45.3833, -21.4295] |
| one_move_MPC minus RL1 | -23.0557 [-25.4277, -20.6837] | -23.6437 [-29.3795, -17.9079] | -22.4677 [-25.9786, -18.9569] | -35.5546 [-41.5273, -29.5818] | -38.9505 [-44.4727, -33.4284] | -32.1586 [-43.7404, -20.5768] |
| BC_MPC_student_L1 minus RL1 | -24.0658 [-26.4808, -21.6509] | -24.5714 [-30.1243, -19.0184] | -23.5603 [-27.6512, -19.4694] | -35.7216 [-41.8206, -29.6227] | -38.3986 [-43.8514, -32.9459] | -33.0446 [-45.7192, -20.3700] |
| own_skip6 minus RL1 | -7.6148 [-9.4972, -5.7324] | -7.3283 [-10.8777, -3.7790] | -7.9012 [-12.0000, -3.8024] | -24.0673 [-28.1803, -19.9543] | -26.3696 [-29.6183, -23.1210] | -21.7650 [-29.3033, -14.2266] |
| L0_MPC_matched minus BC1 | +1.7404 [+1.4072, +2.0735] | +1.6853 [+0.9850, +2.3856] | +1.7954 [+1.1418, +2.4490] | +5.2926 [+3.5672, +7.0180] | +7.1517 [+3.7961, +10.5074] | +3.4334 [+0.4206, +6.4462] |
| L_MPC_matched minus BC1 | -0.3780 [-0.7457, -0.0103] | -0.2873 [-0.8742, +0.2996] | -0.4687 [-1.3304, +0.3930] | -0.4459 [-1.4641, +0.5723] | -0.5301 [-1.2122, +0.1520] | -0.3618 [-2.0365, +1.3130] |
| one_move_MPC minus BC1 | +1.0101 [+0.6503, +1.3699] | +0.9277 [+0.2815, +1.5738] | +1.0925 [+0.2982, +1.8869] | +0.1670 [-0.6818, +1.0159] | -0.5519 [-1.8640, +0.7602] | +0.8860 [-1.0146, +2.7866] |
| own_skip6 minus BC1 | +16.4510 [+12.5885, +20.3136] | +17.2431 [+8.4170, +26.0691] | +15.6590 [+9.0274, +22.2907] | +11.6543 [+6.2236, +17.0850] | +12.0290 [+8.4020, +15.6559] | +11.2796 [+1.8855, +20.6738] |
| L0_MPC_matched minus ArchB1 | -3.6182 [-4.3232, -2.9133] | -3.9652 [-4.6601, -3.2702] | -3.2713 [-4.9757, -1.5669] | +3.8786 [+1.2404, +6.5169] | +6.5725 [+2.6295, +10.5156] | +1.1847 [-3.0951, +5.4645] |
| L_MPC_matched minus ArchB1 | -5.7366 [-6.8079, -4.6653] | -5.9378 [-6.7741, -5.1015] | -5.5354 [-8.4899, -2.5808] | -1.8599 [-4.5715, +0.8518] | -1.1093 [-3.7550, +1.5365] | -2.6105 [-6.7721, +1.5511] |
| one_move_MPC minus ArchB1 | -4.3485 [-5.3700, -3.3270] | -4.7228 [-5.8844, -3.5612] | -3.9741 [-6.5285, -1.4198] | -1.2469 [-3.3684, +0.8746] | -1.1311 [-3.1511, +0.8889] | -1.3627 [-4.3388, +1.6134] |
| BC_MPC_student_L1 minus ArchB1 | -5.3586 [-6.2351, -4.4821] | -5.6505 [-6.8320, -4.4689] | -5.0667 [-7.1932, -2.9402] | -1.4139 [-3.4801, +0.6523] | -0.5792 [-3.2494, +2.0910] | -2.2487 [-6.0405, +1.5431] |
| own_skip6 minus ArchB1 | +11.0925 [+7.4013, +14.7836] | +11.5926 [+3.4977, +19.6874] | +10.5924 [+3.6676, +17.5171] | +10.2404 [+5.2092, +15.2716] | +11.4498 [+8.1513, +14.7484] | +9.0309 [+0.6204, +17.4414] |
| Restricted MPC minus RL0 | -22.3952 [-25.4812, -19.3092] | -22.6285 [-28.3290, -16.9280] | -22.1619 [-29.0638, -15.2600] | -10.5570 [-15.0452, -6.0688] | -12.0664 [-19.6373, -4.4955] | -9.0476 [-17.6105, -0.4847] |
| Restricted MPC minus BC0 | -0.0848 [-0.3056, +0.1361] | -0.0725 [-0.5208, +0.3758] | -0.0970 [-0.5555, +0.3615] | +1.4094 [-1.0324, +3.8512] | +1.8639 [-0.7583, +4.4862] | +0.9549 [-1.6412, +3.5510] |
| Restricted MPC minus ArchB0 | -0.2507 [-1.1656, +0.6642] | -0.2411 [-2.0530, +1.5708] | -0.2603 [-2.2077, +1.6871] | +5.6208 [+1.5356, +9.7059] | +8.4514 [+2.0570, +14.8458] | +2.7901 [-3.3560, +8.9363] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | +3.6105 [+2.3719, +4.8492] | +3.3283 [+1.3494, +5.3071] | +3.8928 [+0.9747, +6.8109] | -8.1938 [-12.8048, -3.5827] | -0.2663 [-5.7771, +5.2445] | -16.1212 [-20.6813, -11.5611] |
| Retention margin | -1.6249 [-3.3445, +0.0946] | -1.8356 [-5.0849, +1.4136] | -1.4143 [-5.1742, +2.3457] | -24.4628 [-31.8546, -17.0711] | -25.3259 [-34.6858, -15.9661] | -23.5998 [-31.0824, -16.1171] |
| BC live W + V | +2.4039 [+1.5794, +3.2284] | +2.2673 [+0.6583, +3.8763] | +2.5405 [+0.7993, +4.2816] | +2.6268 [+1.4120, +3.8417] | +3.8193 [+1.8841, +5.7546] | +1.4343 [+0.4774, +2.3913] |
| BC retention margin | +0.1304 [-0.3350, +0.5959] | +0.1797 [-0.7054, +1.0648] | +0.0811 [-0.9344, +1.0966] | -0.7076 [-2.4371, +1.0218] | -0.8577 [-3.2944, +1.5791] | -0.5576 [-1.7896, +0.6744] |
| ArchB live W + V | -2.5143 [-2.9680, -2.0606] | -2.6008 [-3.5220, -1.6795] | -2.4279 [-3.3448, -1.5109] | +2.9607 [+1.3062, +4.6152] | +0.5580 [-2.0375, +3.1536] | +5.3633 [+3.1192, +7.6073] |
| ArchB retention margin | -5.0622 [-6.1225, -4.0019] | -5.3021 [-7.8607, -2.7436] | -4.8223 [-6.4249, -3.2198] | -6.3329 [-9.6780, -2.9878] | -8.0243 [-12.4172, -3.6314] | -4.6415 [-9.9745, +0.6914] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm (ArchB = paired-branch simulator RL) | A mean Y | B mean Y | Stressed Y |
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
| RL0_hybrid | 796.62104 | 799.09810 | 724.29109 |
| RL1_hybrid | 796.87855 | 798.70107 | 744.16314 |
| RL1_hybrid_plain | 796.04549 | 798.17714 | 722.20853 |
| RL_drop_L0 | 792.89568 | 794.28314 | 728.87952 |
| RL_drop_L1 | 792.40185 | 794.12783 | 728.23917 |
| RL1_scratch72 | 789.55022 | 790.79984 | 720.09583 |
| RL1_online24 | 785.16048 | 790.07671 | 730.45309 |
| RL1_offline_only | 809.46549 | 812.68831 | 740.20071 |
| BC_MPC_student_L1 | 772.30717 | 775.14079 | 708.44153 |
| BC_MPC_student_L0 | 774.06501 | 777.03321 | 712.32467 |
| ArchB_L0 | 774.23364 | 777.19646 | 708.11333 |
| ArchB_L1 | 777.95766 | 780.20749 | 709.85547 |
| ArchB_plain | 773.59172 | 776.90651 | 706.91938 |
| ArchB_drop_L0 | 774.76939 | 777.70134 | 709.24522 |
| ArchB_drop_L1 | 774.88418 | 778.09492 | 710.42339 |

#### Broad

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 797.8596 [793.3604, 802.3587] | 185.5446 | 426.7705 | 612.3150 | 868.4790 | 3.9531 | 33.5156 | 100.0000% | 98.7538% | 26.3645 |
| RL1_hybrid | 797.7898 [793.9658, 801.6138] | 189.0853 | 419.6191 | 608.7045 | 855.2385 | 14.1328 | 38.1484 | 100.0000% | 98.7459% | 25.7684 |
| RL1_hybrid_plain | 797.1113 [792.7623, 801.4604] | 188.2750 | 420.5614 | 608.8364 | 826.8317 | 7.5000 | 23.9688 | 100.0000% | 98.7401% | 25.4558 |
| RL_drop_L0 | 793.5894 [789.0789, 798.0999] | 187.9131 | 417.7633 | 605.6763 | 836.6191 | 9.9219 | 26.2109 | 100.0000% | 98.7495% | 25.5659 |
| RL_drop_L1 | 793.2648 [788.9159, 797.6137] | 187.6616 | 417.9416 | 605.6032 | 835.1997 | 9.9688 | 25.9219 | 100.0000% | 98.7448% | 25.5717 |
| RL1_scratch72 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| RL1_online24 | 787.6186 [783.3010, 791.9362] | 193.6979 | 400.2229 | 593.9207 | 870.6590 | 13.8047 | 44.6172 | 100.0000% | 98.7549% | 25.4315 |
| RL1_offline_only | 811.0769 [808.4172, 813.7366] | 190.5680 | 429.9409 | 620.5089 | 843.6341 | 10.7344 | 31.6953 | 100.0000% | 98.7410% | 25.9113 |
| BC_MPC_student_L1 | 773.7240 [770.4538, 776.9942] | 189.2612 | 395.2016 | 584.4628 | 813.7866 | 7.2031 | 21.8047 | 100.0000% | 98.7437% | 24.6332 |
| BC_MPC_student_L0 | 775.5491 [772.4709, 778.6274] | 188.6825 | 398.1842 | 586.8666 | 813.8750 | 8.9141 | 22.1016 | 100.0000% | 98.7448% | 24.7293 |
| ArchB_L0 | 775.7151 [772.3584, 779.0717] | 186.8586 | 401.9979 | 588.8565 | 822.4998 | 3.8047 | 26.1094 | 100.0000% | 98.7480% | 25.0749 |
| ArchB_L1 | 779.0826 [776.1986, 781.9666] | 187.7118 | 403.6590 | 591.3708 | 824.6259 | 5.2734 | 25.7500 | 100.0000% | 98.7448% | 25.0411 |
| ArchB_plain | 775.2491 [771.7957, 778.7026] | 188.4781 | 398.2929 | 586.7710 | 841.3861 | 5.3125 | 42.4766 | 100.0000% | 98.7412% | 25.0666 |
| ArchB_drop_L0 | 776.2354 [773.2115, 779.2592] | 187.6885 | 400.8583 | 588.5468 | 831.2311 | 5.8203 | 30.1875 | 100.0000% | 98.7470% | 25.0797 |
| ArchB_drop_L1 | 776.4896 [773.0367, 779.9424] | 187.2158 | 402.0579 | 589.2737 | 824.7100 | 4.8906 | 24.7578 | 100.0000% | 98.7448% | 25.0563 |

#### H360

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 633.0788 [626.9345, 639.2230] | 119.9186 | 393.2417 | 513.1602 | 707.0725 | 22.5000 | 202.5000 | 100.0000% | 99.4167% | 35.1202 |
| RL1_hybrid | 652.2593 [647.5270, 656.9916] | 138.8327 | 374.5938 | 513.4266 | 702.3747 | 112.6250 | 217.8750 | 100.0000% | 99.4167% | 33.8117 |
| RL1_hybrid_plain | 631.0898 [626.8834, 635.2963] | 131.3480 | 368.3938 | 499.7418 | 670.5319 | 58.0000 | 158.3750 | 100.0000% | 99.4167% | 33.1958 |
| RL_drop_L0 | 640.5253 [636.6202, 644.4305] | 131.7157 | 377.0938 | 508.8096 | 676.3513 | 81.7500 | 168.5000 | 100.0000% | 99.4167% | 33.6427 |
| RL_drop_L1 | 640.7939 [637.0825, 644.5053] | 131.8570 | 377.0798 | 508.9369 | 675.8814 | 83.5000 | 170.3750 | 100.0000% | 99.4167% | 33.6030 |
| RL1_scratch72 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| RL1_online24 | 634.6104 [627.4907, 641.7300] | 132.1940 | 370.2224 | 502.4164 | 717.0411 | 80.8750 | 253.5000 | 100.0000% | 99.4167% | 33.7686 |
| RL1_offline_only | 647.9603 [643.7152, 652.2054] | 133.9675 | 380.0254 | 513.9928 | 693.0902 | 71.3750 | 196.1250 | 100.0000% | 99.4167% | 33.8979 |
| BC_MPC_student_L1 | 613.8607 [610.1182, 617.6032] | 129.1009 | 355.6589 | 484.7598 | 661.5783 | 41.3750 | 148.7500 | 100.0000% | 99.4167% | 32.6077 |
| BC_MPC_student_L0 | 619.1484 [613.4191, 624.8778] | 130.5693 | 358.0098 | 488.5791 | 660.5519 | 60.2500 | 150.0000 | 100.0000% | 99.4167% | 32.6559 |
| ArchB_L0 | 612.5610 [605.7462, 619.3758] | 124.5809 | 363.3992 | 487.9801 | 675.5167 | 26.7500 | 173.3750 | 100.0000% | 99.4167% | 33.6897 |
| ArchB_L1 | 614.4398 [610.9140, 617.9657] | 127.0178 | 360.4042 | 487.4220 | 672.9162 | 31.7500 | 172.2500 | 100.0000% | 99.4167% | 33.2400 |
| ArchB_plain | 612.7693 [608.4957, 617.0429] | 126.1080 | 360.5534 | 486.6613 | 695.3295 | 29.8750 | 241.0000 | 100.0000% | 99.4167% | 33.5832 |
| ArchB_drop_L0 | 617.6134 [613.6403, 621.5864] | 128.2136 | 361.1862 | 489.3998 | 678.2270 | 41.6250 | 189.5000 | 100.0000% | 99.4167% | 33.2374 |
| ArchB_drop_L1 | 617.0486 [612.1819, 621.9153] | 127.1766 | 362.6953 | 489.8720 | 668.3115 | 31.6250 | 162.8750 | 100.0000% | 99.4167% | 33.2057 |

#### H600

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 815.5034 [803.8309, 827.1759] | 221.4563 | 372.5909 | 594.0471 | 890.3227 | 16.5000 | 41.2500 | 100.0000% | 98.8889% | 20.8167 |
| RL1_hybrid | 836.0670 [824.1010, 848.0330] | 225.8986 | 384.2697 | 610.1684 | 880.4504 | 29.8750 | 42.2500 | 100.0000% | 98.8628% | 20.8062 |
| RL1_hybrid_plain | 813.3272 [801.3341, 825.3204] | 222.9724 | 367.3824 | 590.3548 | 840.1232 | 20.0000 | 16.8750 | 100.0000% | 98.8455% | 20.0811 |
| RL_drop_L0 | 817.2337 [806.0046, 828.4628] | 221.6098 | 374.0142 | 595.6240 | 856.1272 | 21.6250 | 25.6250 | 100.0000% | 98.8628% | 20.3643 |
| RL_drop_L1 | 815.6844 [804.9495, 826.4194] | 221.5396 | 372.6051 | 594.1448 | 847.1327 | 21.0000 | 21.3750 | 100.0000% | 98.8542% | 20.2964 |
| RL1_scratch72 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| RL1_online24 | 826.2958 [819.2448, 833.3469] | 238.5295 | 349.2368 | 587.7663 | 900.7176 | 51.8750 | 52.1250 | 100.0000% | 98.8889% | 20.0825 |
| RL1_offline_only | 832.4411 [825.7664, 839.1159] | 221.4338 | 389.5736 | 611.0074 | 867.0291 | 24.5000 | 28.2500 | 100.0000% | 98.8628% | 20.9368 |
| BC_MPC_student_L1 | 803.0224 [788.8452, 817.1996] | 222.4847 | 358.0530 | 580.5377 | 828.6582 | 22.1250 | 14.5000 | 100.0000% | 98.8455% | 19.7715 |
| BC_MPC_student_L0 | 805.5009 [791.3792, 819.6226] | 223.5289 | 358.4431 | 581.9720 | 827.3332 | 26.3750 | 14.7500 | 100.0000% | 98.8542% | 19.6910 |
| ArchB_L0 | 803.6657 [794.3260, 813.0053] | 212.6594 | 378.3469 | 591.0063 | 851.5148 | 8.5000 | 21.2500 | 100.0000% | 98.8802% | 20.8604 |
| ArchB_L1 | 805.2711 [793.7341, 816.8080] | 219.6281 | 366.0150 | 585.6430 | 839.6015 | 18.0000 | 17.6250 | 100.0000% | 98.8542% | 20.2526 |
| ArchB_plain | 801.0695 [788.8053, 813.3337] | 217.3990 | 366.2714 | 583.6704 | 870.8418 | 13.6250 | 46.3750 | 100.0000% | 98.8542% | 20.4486 |
| ArchB_drop_L0 | 800.8771 [792.0944, 809.6597] | 215.7053 | 369.4664 | 585.1717 | 859.3814 | 12.1250 | 30.2500 | 100.0000% | 98.8715% | 20.6467 |
| ArchB_drop_L1 | 803.7982 [792.2161, 815.3803] | 215.1266 | 373.5451 | 588.6716 | 849.9021 | 11.8750 | 20.6250 | 100.0000% | 98.8542% | 20.6641 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | -20.2707 [-27.4929, -13.0485] | +4.2755 [+2.1253, +6.4256] | -0.5716 [-3.5708, +2.4275] | +0.7328 [-1.2786, +2.7443] | -0.4761 [-2.3756, +1.4235] | 751.57085 | 716.60574 | 717.43813 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | -20.2123 [-30.9100, -9.5147] | +6.5950 [+3.3356, +9.8544] | -0.1046 [-2.8614, +2.6523] | -0.6458 [-1.7952, +0.5035] | +0.5285 [-2.2800, +3.3370] | 660.08949 | 621.17125 | 622.17750 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | -20.3290 [-27.1229, -13.5351] | +1.9559 [-0.6660, +4.5779] | -1.0387 [-5.9446, +3.8673] | +2.1115 [-1.1235, +5.3464] | -1.4806 [-4.3930, +1.4318] | 843.05221 | 812.04023 | 812.69876 |
| launch | +8.4014 [+5.8533, +10.9494] | -17.2579 [-23.7077, -10.8082] | +6.8949 [+4.4277, +9.3622] | -0.5447 [-2.8218, +1.7324] | +1.3267 [-0.4879, +3.1413] | +0.2677 [-0.7912, +1.3267] | 742.63460 | 705.57757 | 708.91516 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | -15.1510 [-22.1061, -8.1960] | +8.3588 [+5.2033, +11.5143] | -0.0955 [-4.6528, +4.4617] | +0.8142 [-1.0229, +2.6513] | +2.5725 [+0.3893, +4.7558] | 649.72090 | 611.08527 | 613.16516 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | -19.3648 [-25.8903, -12.8394] | +5.4311 [+1.2644, +9.5977] | -0.9939 [-3.3628, +1.3750] | +1.8392 [-0.2659, +3.9443] | -2.0370 [-3.8539, -0.2202] | 835.54831 | 800.06986 | 804.66517 |
| fixed | +0.0000 [+0.0000, +0.0000] | +2.9876 [+0.5928, +5.3825] | -3.2510 [-4.8928, -1.6091] | +1.2047 [-0.9186, +3.3280] | +5.3096 [+3.7530, +6.8662] | +0.5818 [-1.1886, +2.3522] | 819.42777 | 819.04030 | 816.70275 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +0.4573 [-0.3481, +1.2626] | -3.2637 [-5.5655, -0.9619] | +1.1597 [-1.2896, +3.6090] | +6.3137 [+2.3978, +10.2296] | -0.4834 [-1.5856, +0.6188] | 695.22891 | 697.98008 | 693.75473 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +5.5180 [+1.0555, +9.9805] | -3.2383 [-6.4753, -0.0013] | +1.2497 [-1.9008, +4.4001] | +4.3055 [+0.5932, +8.0177] | +1.6471 [-2.2388, +5.5329] | 943.62663 | 940.10052 | 939.65078 |
| split | +0.0000 [+0.0000, +0.0000] | +2.9876 [+0.5928, +5.3825] | -3.2510 [-4.8928, -1.6091] | +1.2056 [-0.9193, +3.3305] | +5.3096 [+3.7530, +6.8662] | +0.5818 [-1.1886, +2.3522] | 819.42777 | 819.04030 | 816.70275 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +0.4573 [-0.3481, +1.2626] | -3.2637 [-5.5655, -0.9619] | +1.1616 [-1.2899, +3.6131] | +6.3137 [+2.3978, +10.2296] | -0.4834 [-1.5856, +0.6188] | 695.22891 | 697.98008 | 693.75473 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +5.5180 [+1.0555, +9.9805] | -3.2383 [-6.4753, -0.0013] | +1.2497 [-1.9008, +4.4001] | +4.3055 [+0.5932, +8.0177] | +1.6471 [-2.2388, +5.5329] | 943.62663 | 940.10052 | 939.65078 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 744.16314 | 746.92439 | +2.7612 [-1.0092, +6.5317] | -22.6333 [-29.9962, -15.2704] |
| BC_MPC_student_L1 | 708.44153 | 715.29451 | +6.8530 [+4.4484, +9.2576] | -2.9698 [-5.8527, -0.0869] |
| ArchB_L1 | 709.85547 | 713.88877 | +4.0333 [+2.1989, +5.8677] | -5.7754 [-7.5838, -3.9670] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid had no positive gain to remove (-19.87206 to -22.63330 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+3.88314 to -2.96984 s/pax).

ArchB_L1 had no positive gain to remove (-1.74214 to -5.77544 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 13.94076 | 44.83394 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 30.99063 | 41.56510 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 21.45944 | 35.17179 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 13.29871 | 26.31984 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 19.94466 | 45.56424 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 38.95055 | 40.79635 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 25.07070 | 35.60286 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 16.78813 | 26.14990 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 16.34028 | 54.99392 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 29.29277 | 53.01693 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 32.13314 | 44.99465 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 24.95221 | 33.20156 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 17.82563 | 55.40321 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 33.40638 | 52.43411 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 32.65831 | 44.85518 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 26.03932 | 33.43767 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | 0.20742 | -0.64722 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.27059 | -0.50297 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | -0.15632 | -0.25139 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.62668 | 0.18427 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 1.37611 | -1.19054 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.55191 | -0.05083 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.15755 | -0.38064 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | -0.05344 | 0.39255 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | 0.75369 | -1.55281 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 0.17214 | 0.99566 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.11513 | 0.67998 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.84746 | 0.66736 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.25998 | -1.54413 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 1.0) | 0.36178 | 0.64184 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.38477 | 0.63845 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.83978 | 0.91111 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 5.38411 | 14.40182 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 1.91234 | 11.69812 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 3.73171 | 10.27717 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 2.94219 | 5.05760 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 6.34421 | 15.43229 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | 1.13109 | 11.33786 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 7.75599 | 10.58898 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 4.53598 | 4.70302 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 7.58865 | 14.53125 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 4.75951 | 13.09566 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 7.58485 | 13.42491 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 10.13171 | 6.45304 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 5.90972 | 16.02011 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | 2.61048 | 11.58516 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 10.45790 | 13.47106 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 10.99531 | 6.46059 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -0.80325 s/pax with SD 9.13308. It was negative on 48.284% of decisions. The 12,634 reference actions had a mean residual of **-0.8155371437041381 s/pax** and the remaining actions -0.78576 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -21.418199 s/pax on reference actions. The measured expectile minus mean was -20.602662 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 2.894% | -10.28710 | 128 | 39 | 80 | 23 | 92.969% | 45.160% | 2.246946 | 0.551561 |
| ArchB_L1 | 16 | 2.536% | -16.61353 | 128 | 40 | 80 | 19 | 93.750% | 56.250% | 0.950034 | 0.315302 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 119 | 43.535% | 2.309688 |
| ArchB_L1 | 128 | 119 | 54.412% | 0.907208 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 11.42 |
| ArchB_L1 | 8 | 8 | 256 | 13.35 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.559801 | 0.415153 | 0.996509 | 1.096433 | 1.387900 | 0 |
| one_move_MPC | 0.398739 | 0.270373 | 0.363066 | 0.416367 | 0.576341 | 0 |
| BC_MPC_student_L0 | 1.436660 | 0.475703 | 0.607378 | 0.837213 | 1.397806 | 0 |
| BC_MPC_student_L1 | 0.685049 | 0.457094 | 0.571837 | 0.702225 | 0.936324 | 0 |
| RL1_hybrid | 0.652359 | 0.449918 | 0.569277 | 0.715126 | 1.169173 | 0 |
| ArchB_L1 | 0.698580 | 0.437576 | 0.546621 | 0.736219 | 1.087713 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions on both highlighted cells on each of the four Panel A days under link_one. The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denials. Native stop and trip outputs are reconciled independently.

| Arm (ArchB = paired-branch simulator RL) | Episodes | Visit diffs | Passenger diffs | Premature | Missed | Teleports | Warnings | Metric diffs | Max abs ΔY |
|---|---|---|---|---|---|---|---|---|---|
| L0_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| L_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| one_move_MPC | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL0_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL1_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 12.07 s.

The 4,864 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

The fixed nonlearned comparisons share the seed-42 runs from this replication after checking the manifest, forecast, layout and donor. Every learned policy, native comparison and CPU benchmark ran separately for this seed.

## Training seed 44

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | PASS | A, B +0.890647, +0.015512 |
| RL | Numerical 80% retention | PASS | Pooled, H360, H600 margins +17.743733, +33.151672, +2.335794 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 +20.320280 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -31.970361 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -31.648840 |
| RL | Engineering margin | FAIL | RL1 loss +31.970361, p99 0.609227 vs 1.058709 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +31.648840 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.043403 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 57.640430 s/pax vs BC_MPC_student_L1 at (360, 'sigma_45', 2.0, 1.0), limit 5 |
| RL | Background harm | FAIL | 51.879919 s/pax vs L0_MPC_matched at (600, 'sigma_120', 2.0, 0.6), limit 5 |
| RL | Start value | PASS | MAPE 2.4203% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 49.9449%, 117/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.833133, +1.680770 |
| BC | Numerical 80% retention | PASS | Pooled, H360, H600 margins +0.394911, +0.376555, +0.413268 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -1.478424 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.321521 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.066590 |
| BC | Engineering margin | PASS | BC1 loss +0.321521, p99 0.631461 vs 1.058709 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.066590 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.028935 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| BC | Core harm | PASS | 2.502344 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 2.215972 s/pax vs L0_MPC_matched at (600, 'sigma_75', 2.0, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 8/8 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | FAIL | A, B -1.884189, -1.500203 |
| ArchB | Numerical 80% retention | FAIL | Pooled, H360, H600 margins -4.118493, -5.071414, -3.165573 |
| ArchB | Day-shuffle falsification | PASS | Restricted minus shuffled ArchB1 -4.199785 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -4.217944 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -3.896423 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +4.217944, p99 0.645870 vs 1.058709 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +3.896423 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.028935 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 10.713650 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 0.6), limit 5 |
| ArchB | Background harm | FAIL | 21.195023 s/pax vs L_MPC_matched at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 2.2436% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 65.5882%, 121/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Retention divides each stressed live gain by the matched MPC live gain. A weak restricted twin can inflate retention. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | 389.206% | 511.561% | 141.546% | +30.30507 | -3.67188 | +39.31412 | +31.97036 |
| BC | 86.882% | 84.902% | 90.889% | -0.03990 | +0.38243 | -0.44333 | +0.32152 |
| ArchB | 8.230% | 13.981% | -3.410% | +0.40737 | -0.65640 | +5.53073 | +4.21794 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The retention margin subtracts 80% of matched MPC live gain from learned live gain. Both highlighted strata and their average are shown. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 473.67 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 838.34228 | 11.2256 | 12634 | -2.1296762225591572 | -8.592794964885561 | 10000 | 147.33 |
| RL0_hybrid | 0.05 | 849.53489 | 12.0063 | 12634 | -2.7186683602621646 | -13.554273251511566 | 10000 | 147.41 |
| RL1_hybrid | 0.01 | 838.03106 | 11.1470 | 12634 | -1.28184586137193 | -17.719989828406646 | 10000 | 146.74 |
| RL1_hybrid | 0.05 | 848.45691 | 11.8826 | 12634 | -1.617551102466007 | -23.378194648911784 | 10000 | 147.98 |
| RL1_hybrid_plain | 0.01 | 841.53909 | 13.0351 | 12634 | -4.182295941155009 | -15.786383683786422 | 10000 | 143.51 |
| RL1_hybrid_plain | 0.05 | 837.64976 | 13.5596 | 12634 | -3.1332664031088466 | -27.52922222665118 | 10000 | 141.22 |
| RL_drop | 0.01 | 830.82798 | 10.8566 | 12634 | -2.279745003166952 | -19.91096591750432 | 10000 | 150.02 |
| RL_drop | 0.05 | 827.33214 | 11.4449 | 12634 | -0.5619594134525546 | -31.061592375202203 | 10000 | 147.41 |
| BC_MPC_student_L1 | BC | 782.30183 | — | — | — | — | 10000 | 138.82 |
| BC_MPC_student_L0 | BC | 784.22492 | — | — | — | — | 10000 | 105.59 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 838.34228 | 2 | 812.48500 | 24 | 10752 | 61 | 1725 | 0.18909293906683372 | -2.2852169302294754 | 900 | 39.45 |
| RL1_hybrid | 0.01 | 838.03106 | 4 | 815.13519 | 24 | 10752 | 61 | 3319 | 0.9357752994526873 | -9.295943098937736 | 900 | 39.36 |
| RL1_hybrid_plain | 0.05 | 837.64976 | 6 | 812.57977 | 24 | 10752 | 61 | 4932 | 1.0743095989291254 | -10.063478250144447 | 900 | 39.47 |
| RL_drop | 0.05 | 827.33214 | 3 | 807.11850 | 24 | 10752 | 61 | 2378 | 0.21509405083989688 | -4.498734110606664 | 900 | 60.38 |
| RL1_scratch72 | none | 800.87422 | 1 | 799.81938 | 72 | 32256 | 61 | 1651 | 7.951419884673189 | 7.951419884673189 | 2700 | 217.72 |
| RL1_online24 | none | 800.87422 | 0 | 800.87422 | 24 | 10752 | 61 | — | — | — | 900 | 71.49 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 782.43338 | 782.65162 | **782.30183** | 783.02104 | 782.67557 | 6000 |
| BC_MPC_student_L0 | 785.26490 | 784.67533 | 784.99947 | **784.22492** | 785.07949 | 8000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.061738 | 97.600% | 18526 | 762 | 433 | 302 | 731 | 750 |
| BC_MPC_student_L0 | 0.057962 | 97.545% | 18487 | 739 | 507 | 263 | 594 | 914 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 795.21247 | 789.59042 | 792.25263 | 2000 | — | 194.72 | 20.38 | 15.91 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2779 | 1.2681943 | 0.0 | 783.79345 | 784.30822 | 787.73219 | 1000 | yes | 247.83 | 19.87 | 14.08 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2735 | 1.2411145 | 0.0 | 784.16753 | 784.92562 | 786.65041 | 1000 | — | 243.34 | 19.40 | 15.29 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 796.36794 | 793.27502 | 792.89937 | 3000 | — | 198.73 | 21.64 | 14.10 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2765 | 1.2505170 | 0.0 | 785.56323 | 790.61261 | 792.46589 | 1000 | yes | 256.53 | 20.74 | 14.38 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2760 | 1.2544034 | 0.0 | 788.37300 | 787.97917 | 788.63740 | 2000 | — | 247.43 | 19.88 | 12.84 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.74153 | 792.74414 | 791.47558 | 1000 | — | 199.31 | 21.60 | 14.55 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2793 | 1.2312904 | 0.0 | 784.73366 | 784.22605 | 787.22998 | 2000 | yes | 257.58 | 20.35 | 13.54 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2744 | 1.1975692 | 0.0 | 787.48816 | 788.32808 | 788.14169 | 1000 | — | 248.83 | 18.75 | 13.17 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 792.82757 | 792.77938 | 790.42080 | 3000 | — | 195.10 | 19.77 | 29.06 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2784 | 1.2498243 | 0.0 | 787.38452 | 786.54076 | 788.44518 | 2000 | — | 254.22 | 20.33 | 27.07 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2747 | 1.2005535 | 0.0 | 785.86133 | 788.51638 | 789.04648 | 1000 | yes | 245.60 | 14.89 | 21.82 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,318 | 232,285,452 | 2,608,333 | 2,559.40 | 72 | 6,545,921 | 72,576 | 9,000 | 790.87 |
| ArchB_L1 | 24 | 1,536 | 8,329 | 233,502,700 | 2,613,597 | 2,567.32 | 72 | 6,549,297 | 72,576 | 9,000 | 806.31 |
| ArchB_plain | 24 | 1,536 | 8,341 | 232,972,829 | 2,614,291 | 2,556.75 | 72 | 6,552,966 | 72,576 | 9,000 | 807.71 |
| ArchB_drop | 24 | 1,536 | 8,335 | 235,360,231 | 2,614,899 | 2,573.68 | 144 | 13,104,701 | 145,152 | 9,000 | 827.93 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 45 | 16.505 | 9.630 |
| 1 | 192 | 0 | 0 | 12.891 | 12.891 |
| 2 | 192 | 0 | 0 | 13.693 | 13.693 |
| 3 | 192 | 0 | 0 | 9.458 | 9.458 |
| 4 | 192 | 1 | 0 | 12.969 | 12.969 |
| 5 | 192 | 11 | 0 | 15.510 | 15.510 |
| 6 | 192 | 38 | 1 | 13.854 | 13.776 |
| 7 | 192 | 119 | 21 | 11.109 | 12.281 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | b5a3c0adf044cefa0960d16b3e9dc258e4593119da32b749d81d47e55c0ca0e8 |
| RL1_hybrid | 312b93f3570fb5fa1081826f6bb059c7edffe586fa85b91bb1bb3cce8d8bc043 |
| RL1_hybrid_plain | 7233f351432c36a38ca3bbc7bbb7f35cf460b0f242128d0b85256abd67cbbf93 |
| RL_drop | be9e246b4d676ad0516657c8eab343bd814deed3509d5996ae419c70a347d2a7 |
| RL1_scratch72 | a0cc73256360683f249aa69a44c0ad638f39c987056dab97dbd5ab400414164a |
| RL1_online24 | 5e353535ccff62ff30a9fa94446c8d0e234fb930f3e542c138d24f3e061617e7 |
| RL1_offline_only | c8d31c51ff72d3926a8f1f394ca8ebceed853cbf9f6b9155f7521711ff7446f9 |
| BC_MPC_student_L1 | 0e22525871e13fc10a40e5125a8dbc6e74f4b2661406c2d32fe72820aba5431e |
| BC_MPC_student_L0 | 1a8e325ae82c763e714e4a8a3810f9f9410e8abff7d6b44a24950875964563dd |
| ArchB_L0 | 24c5a58f85c501dea7557f79d7f25c4deb6320a23fc6bdfddd8b1ba7e04b41f6 |
| ArchB_L1 | da48cd310366249e946baba4e7bc858d28ca540844c7a27d1d386b1f1655c695 |
| ArchB_plain | e34114ba507d81743f009adc54c4b1af56aacfe41dc382d2e7aa25a119869905 |
| ArchB_drop | 7acbe6df32fc3eac29d05dafa5ebb48f2fa1169b015bc2c56eeb53a35fe24592 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +0.4531 [-0.8874, +1.7936] | +0.8906 [-2.6394, +4.4207] | +0.0155 [-1.1824, +1.2134] | +22.3345 [+19.9478, +24.7213] | +39.2971 [+34.2835, +44.3107] | +5.3719 [-2.6156, +13.3595] |
| BC live | +1.7570 [+1.4328, +2.0811] | +1.8331 [+1.1126, +2.5537] | +1.6808 [+1.1066, +2.2549] | +4.9857 [+3.0696, +6.9018] | +6.5220 [+3.0486, +9.9954] | +3.4494 [+2.0086, +4.8903] |
| ArchB live | -1.6922 [-2.3492, -1.0352] | -1.8842 [-2.8220, -0.9464] | -1.5002 [-3.0878, +0.0874] | +0.4723 [-1.3441, +2.2887] | +1.0740 [-0.4954, +2.6434] | -0.1294 [-4.5329, +4.2740] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | -0.1652 [-0.6578, +0.3273] | +0.0187 [-0.9839, +1.0212] | -0.3491 [-1.2532, +0.5549] | -0.0845 [-1.9384, +1.7693] | -0.8606 [-3.4416, +1.7204] | +0.6915 [-1.8481, +3.2312] |
| ArchB dropout live | +0.7521 [+0.2604, +1.2437] | +0.5902 [-0.1763, +1.3567] | +0.9139 [-0.2170, +2.0448] | +1.1422 [-0.4700, +2.7545] | +1.3435 [-0.5407, +3.2276] | +0.9410 [-0.7807, +2.6628] |
| ArchB prior gain | -0.9573 [-1.9472, +0.0327] | -1.1874 [-2.2408, -0.1340] | -0.7271 [-3.3378, +1.8836] | -1.2309 [-2.1867, -0.2752] | -1.7002 [-4.2947, +0.8942] | -0.7616 [-3.5816, +2.0585] |
| Prior gain | -1.2074 [-5.1580, +2.7432] | -1.0905 [-9.3413, +7.1603] | -1.3244 [-9.3093, +6.6605] | +27.5303 [+19.2966, +35.7640] | +32.3008 [+24.7574, +39.8442] | +22.7598 [+13.1719, +32.3476] |
| Online gain | +21.4145 [+18.4673, +24.3618] | +20.6756 [+16.3488, +25.0023] | +22.1535 [+15.0109, +29.2960] | +22.0412 [+18.3299, +25.7526] | +38.6186 [+33.0912, +44.1460] | +5.4639 [+0.9425, +9.9852] |
| Warm vs 24 | -15.1413 [-18.7481, -11.5345] | -14.6260 [-23.9337, -5.3184] | -15.6566 [-20.2977, -11.0155] | -2.0100 [-7.4840, +3.4641] | -2.4654 [-8.6467, +3.7160] | -1.5546 [-7.4218, +4.3127] |
| Warm vs 72 | -16.5525 [-19.5114, -13.5935] | -16.3197 [-23.1900, -9.4493] | -16.7853 [-21.9271, -11.6434] | -4.8378 [-8.2875, -1.3882] | -5.8789 [-9.6284, -2.1294] | -3.7968 [-7.2451, -0.3486] |
| L0_MPC_matched minus RL1 | -29.8520 [-31.0322, -28.6717] | -30.1838 [-31.8876, -28.4799] | -29.5202 [-32.3712, -26.6692] | -8.3717 [-10.2178, -6.5256] | -7.3426 [-11.6228, -3.0625] | -9.4008 [-12.1517, -6.6499] |
| L_MPC_matched minus RL1 | -31.9704 [-32.9261, -31.0147] | -32.1564 [-33.6393, -30.6735] | -31.7843 [-34.0838, -29.4848] | -14.1102 [-15.7544, -12.4660] | -15.0244 [-19.4385, -10.6103] | -13.1960 [-16.9121, -9.4798] |
| one_move_MPC minus RL1 | -30.5823 [-31.5503, -29.6142] | -30.9414 [-32.3058, -29.5770] | -30.2231 [-32.5008, -27.9454] | -13.4972 [-15.4866, -11.5078] | -15.0463 [-18.6350, -11.4575] | -11.9482 [-15.6098, -8.2865] |
| BC_MPC_student_L1 minus RL1 | -31.6488 [-32.8295, -30.4682] | -31.9904 [-33.6005, -30.3804] | -31.3073 [-34.2061, -28.4084] | -14.0752 [-15.3884, -12.7621] | -14.5756 [-18.9257, -10.2255] | -13.5749 [-17.8689, -9.2808] |
| own_skip6 minus RL1 | -15.1413 [-18.7481, -11.5345] | -14.6260 [-23.9337, -5.3184] | -15.6566 [-20.2977, -11.0155] | -2.0100 [-7.4840, +3.4641] | -2.4654 [-8.6467, +3.7160] | -1.5546 [-7.4218, +4.3127] |
| L0_MPC_matched minus BC1 | +1.7969 [+1.4582, +2.1355] | +1.8067 [+1.1484, +2.4649] | +1.7870 [+1.0553, +2.5188] | +5.7035 [+3.9804, +7.4267] | +7.2330 [+3.6625, +10.8036] | +4.1741 [+1.1571, +7.1910] |
| L_MPC_matched minus BC1 | -0.3215 [-0.6853, +0.0422] | -0.1660 [-0.3516, +0.0197] | -0.4771 [-1.4365, +0.4824] | -0.0349 [-1.0206, +0.9507] | -0.4488 [-1.1730, +0.2754] | +0.3789 [-1.3366, +2.0944] |
| one_move_MPC minus BC1 | +1.0666 [+0.6812, +1.4520] | +1.0490 [+0.4869, +1.6111] | +1.0842 [+0.1159, +2.0524] | +0.5780 [-0.3780, +1.5340] | -0.4706 [-1.8127, +0.8714] | +1.6267 [-0.2194, +3.4728] |
| own_skip6 minus BC1 | +16.5075 [+12.7090, +20.3061] | +17.3644 [+8.9524, +25.7763] | +15.6507 [+8.8502, +22.4512] | +12.0653 [+6.8740, +17.2566] | +12.1103 [+8.5771, +15.6434] | +12.0203 [+2.8574, +21.1832] |
| L0_MPC_matched minus ArchB1 | -2.0996 [-2.8204, -1.3787] | -2.2922 [-3.2787, -1.3056] | -1.9070 [-3.6870, -0.1269] | +4.1575 [+1.8373, +6.4778] | +5.6677 [+2.4917, +8.8437] | +2.6474 [-0.0063, +5.3011] |
| L_MPC_matched minus ArchB1 | -4.2179 [-5.2858, -3.1501] | -4.2648 [-5.7832, -2.7464] | -4.1711 [-6.8764, -1.4657] | -1.5810 [-4.1080, +0.9461] | -2.0141 [-5.3978, +1.3696] | -1.1478 [-3.5541, +1.2585] |
| one_move_MPC minus ArchB1 | -2.8298 [-3.9161, -1.7435] | -3.0498 [-4.7869, -1.3128] | -2.6098 [-5.1849, -0.0348] | -0.9680 [-3.0427, +1.1067] | -2.0360 [-4.9032, +0.8313] | +0.1000 [-1.7253, +1.9253] |
| BC_MPC_student_L1 minus ArchB1 | -3.8964 [-4.7067, -3.0862] | -4.0988 [-5.5634, -2.6343] | -3.6940 [-5.4625, -1.9255] | -1.5460 [-3.3510, +0.2589] | -1.5654 [-4.7621, +1.6314] | -1.5267 [-3.0026, -0.0508] |
| own_skip6 minus ArchB1 | +12.6111 [+8.6420, +16.5802] | +13.2656 [+4.8520, +21.6791] | +11.9567 [+4.2439, +19.6695] | +10.5193 [+4.9434, +16.0952] | +10.5449 [+6.9892, +14.1006] | +10.4936 [+1.8620, +19.1253] |
| Restricted MPC minus RL0 | -30.3051 [-31.7050, -28.9052] | -31.0744 [-34.1873, -27.9616] | -29.5357 [-31.2324, -27.8390] | -30.7062 [-33.5292, -27.8832] | -46.6397 [-51.8951, -41.3843] | -14.7727 [-23.1250, -6.4204] |
| Restricted MPC minus BC0 | +0.0399 [-0.2329, +0.3127] | -0.0265 [-0.4846, +0.4317] | +0.1063 [-0.5176, +0.7302] | +0.7178 [-0.6966, +2.1323] | +0.7110 [-0.2787, +1.7007] | +0.7247 [-1.6027, +3.0520] |
| Restricted MPC minus ArchB0 | -0.4074 [-1.0288, +0.2140] | -0.4080 [-0.8582, +0.0422] | -0.4068 [-2.1564, +1.3429] | +3.6852 [+1.0802, +6.2903] | +4.5936 [+0.2557, +8.9315] | +2.7768 [-1.1624, +6.7161] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | -2.9001 [-4.2744, -1.5258] | -2.2480 [-5.7457, +1.2497] | -3.5522 [-4.4792, -2.6252] | +18.4813 [+16.9089, +20.0536] | +35.2695 [+31.6726, +38.8664] | +1.6930 [-2.8159, +6.2018] |
| Retention margin | -1.2416 [-2.6564, +0.1732] | -0.6875 [-4.4401, +3.0651] | -1.7958 [-2.6696, -0.9220] | +17.7437 [+15.3430, +20.1445] | +33.1517 [+26.3595, +39.9439] | +2.3358 [-6.7236, +11.3952] |
| BC live W + V | +1.8990 [+1.2865, +2.5115] | +1.9633 [+0.9678, +2.9587] | +1.8348 [+0.3676, +3.3019] | +2.8754 [+1.7494, +4.0013] | +4.5151 [+2.5658, +6.4644] | +1.2356 [+0.4791, +1.9921] |
| BC retention margin | +0.0623 [-0.3215, +0.4460] | +0.2550 [-0.1829, +0.6930] | -0.1305 [-1.0259, +0.7649] | +0.3949 [-0.7634, +1.5532] | +0.3766 [-0.8944, +1.6475] | +0.4133 [-0.9578, +1.7843] |
| ArchB live W + V | -2.9229 [-3.4548, -2.3911] | -3.1301 [-3.9247, -2.3355] | -2.7158 [-3.9281, -1.5035] | -0.9801 [-2.5535, +0.5934] | -0.5985 [-1.9162, +0.7192] | -1.3617 [-3.9115, +1.1882] |
| ArchB retention margin | -3.3869 [-4.0651, -2.7087] | -3.4623 [-4.9004, -2.0242] | -3.3115 [-4.6463, -1.9766] | -4.1185 [-6.3548, -1.8822] | -5.0714 [-9.0096, -1.1332] | -3.1656 [-6.9126, +0.5814] |

H360 uses σ = 75 and H600 uses σ = 120. Both use ρ = 0.5 and pressure 1.0. Stressed is the equal-weight mean of those two cells. Each panel covers all 16 cells.

| Arm (ArchB = paired-branch simulator RL) | A mean Y | B mean Y | Stressed Y |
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
| RL0_hybrid | 805.06691 | 806.47192 | 744.44031 |
| RL1_hybrid | 804.17627 | 806.45641 | 722.10579 |
| RL1_hybrid_plain | 803.08580 | 805.13201 | 749.63608 |
| RL_drop_L0 | 793.34634 | 795.86194 | 735.03692 |
| RL_drop_L1 | 793.32767 | 796.21108 | 735.12146 |
| RL1_scratch72 | 787.85661 | 789.67114 | 717.26795 |
| RL1_online24 | 789.55022 | 790.79984 | 720.09583 |
| RL1_offline_only | 824.85183 | 828.60987 | 744.14702 |
| BC_MPC_student_L1 | 772.18584 | 775.14915 | 708.03054 |
| BC_MPC_student_L0 | 774.01897 | 776.82992 | 713.01624 |
| ArchB_L0 | 774.40048 | 777.34296 | 710.04886 |
| ArchB_L1 | 776.28467 | 778.84317 | 709.57656 |
| ArchB_plain | 775.09725 | 778.11608 | 708.34565 |
| ArchB_drop_L0 | 775.15697 | 779.49375 | 710.81599 |
| ArchB_drop_L1 | 774.56676 | 778.57982 | 709.67374 |

#### Broad

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 805.7694 [802.8531, 808.6858] | 188.6920 | 428.3853 | 617.0774 | 844.6331 | 14.6562 | 31.8984 | 100.0000% | 98.7448% | 26.1842 |
| RL1_hybrid | 805.3163 [801.9896, 808.6430] | 185.3388 | 434.6387 | 619.9775 | 852.1907 | 6.8984 | 29.9062 | 100.0000% | 98.7356% | 26.2711 |
| RL1_hybrid_plain | 804.1089 [799.9965, 808.2213] | 191.4593 | 421.1904 | 612.6496 | 832.3619 | 20.1172 | 26.5938 | 100.0000% | 98.7459% | 25.4198 |
| RL_drop_L0 | 794.6041 [790.2543, 798.9540] | 189.0272 | 416.5498 | 605.5770 | 837.4129 | 13.3906 | 25.2500 | 100.0000% | 98.7495% | 25.5906 |
| RL_drop_L1 | 794.7694 [790.3838, 799.1549] | 188.6779 | 417.4135 | 606.0914 | 834.0431 | 13.0312 | 25.6875 | 100.0000% | 98.7419% | 25.5532 |
| RL1_scratch72 | 788.7639 [784.0325, 793.4952] | 187.8355 | 413.0929 | 600.9284 | 845.4099 | 6.3672 | 23.3359 | 100.0000% | 98.7549% | 25.6957 |
| RL1_online24 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| RL1_offline_only | 826.7308 [821.8691, 831.5926] | 187.2846 | 452.1616 | 639.4462 | 861.9048 | 15.7031 | 30.8125 | 100.0000% | 98.7430% | 26.8366 |
| BC_MPC_student_L1 | 773.6675 [770.4995, 776.8355] | 189.3931 | 394.8812 | 584.2744 | 814.1337 | 7.5391 | 21.8125 | 100.0000% | 98.7401% | 24.6267 |
| BC_MPC_student_L0 | 775.4244 [772.1948, 778.6541] | 189.2511 | 396.9223 | 586.1734 | 813.6854 | 9.3047 | 22.4844 | 100.0000% | 98.7437% | 24.6821 |
| ArchB_L0 | 775.8717 [772.6378, 779.1056] | 189.5851 | 396.7016 | 586.2867 | 826.5313 | 6.3359 | 25.9297 | 100.0000% | 98.7509% | 24.8873 |
| ArchB_L1 | 777.5639 [774.0995, 781.0284] | 188.3543 | 400.8553 | 589.2096 | 825.7565 | 3.8828 | 28.2969 | 100.0000% | 98.7423% | 24.9272 |
| ArchB_plain | 776.6067 [773.5227, 779.6906] | 186.7335 | 403.1397 | 589.8732 | 834.3783 | 4.0078 | 36.1875 | 100.0000% | 98.7430% | 25.1732 |
| ArchB_drop_L0 | 777.3254 [773.7232, 780.9275] | 188.7626 | 399.8001 | 588.5627 | 821.5267 | 6.5078 | 24.9375 | 100.0000% | 98.7480% | 24.9106 |
| ArchB_drop_L1 | 776.5733 [773.3219, 779.8247] | 188.5239 | 399.5255 | 588.0494 | 823.7161 | 5.9141 | 23.5703 | 100.0000% | 98.7459% | 24.9665 |

#### H360

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 667.6521 [661.5905, 673.7137] | 132.0614 | 403.5294 | 535.5907 | 729.0180 | 115.3750 | 227.6250 | 100.0000% | 99.4167% | 36.1641 |
| RL1_hybrid | 628.3550 [623.2955, 633.4145] | 128.0338 | 372.2874 | 500.3212 | 684.4137 | 56.5000 | 186.3750 | 100.0000% | 99.4167% | 33.8603 |
| RL1_hybrid_plain | 660.6558 [653.7139, 667.5977] | 142.1325 | 376.3907 | 518.5233 | 685.6215 | 144.7500 | 179.7500 | 100.0000% | 99.4167% | 33.4030 |
| RL_drop_L0 | 647.2708 [638.8983, 655.6433] | 139.1417 | 368.9873 | 508.1291 | 676.6627 | 109.2500 | 171.7500 | 100.0000% | 99.4167% | 33.3486 |
| RL_drop_L1 | 648.1314 [641.1610, 655.1018] | 139.1578 | 369.8158 | 508.9736 | 675.9781 | 109.6250 | 171.8750 | 100.0000% | 99.4167% | 33.3429 |
| RL1_scratch72 | 622.4761 [618.6882, 626.2641] | 130.0923 | 362.2914 | 492.3838 | 676.0137 | 47.8750 | 157.3750 | 100.0000% | 99.4167% | 33.3840 |
| RL1_online24 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| RL1_offline_only | 666.9736 [659.5326, 674.4146] | 133.9457 | 399.0823 | 533.0279 | 683.4664 | 132.5000 | 186.3750 | 100.0000% | 99.4167% | 34.2843 |
| BC_MPC_student_L1 | 613.7794 [610.4644, 617.0944] | 129.3082 | 355.1630 | 484.4712 | 661.4612 | 43.8750 | 148.7500 | 100.0000% | 99.4167% | 32.5945 |
| BC_MPC_student_L0 | 620.3014 [614.8183, 625.7845] | 131.3150 | 357.6713 | 488.9863 | 661.1971 | 63.8750 | 152.3750 | 100.0000% | 99.4167% | 32.6425 |
| ArchB_L0 | 616.4188 [612.3346, 620.5029] | 127.9704 | 360.4780 | 488.4484 | 671.4740 | 39.1250 | 169.3750 | 100.0000% | 99.4167% | 33.2134 |
| ArchB_L1 | 615.3447 [611.3229, 619.3665] | 126.2979 | 362.7489 | 489.0468 | 670.4884 | 18.8750 | 176.8750 | 100.0000% | 99.4167% | 33.1507 |
| ArchB_plain | 613.6445 [609.2117, 618.0773] | 124.1049 | 365.4347 | 489.5396 | 687.8655 | 21.7500 | 220.8750 | 100.0000% | 99.4167% | 33.6620 |
| ArchB_drop_L0 | 616.2368 [610.4932, 621.9804] | 128.0503 | 360.1362 | 488.1865 | 669.9254 | 43.6250 | 168.5000 | 100.0000% | 99.4167% | 33.2128 |
| ArchB_drop_L1 | 614.8933 [610.6246, 619.1620] | 127.8052 | 359.2829 | 487.0881 | 670.4198 | 34.2500 | 162.5000 | 100.0000% | 99.4167% | 33.2218 |

#### H600

| Arm (ArchB = paired-branch simulator RL) | Y [95% CI] | W | V | W + V | Background Y | Denials | Background denials | Core R | Background R | Bus h |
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
| RL0_hybrid | 821.2285 [810.1475, 832.3096] | 219.8698 | 381.4889 | 601.3587 | 853.5917 | 18.0000 | 14.1250 | 100.0000% | 98.8542% | 20.7675 |
| RL1_hybrid | 815.8566 [804.1956, 827.5175] | 216.1908 | 383.4749 | 599.6658 | 864.1330 | 17.1250 | 30.6250 | 100.0000% | 98.8368% | 20.6624 |
| RL1_hybrid_plain | 838.6163 [830.7610, 846.4717] | 232.6242 | 373.3680 | 605.9922 | 850.0197 | 46.6250 | 19.3750 | 100.0000% | 98.8628% | 19.9549 |
| RL_drop_L0 | 822.8031 [809.4485, 836.1577] | 223.8336 | 375.1359 | 598.9695 | 850.8087 | 27.3750 | 17.2500 | 100.0000% | 98.8628% | 20.4627 |
| RL_drop_L1 | 822.1115 [808.8590, 835.3641] | 223.3265 | 375.4585 | 598.7850 | 854.2953 | 25.5000 | 17.8750 | 100.0000% | 98.8455% | 20.5254 |
| RL1_scratch72 | 812.0598 [800.6080, 823.5115] | 222.2458 | 367.5682 | 589.8140 | 860.9879 | 20.0000 | 16.1250 | 100.0000% | 98.8889% | 20.5318 |
| RL1_online24 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| RL1_offline_only | 821.3204 [810.5284, 832.1125] | 218.7708 | 383.7789 | 602.5497 | 868.5385 | 25.8750 | 27.6250 | 100.0000% | 98.8542% | 20.9530 |
| BC_MPC_student_L1 | 802.2817 [788.8576, 815.7058] | 222.1065 | 358.0687 | 580.1752 | 828.5995 | 21.6250 | 14.5000 | 100.0000% | 98.8455% | 19.7847 |
| BC_MPC_student_L0 | 805.7311 [792.1625, 819.2998] | 224.3203 | 357.0905 | 581.4108 | 826.9517 | 27.3750 | 15.7500 | 100.0000% | 98.8455% | 19.6618 |
| ArchB_L0 | 803.6790 [793.2468, 814.1112] | 219.2027 | 365.2736 | 584.4763 | 860.7114 | 15.6250 | 24.5000 | 100.0000% | 98.8889% | 20.5113 |
| ArchB_L1 | 803.8084 [790.1774, 817.4394] | 217.9704 | 367.8675 | 585.8380 | 845.5430 | 13.6250 | 24.2500 | 100.0000% | 98.8628% | 20.3552 |
| ArchB_plain | 803.0468 [790.1281, 815.9655] | 215.2335 | 372.5798 | 587.8133 | 865.8464 | 11.2500 | 35.6250 | 100.0000% | 98.8542% | 20.6055 |
| ArchB_drop_L0 | 805.3952 [796.4722, 814.3181] | 217.5074 | 370.3805 | 587.8878 | 846.2053 | 16.3750 | 17.6250 | 100.0000% | 98.8802% | 20.5108 |
| ArchB_drop_L1 | 804.4542 [796.9890, 811.9193] | 216.1199 | 372.2143 | 588.3342 | 840.5828 | 15.6250 | 13.1250 | 100.0000% | 98.8628% | 20.5518 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | +21.2986 [+18.3014, +24.2958] | +4.9996 [+3.2238, +6.7754] | +0.5928 [-0.8982, +2.0839] | +0.1188 [-1.4867, +1.7243] | +0.7434 [-1.0227, +2.5095] | 730.39898 | 716.66043 | 717.54102 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | +38.0014 [+34.1300, +41.8728] | +7.0196 [+4.1606, +9.8785] | +0.9980 [-1.6988, +3.6948] | -1.2941 [-2.9595, +0.3713] | +1.3519 [-0.7676, +3.4715] | 637.76867 | 621.56480 | 623.36746 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +4.5958 [-3.6801, +12.8716] | +2.9796 [+1.1043, +4.8548] | +0.1876 [-3.8729, +4.2482] | +1.5318 [-1.3705, +4.4341] | +0.1348 [-1.8862, +2.1558] | 823.02930 | 811.75605 | 811.71458 |
| launch | +8.4014 [+5.8533, +10.9494] | +21.9253 [+17.2766, +26.5740] | +7.5487 [+4.4432, +10.6541] | +1.3077 [-1.4291, +4.0445] | +2.4847 [-0.7659, +5.7352] | +1.9723 [+0.7228, +3.2218] | 721.84150 | 705.51649 | 709.20986 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | +39.0511 [+34.3642, +43.7379] | +9.3564 [+5.0367, +13.6760] | +2.5629 [+0.8657, +4.2601] | +4.0440 [-0.4410, +8.5290] | +3.7213 [+1.1208, +6.3218] | 627.28516 | 611.04281 | 614.79336 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +4.7995 [-2.9604, +12.5594] | +5.7410 [+1.6640, +9.8179] | +0.0526 [-4.5075, +4.6127] | +0.9253 [-3.6234, +5.4740] | +0.2233 [-1.9271, +2.3738] | 816.39785 | 799.99017 | 803.62637 |
| fixed | +0.0000 [+0.0000, +0.0000] | -10.7183 [-13.9811, -7.4556] | +5.7647 [+3.0260, +8.5035] | +0.8503 [-4.1897, +5.8903] | +0.0605 [-0.0826, +0.2037] | +0.9117 [+0.2509, +1.5724] | 829.32459 | 811.51999 | 816.14305 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | -17.8295 [-24.9108, -10.7483] | +4.9965 [+2.8377, +7.1552] | +1.6809 [+0.4101, +2.9516] | +0.0000 [+0.0000, +0.0000] | +1.6877 [+0.2497, +3.1256] | 713.18160 | 691.71895 | 694.96344 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | -3.6072 [-5.5292, -1.6851] | +6.5330 [-0.2458, +13.3118] | +0.0198 [-9.1807, +9.2202] | +0.1211 [-0.1652, +0.4074] | +0.1357 [-0.1248, +0.3961] | 945.46758 | 931.32103 | 937.32266 |
| split | +0.0000 [+0.0000, +0.0000] | -10.7201 [-13.9853, -7.4548] | +5.7647 [+3.0260, +8.5035] | +0.8503 [-4.1897, +5.8903] | +0.0605 [-0.0826, +0.2037] | +0.9117 [+0.2509, +1.5724] | 829.32631 | 811.51999 | 816.14305 |
| split H360 | +0.0000 [+0.0000, +0.0000] | -17.8330 [-24.9190, -10.7470] | +4.9965 [+2.8377, +7.1552] | +1.6809 [+0.4101, +2.9516] | +0.0000 [+0.0000, +0.0000] | +1.6877 [+0.2497, +3.1256] | 713.18504 | 691.71895 | 694.96344 |
| split H600 | +0.0000 [+0.0000, +0.0000] | -3.6072 [-5.5292, -1.6851] | +6.5330 [-0.2458, +13.3118] | +0.0198 [-9.1807, +9.2202] | +0.1211 [-0.1652, +0.4074] | +0.1357 [-0.1248, +0.3961] | 945.46758 | 931.32103 | 937.32266 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 722.10579 | 724.12003 | +2.0142 [-1.4717, +5.5002] | +20.3203 [+17.0450, +23.5956] |
| BC_MPC_student_L1 | 708.03054 | 714.49467 | +6.4641 [+4.5246, +8.4036] | -1.4784 [-3.8467, +0.8898] |
| ArchB_L1 | 709.57656 | 714.24865 | +4.6721 [+2.3080, +7.0361] | -4.1998 [-6.6100, -1.7896] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid retained a positive gain after shuffling (+22.33452 to +20.32028 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+4.98570 to -1.47842 s/pax).

ArchB_L1 lost its positive gain after shuffling (+0.47230 to -4.19979 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 14.47695 | 21.56675 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 12.70781 | 22.57786 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 36.22376 | 48.45165 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 57.64043 | 50.33375 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 20.65885 | 21.83924 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 15.04625 | 22.95250 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 38.88001 | 49.03663 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 54.92105 | 47.63964 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 20.68891 | 31.30237 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 17.37415 | 35.58047 | 0.00000 | 0.02604 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 48.65028 | 51.78935 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 50.40313 | 45.88464 | 0.00000 | 0.00868 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 19.17871 | 32.41233 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 13.57487 | 36.11667 | 0.00000 | 0.01736 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 47.55610 | 51.87992 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 45.11862 | 47.64757 | 0.00000 | 0.00868 |
| BC | (360, 'sigma_45', 0.5, 0.6) | -0.11465 | -0.61441 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.39656 | -0.62302 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | -0.03477 | -0.58707 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.08766 | 0.03896 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 0.67012 | -0.92274 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.47062 | -0.16797 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.08040 | -0.63976 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.12039 | 0.24568 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | 0.03993 | 0.84838 | 0.00000 | 0.02894 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 0.88724 | 1.34332 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.06771 | 0.13845 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.06615 | 2.21597 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.06434 | 0.49711 | 0.00000 | 0.02894 |
| BC | (600, 'sigma_120', 0.5, 1.0) | -0.37891 | 0.58316 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.41699 | 0.05917 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 2.50234 | 2.12786 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 3.85560 | 13.03715 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 1.39355 | 9.53953 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 0.83145 | 8.83733 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 1.75137 | 6.91135 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 5.90176 | 13.87734 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | 2.03598 | 9.02719 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 3.76823 | 9.17396 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 3.44117 | 6.32922 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 4.60569 | 20.42419 | 0.00000 | 0.02894 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 2.98405 | 18.19722 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 8.03863 | 12.23047 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 5.35065 | 7.47899 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 5.85449 | 21.19502 | 0.00000 | 0.02894 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | 1.52669 | 17.52665 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 10.71365 | 12.61878 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 7.00827 | 7.65964 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -1.30553 s/pax with SD 10.14561. It was negative on 49.126% of decisions. The 12,634 reference actions had a mean residual of **-1.28184586137193 s/pax** and the remaining actions -1.33927 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -17.719990 s/pax on reference actions. The measured expectile minus mean was -16.438144 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 2.420% | +12.53976 | 128 | 32 | 85 | 35 | 91.406% | 49.945% | 2.802642 | 0.351004 |
| ArchB_L1 | 16 | 2.244% | -12.07650 | 128 | 36 | 85 | 37 | 94.531% | 65.588% | 0.644468 | 0.142640 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 118 | 48.547% | 2.839334 |
| ArchB_L1 | 128 | 124 | 67.586% | 0.582979 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 11.33 |
| ArchB_L1 | 8 | 8 | 256 | 11.38 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.528991 | 0.415434 | 1.000467 | 1.058709 | 1.310506 | 0 |
| one_move_MPC | 0.407541 | 0.270051 | 0.363322 | 0.413241 | 0.604217 | 0 |
| BC_MPC_student_L0 | 1.268593 | 0.472148 | 0.579131 | 0.707936 | 1.127914 | 0 |
| BC_MPC_student_L1 | 0.715056 | 0.449450 | 0.549223 | 0.631461 | 0.999901 | 0 |
| RL1_hybrid | 0.684931 | 0.437501 | 0.544068 | 0.609227 | 0.717394 | 0 |
| ArchB_L1 | 0.696423 | 0.437715 | 0.543839 | 0.645870 | 0.920189 | 0 |

### Independent native SUMO 1.25.0 reconciliation

Each engine recomputed its own decisions on both highlighted cells on each of the four Panel A days under link_one. The checks compare minimum dwell, release times, final exchanges, all visit fields, passenger carriers, boarding and exit clocks, and denials. Native stop and trip outputs are reconciled independently.

| Arm (ArchB = paired-branch simulator RL) | Episodes | Visit diffs | Passenger diffs | Premature | Missed | Teleports | Warnings | Metric diffs | Max abs ΔY |
|---|---|---|---|---|---|---|---|---|---|
| L0_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| L_MPC_matched | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| one_move_MPC | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| BC_MPC_student_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL0_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| RL1_hybrid | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |
| ArchB_L1 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000000 |

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 14.15 s.

The 4,864 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

The fixed nonlearned comparisons share the seed-42 runs from this replication after checking the manifest, forecast, layout and donor. Every learned policy, native comparison and CPU benchmark ran separately for this seed.

### Merge correction audit

The initial seed-42 verification matched 47 of 48 episodes. On day 12001 at H360, a westbound bus leaving premerge one second later had priority in SUMO. FIFO admission in the original fast simulator changed 71 visits and 257 passenger records. The absolute welfare difference was 2.946250 s/pax. Two-bus fixtures with offsets from −6 to +6 s in each direction established the right-of-way rule. The pilot applies the rule to all single-berth runs, independently of forecast and policy. Legacy configurations retain their original admission order.

Replaying the original frozen checkpoints with corrected physics matched 48/48 episodes. The current study retains that physical correction and applies the revised learning and selection protocol above. Panel A was used to diagnose simulator parity and remains development evidence. The separate merge_audit.json retains the discrepancy, the matched replay and the original checkpoint digests.


### Reproduction

Run in the pinned LSTM-RL environment from the repository worktree.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42 43 44
python -m bus_h2o.network_b_pilot1c.verify_ledgers
```

Generated archives and checkpoints are under `diagnostics/artifacts/`. The JSON includes seed partition hashes, source hashes, training schedules, checkpoint digests, per-day results, comparisons, forks and gate decisions.

## 3-seed scorecard for ROADMAP §4

Expansion decisions are **RL HOLD**, **BC HOLD**, **ArchB HOLD**. Each gate requires a pass for every training seed.

Entries show the mean ± sample SD over training seeds. Each seed has the same eight evaluation days. The day-paired intervals above capture a separate source of variation.

### Core cost in seconds per passenger

| Arm (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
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
| RL0_hybrid | 798.0308 ± 7.6544 | 796.6603 ± 8.3870 | 799.4013 ± 6.9240 | 734.3950 ± 10.0747 | 647.8292 ± 17.8361 | 820.9609 ± 5.3287 |
| RL1_hybrid | 801.1044 ± 3.8426 | 800.1578 ± 3.7046 | 802.0511 ± 3.9839 | 736.8607 ± 12.7784 | 645.3232 ± 14.7762 | 828.3983 ± 10.9510 |
| RL1_hybrid_plain | 799.1889 ± 4.2779 | 798.2598 ± 4.1842 | 800.1181 ± 4.3789 | 741.7635 ± 17.0419 | 649.9589 ± 16.3898 | 833.5681 ± 18.2482 |
| RL_drop_L0 | 796.3133 ± 3.8725 | 795.1351 ± 3.4958 | 797.4915 ± 4.2634 | 732.6817 ± 3.3239 | 641.3811 ± 5.5118 | 823.9822 ± 7.4088 |
| RL_drop_L1 | 796.3843 ± 4.1685 | 795.0662 ± 3.8410 | 797.7024 ± 4.5092 | 731.5506 ± 3.4485 | 640.7716 ± 7.3709 | 822.3296 ± 6.7569 |
| RL1_scratch72 | 788.6004 ± 1.6623 | 787.4112 ± 2.3930 | 789.7897 ± 0.9564 | 721.1765 ± 4.5462 | 626.5086 ± 4.3750 | 815.8443 ± 4.7475 |
| RL1_online24 | 788.1669 ± 1.7978 | 786.5494 ± 2.6012 | 789.7844 ± 1.1888 | 724.6762 ± 5.2813 | 629.4507 ± 4.5749 | 819.9018 ± 6.0362 |
| RL1_offline_only | 817.8883 ± 8.0222 | 815.8660 ± 8.0124 | 819.9107 ± 8.0629 | 739.9701 ± 4.2968 | 653.0164 ± 12.2393 | 826.9239 ± 5.5609 |
| BC_MPC_student_L1 | 773.5786 ± 0.2048 | 772.0821 ± 0.2911 | 775.0752 ± 0.1210 | 707.9926 ± 0.4691 | 613.4833 ± 0.5845 | 802.5018 ± 0.4526 |
| BC_MPC_student_L0 | 775.4920 ± 0.0630 | 774.0299 ± 0.0311 | 776.9541 ± 0.1089 | 712.9289 ± 0.5656 | 620.0893 ± 0.8548 | 805.7684 ± 0.2879 |
| ArchB_L0 | 776.0781 ± 0.4994 | 774.6331 ± 0.5536 | 777.5232 ± 0.4451 | 709.0953 ± 0.9681 | 614.2619 ± 1.9689 | 803.9287 ± 0.4442 |
| ArchB_L1 | 777.7737 ± 1.2176 | 776.5190 ± 1.3370 | 779.0284 ± 1.0983 | 709.0746 ± 1.1196 | 614.3332 ± 1.0688 | 803.8161 ± 1.4512 |
| ArchB_plain | 775.7493 ± 0.7460 | 774.2025 ± 0.7919 | 777.2961 ± 0.7105 | 707.4033 ± 0.8162 | 612.6526 ± 1.0551 | 802.1539 ± 1.0025 |
| ArchB_drop_L0 | 776.7148 ± 0.5567 | 774.9295 ± 0.2024 | 778.5002 ± 0.9119 | 710.3434 ± 0.9541 | 616.5856 ± 0.9053 | 804.1012 ± 2.8102 |
| ArchB_drop_L1 | 776.5209 ± 0.0457 | 774.8782 ± 0.3084 | 778.1636 ± 0.3865 | 710.7742 ± 1.3116 | 616.5381 ± 1.4582 | 805.0104 ± 1.5662 |

### Paired differences in seconds per passenger

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| RL live | -3.0736 ± 5.7796 | -3.4975 ± 6.6310 | -2.6497 ± 4.9504 | -2.4657 ± 22.0534 | 2.5060 ± 32.0315 | -7.4374 ± 12.9707 |
| BC live | 1.9134 ± 0.2146 | 1.9478 ± 0.2665 | 1.8790 ± 0.1918 | 4.9363 ± 1.0293 | 6.6060 ± 1.3621 | 3.2665 ± 0.7144 |
| ArchB live | -1.6956 ± 1.6703 | -1.8860 ± 1.8372 | -1.5052 ± 1.5034 | 0.0207 ± 1.5860 | -0.0713 ± 1.5839 | 0.1127 ± 1.8510 |
| Tuned MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| Dropout live | -0.0710 ± 0.3579 | 0.0690 ± 0.4021 | -0.2109 ± 0.3203 | 1.1310 ± 1.5215 | 0.6095 ± 2.0551 | 1.6526 ± 1.0166 |
| ArchB dropout live | 0.1939 ± 0.5121 | 0.0513 ± 0.4780 | 0.3366 ± 0.6670 | -0.4308 ± 1.3629 | 0.0475 ± 1.6179 | -0.9092 ± 1.9361 |
| ArchB prior gain | -2.0244 ± 1.5751 | -2.3165 ± 1.7779 | -1.7323 ± 1.3763 | -1.6714 ± 1.1119 | -1.6806 ± 0.0170 | -1.6621 ± 2.2300 |
| Prior gain | -1.9155 ± 1.7051 | -1.8980 ± 1.6267 | -1.9330 ± 1.7926 | 4.9028 ± 25.0122 | 4.6358 ± 26.7836 | 5.1698 ± 24.4422 |
| Online gain | 16.7839 ± 4.1807 | 15.7082 ± 4.3489 | 17.8596 ± 4.0994 | 3.1094 ± 16.5693 | 7.6932 ± 27.0061 | -1.4744 ± 6.1515 |
| Warm vs 24 | -12.9375 ± 2.5323 | -13.6084 ± 1.6387 | -12.2666 ± 3.5229 | -12.1845 ± 9.5040 | -15.8725 ± 12.6131 | -8.4965 ± 6.4005 |
| Warm vs 72 | -12.5040 ± 4.5278 | -12.7466 ± 4.7712 | -12.2614 ± 4.4443 | -15.6842 ± 9.8486 | -18.8145 ± 11.2552 | -12.5540 ± 8.9927 |
| L0_MPC_matched minus RL1 | -25.6401 ± 3.8426 | -26.1653 ± 3.7046 | -25.1149 ± 3.9839 | -23.1266 ± 12.7784 | -24.3108 ± 14.7762 | -21.9425 ± 10.9510 |
| L_MPC_matched minus RL1 | -27.7585 ± 3.8426 | -28.1380 ± 3.7046 | -27.3790 ± 3.9839 | -28.8651 ± 12.7784 | -31.9926 ± 14.7762 | -25.7377 ± 10.9510 |
| one_move_MPC minus RL1 | -26.3704 ± 3.8426 | -26.9230 ± 3.7046 | -25.8177 ± 3.9839 | -28.2522 ± 12.7784 | -32.0144 ± 14.7762 | -24.4899 ± 10.9510 |
| BC_MPC_student_L1 minus RL1 | -27.5258 ± 3.8347 | -28.0757 ± 3.7265 | -26.9759 ± 3.9538 | -28.8681 ± 12.8225 | -31.8398 ± 15.0943 | -25.8965 ± 10.7164 |
| own_skip6 minus RL1 | -10.9294 ± 3.8426 | -10.6076 ± 3.7046 | -11.2512 ± 3.9839 | -16.7649 ± 12.7784 | -19.4335 ± 14.7762 | -14.0963 ± 10.9510 |
| L0_MPC_matched minus BC1 | 1.8857 ± 0.2048 | 1.9104 ± 0.2911 | 1.8610 ± 0.1210 | 5.7415 ± 0.4691 | 7.5290 ± 0.5845 | 3.9539 ± 0.4526 |
| L_MPC_matched minus BC1 | -0.2327 ± 0.2048 | -0.0622 ± 0.2911 | -0.4031 ± 0.1210 | 0.0030 ± 0.4691 | -0.1528 ± 0.5845 | 0.1588 ± 0.4526 |
| one_move_MPC minus BC1 | 1.1554 ± 0.2048 | 1.1527 ± 0.2911 | 1.1582 ± 0.1210 | 0.6160 ± 0.4691 | -0.1746 ± 0.5845 | 1.4066 ± 0.4526 |
| own_skip6 minus BC1 | 16.5964 ± 0.2048 | 17.4681 ± 0.2911 | 15.7247 ± 0.1210 | 12.1032 ± 0.4691 | 12.4063 ± 0.5845 | 11.8002 ± 0.4526 |
| L0_MPC_matched minus ArchB1 | -2.3093 ± 1.2176 | -2.5265 ± 1.3370 | -2.0921 ± 1.0983 | 4.6594 ± 1.1196 | 6.6792 ± 1.0688 | 2.6397 ± 1.4512 |
| L_MPC_matched minus ArchB1 | -4.4277 ± 1.2176 | -4.4991 ± 1.3370 | -4.3563 ± 1.0983 | -1.0790 ± 1.1196 | -1.0026 ± 1.0688 | -1.1555 ± 1.4512 |
| one_move_MPC minus ArchB1 | -3.0396 ± 1.2176 | -3.2842 ± 1.3370 | -2.7950 ± 1.0983 | -0.4661 ± 1.1196 | -1.0245 ± 1.0688 | 0.0923 ± 1.4512 |
| BC_MPC_student_L1 minus ArchB1 | -4.1950 ± 1.0467 | -4.4369 ± 1.0848 | -3.9532 ± 1.0092 | -1.0820 ± 0.6924 | -0.8499 ± 0.6257 | -1.3142 ± 1.0568 |
| own_skip6 minus ArchB1 | 12.4014 ± 1.2176 | 13.0312 ± 1.3370 | 11.7715 ± 1.0983 | 11.0212 ± 1.1196 | 11.5564 ± 1.0688 | 10.4859 ± 1.4512 |
| Restricted MPC minus RL0 | -22.5665 ± 7.6544 | -22.6678 ± 8.3870 | -22.4651 ± 6.9240 | -20.6609 ± 10.0747 | -26.8168 ± 17.8361 | -14.5051 ± 5.3287 |
| Restricted MPC minus BC0 | -0.0277 ± 0.0630 | -0.0374 ± 0.0311 | -0.0179 ± 0.1089 | 0.8052 ± 0.5656 | 0.9231 ± 0.8548 | 0.6874 ± 0.2879 |
| Restricted MPC minus ArchB0 | -0.6138 ± 0.4994 | -0.6406 ± 0.5536 | -0.5870 ± 0.4451 | 4.6388 ± 0.9681 | 6.7505 ± 1.9689 | 2.5271 ± 0.4442 |
| MPC live W + V | 1.4953 ± 0.0000 | 1.4402 ± 0.0000 | 1.5504 ± 0.0000 | 3.2669 ± 0.0000 | 4.9992 ± 0.0000 | 1.5346 ± 0.0000 |
| RL live W + V | -4.4268 ± 8.8995 | -4.5705 ± 9.2805 | -4.2832 ± 8.5650 | -0.1070 ± 16.1431 | 6.5434 ± 25.9989 | -6.7574 ± 8.9422 |
| Retention margin | -4.7683 ± 5.7796 | -5.0756 ± 6.6310 | -4.4610 ± 4.9504 | -7.0565 ± 22.0534 | -3.6394 ± 32.0315 | -10.4736 ± 12.9707 |
| BC live W + V | 1.9608 ± 0.4156 | 1.9441 ± 0.3331 | 1.9775 ± 0.5069 | 2.8800 ± 0.2555 | 4.4156 ± 0.5533 | 1.3444 ± 0.1007 |
| BC retention margin | 0.2187 ± 0.2146 | 0.3697 ± 0.2665 | 0.0677 ± 0.1918 | 0.3455 ± 1.0293 | 0.4605 ± 1.3621 | 0.2304 ± 0.7144 |
| ArchB live W + V | -3.3257 ± 1.0711 | -3.4179 ± 0.9929 | -3.2334 ± 1.1549 | -0.0868 ± 2.7135 | -0.0758 ± 0.5862 | -0.0979 ± 4.9518 |
| ArchB retention margin | -3.3902 ± 1.6703 | -3.4641 ± 1.8372 | -3.3164 ± 1.5034 | -4.5701 ± 1.5860 | -6.2167 ± 1.5839 | -2.9235 ± 1.8510 |

### Retention and negative controls

Retention divides the paired live gain by the matched MPC gain within each seed. A nonpositive denominator leaves the ratio undefined. Fixed and split are restricted minus live costs. Shuffle loss is shuffled minus live. Residual is restricted minus shuffled. All four control columns use seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Fixed | Split | Shuffle loss | Residual |
|---|---|---|---|---|---|---|---|
| RL | -42.968% ± 384.306% | 32.623% ± 416.980% | -195.970% ± 341.767% | -0.6108 ± 8.8735 | -0.6114 ± 8.8745 | 1.0275 ± 2.3855 | -3.4932 ± 21.8548 |
| BC | 86.020% ± 17.936% | 85.995% ± 17.732% | 86.071% ± 18.823% | 0.9660 ± 4.5359 | 0.9660 ± 4.5359 | 6.8163 ± 0.3353 | -1.8800 ± 0.9546 |
| ArchB | 0.361% ± 27.638% | -0.928% ± 20.619% | 2.968% ± 48.773% | 0.4408 ± 1.0316 | 0.4411 ± 1.0319 | 4.3597 ± 0.3196 | -4.3390 ± 1.3721 |

Matched MPC shuffle loss was 7.4822 ± 0.0000 s/pax. Residual gain was -1.7438 ± 0.0000 s/pax.

To check whether a weak restricted twin inflates retention, the sensitivity below uses the lower of the learned and matched MPC restricted costs in each stratum. This comparison retains the original denominator. The prospective numerical gate above uses the actual learned twins.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 |
|---|---|---|---|
| RL | -403.009% ± 222.678% | -316.472% ± 192.353% | -578.168% ± 288.551% |
| BC | 86.020% ± 17.936% | 85.995% ± 17.732% | 86.071% ± 18.823% |
| ArchB | 0.361% ± 27.638% | -0.928% ± 20.619% | 2.968% ± 48.773% |

### Held-out Panel A diagnostics and CPU latency

| Policy (ArchB = paired-branch simulator RL) | Start MAPE | Start bias | Core balanced sign | Core paired MAE | Mean regret | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|---|---|---|
| RL1_hybrid | 2.612% ± 0.249% | -3.2594 ± 13.7102 | 49.938% ± 4.774% | 2.4858 ± 0.2860 | 0.4534 ± 0.1003 | 48.981% ± 5.676% | 2.5350 ± 0.2735 |
| ArchB_L1 | 2.177% ± 0.396% | -12.9999 ± 3.2518 | 61.507% ± 4.779% | 0.7653 ± 0.1625 | 0.2068 ± 0.0945 | 62.293% ± 6.958% | 0.7284 ± 0.1647 |

Round 3B reported −27.74 s/pax on reference actions. The selected offline RL1 checkpoints now have a mean post-fit residual of -1.1989 ± 0.3494 s/pax on reference actions and -1.2869 ± 0.4771 on other actions. At the same Round 3D weights, the previous subtraction gives -19.5426 ± 1.8497 s/pax on reference actions. Matching the continuation and subtraction removes the algebraic expectile–mean shift. Finite samples, value error and the behavior mixture can still give a nonzero reference mean. Only the paired forks compare actions at the same state.

CPU measurements are in milliseconds with 1,000 warm requests per controller per seed.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.5826 ± 0.0680 | 0.4033 ± 0.0208 | 0.9953 ± 0.0058 | 1.1176 ± 0.0718 | 1.3413 ± 0.0410 | 0.0000 ± 0.0000 |
| one_move_MPC | 0.4242 ± 0.0367 | 0.2683 ± 0.0033 | 0.3600 ± 0.0055 | 0.4094 ± 0.0095 | 0.5389 ± 0.0901 | 0.0000 ± 0.0000 |
| BC_MPC_student_L0 | 1.6569 ± 0.5336 | 0.4669 ± 0.0123 | 0.5700 ± 0.0428 | 0.7085 ± 0.1285 | 1.1929 ± 0.1814 | 0.0000 ± 0.0000 |
| BC_MPC_student_L1 | 0.6883 ± 0.0253 | 0.4479 ± 0.0100 | 0.5462 ± 0.0274 | 0.6319 ± 0.0700 | 0.8687 ± 0.1750 | 0.0000 ± 0.0000 |
| RL1_hybrid | 0.6495 ± 0.0369 | 0.4387 ± 0.0107 | 0.5449 ± 0.0239 | 0.6336 ± 0.0724 | 1.0138 ± 0.2568 | 0.0000 ± 0.0000 |
| ArchB_L1 | 0.7178 ± 0.0351 | 0.4339 ± 0.0065 | 0.5362 ± 0.0157 | 0.6493 ± 0.0853 | 0.9150 ± 0.1753 | 0.0000 ± 0.0000 |

### Native parity and paired-branch training costs

SUMO 1.25.0 matched 216/216 episodes. The visit difference count was 0/241,920 and the passenger difference count was 0/967,680. Maximum absolute ΔY was 0.000000000 s/pax. The native checks found 0 premature departures, 0 missed alightings, 0 teleports and 0 warnings.

Training costs sum all four independent paired-branch fits for every seed. The base and validation counts include repeated use of the same authorized days across fits. Wall seconds are summed over parallel jobs. This invocation took 1,879.14 s before rendering.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB total | 288 | 18,432 | 100,023 | 2,792,285,178 | 31,358,574 | 30,757.42 | 1080 | 98,106,995 | 1,088,640 | 108,000 | 9,671.21 |

### Side-by-side gate decisions

RL uses unbranched trajectories, BC uses supervised MPC labels, and ArchB uses paired-branch simulator RL. BC has no value or counterfactual difference target. N/A marks those two inapplicable gates. Each cell lists seed results in order 42, 43, 44, followed by the all-seed decision. The engineering comparison, strict zero completion loss and shuffle test are reported separately from point superiority and the 0.10 pp completion bound. Independent review remains outstanding.

| Roadmap gate or diagnostic (ArchB = paired-branch simulator RL) | RL | BC | ArchB |
|---|---|---|---|
| Physical integrity | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Matched MPC gain > 0 in both panels | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Learned live gain > 0 in both panels | FAIL / FAIL / PASS → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| Retention ≥ 80% pooled and in each stressed cell | FAIL / FAIL / PASS → **FAIL** | PASS / FAIL / PASS → **FAIL** | FAIL / FAIL / FAIL → **FAIL** |
| Day-shuffle falsification | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | PASS / FAIL / PASS → **FAIL** |
| G_learn ≥ 0 vs full MPC | FAIL / FAIL / FAIL → **FAIL** | PASS / FAIL / FAIL → **FAIL** | FAIL / FAIL / FAIL → **FAIL** |
| Gain ≥ 0 vs best low-compute rival | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| Loss ≤ 1 s/pax and lower p99 vs full MPC | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| 1 s/pax vs low-compute rivals | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| CPU measurement | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Core completion loss ≤ 0.10 pp | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Core completion loss ≤ 0.00 pp | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Background completion loss ≤ 0.10 pp | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Core harm ≤ 5 s/pax per cell | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| Background harm ≤ 5 s/pax per cell | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | FAIL / FAIL / FAIL → **FAIL** |
| Start-value MAPE < 10% | PASS / PASS / PASS → **PASS** | N/A | PASS / PASS / PASS → **PASS** |
| Balanced action-sign accuracy ≥ 70% | FAIL / FAIL / FAIL → **FAIL** | N/A | FAIL / FAIL / FAIL → **FAIL** |
| Three training seeds | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Independent review for expansion | FAIL / FAIL / FAIL → **FAIL** | FAIL / FAIL / FAIL → **FAIL** | FAIL / FAIL / FAIL → **FAIL** |

### Round 3C → Round 3D

Each entry compares three-seed means on the same eight evaluation days. Lower costs, errors and latencies are better. Higher gains, retention and sign accuracy are better. Changes combine the effects of all revisions. The same panels were used in both rounds, so this comparison is developmental.

The archived Round 3C report has SHA-256 `4af661d39b7fb7b1685e3dd216d7b7e0d954afbe3969a20e5098ec9387ac903b`. Its extracted means and sample SDs are in `round3c_baseline.json`.

| Measure (ArchB = paired-branch simulator RL) | RL | BC | ArchB |
|---|---|---|---|
| Restricted validation Y (s/pax) | 802.2315 → 807.1442 | 789.1251 → 784.2962 | 792.9758 → 784.6138 |
| Live validation Y (s/pax) | 802.8891 → 810.9704 | 784.1612 → 782.3575 | 791.2647 → 786.1512 |
| Restricted evaluation Y (s/pax) | 793.3108 → 798.0308 | 779.2438 → 775.4920 | 782.7940 → 776.0781 |
| Live evaluation Y (s/pax) | 794.6363 → 801.1044 | 775.3065 → 773.5786 | 782.3961 → 777.7737 |
| Live background Y (s/pax) | 826.4991 → 847.6949 | 815.2543 → 813.9372 | 833.1983 → 827.5307 |
| G_learn (s/pax) | -21.2904 → -27.7585 | -1.9605 → -0.2327 | -9.0501 → -4.4277 |
| Gain vs one move (s/pax) | -19.9023 → -26.3704 | -0.5724 → 1.1554 | -7.6620 → -3.0396 |
| Panel A live gain (s/pax) | -1.6015 → -3.4975 | 4.0269 → 1.9478 | 0.3193 → -1.8860 |
| Panel B live gain (s/pax) | -1.0496 → -2.6497 | 3.8477 → 1.8790 | 0.4766 → -1.5052 |
| Stressed retention | 46.30% → -42.97% | 198.36% → 86.02% | 16.42% → 0.36% |
| Anchored retention | -348.90% → -403.01% | 55.18% → 86.02% | -9.71% → 0.36% |
| Start MAPE | 5.56% → 2.61% | N/A | 1.85% → 2.18% |
| Core balanced sign | 51.90% → 49.94% | N/A | 60.33% → 61.51% |
| Core paired MAE (s/pax) | 2.0888 → 2.4858 | N/A | 0.7287 → 0.7653 |
| CPU p99 (ms) | 0.5886 → 0.6336 | 0.5965 → 0.6319 | 0.5995 → 0.6493 |
