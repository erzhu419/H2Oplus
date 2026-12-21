# Network B Pilot 1C falsification study, Round 3E

**Expansion decision — HOLD**

- **RL** — Architecture A, unbranched trajectory-only RL
- **BC** — Supervised search distillation from matched MPC
- **ArchB** — Architecture B, paired-branch simulator RL without an MPC teacher

Base commit `74e02e88d098ba225e68a4273e0ea8eb6d4e2dcc` with working-tree source hashes in the JSON. Torch 2.4.1 on CPU. SUMO 1.25.0. The primary link_one forecast extrapolates the measured first approach link only. All choices used training and validation days. Panel A (12001–12004) and Panel B (12101–12104) entered the evaluation only after freezing the policies. No closed development or sealed confirmation days entered this pilot.

Round 3E reserves the first four vehicle slots for the own line and the last four for the rival line (P0-01). Each line selects its nearest tokens independently. At a fixed recipient state, masking or shuffling rival events preserves every own-line token and validity bit. Restricted actors never call placebo donors (P2-02). The numerical retention gate now requires both raw and anchored margins to be nonnegative in all three strata (P1-01).

The primary cost is 2W + V in seconds per core passenger. Positive differences favor the second policy. Each of the 16 recurring cells has weight 1/16 within a day. Intervals use two-sided Student t limits on whole-day paired means, with eight days overall and four days in each panel. Intervals describe traffic-day variation for each fixed training seed. All outcomes are developmental.

## Live policies on the 16-cell mixture

Each row shows core cost, the gain against full matched MPC and the gain against one_move_MPC in s/pax. A positive gain favors the learner. The CPU p99 uses batch size one. The final scorecard gives every gate by seed.

| Policy (ArchB = paired-branch simulator RL) | Y | G_learn vs full MPC | Gain vs one move | CPU p99 ms | Decision |
|---|---|---|---|---|---|
| RL1_hybrid | 801.3020 ± 4.6462 | -27.9560 ± 4.6462 | -26.5679 ± 4.6462 | 0.6690 ± 0.0800 | HOLD |
| BC_MPC_student_L1 | 773.5590 ± 0.1353 | -0.2130 ± 0.1353 | 1.1751 ± 0.1353 | 0.6785 ± 0.0953 | HOLD |
| ArchB_L1 | 777.7772 ± 1.5215 | -4.4312 ± 1.5215 | -3.0431 ± 1.5215 | 0.6450 ± 0.0883 | HOLD |

## Training choices

The behavior mixture and each matched teacher use the same 48 traffic tapes. The behavior mixture assigns 40% to own_skip6 and 20% each to zero, restricted analytic and uniform feasible commands. Each logged transition has both observation masks. All arms use the same integer menu except the historical own_line_h_H sensitivity, which retains stop 6. The merge and analytic rules use nearest feasible projection. The common MPC price minimizes mean training Y across the two planners. When an individual price equals the common price, both rows report the same rollout for that planner and observation mask.


| Penalty | Restricted Y | Live Y | Mean Y |
|---|---|---|---|
| 0.0 | 777.869950 | 776.498961 | 777.184455 |
| 0.25 | 777.805930 | 776.426997 | 777.116463 |
| 1.0 | 777.725847 | 776.343792 | 777.034820 |
| 4.0 | 777.435205 | 775.947212 | 776.691209 |

Shared price 4.0, individual prices 4.0 and 4.0. Search used 384 fast episodes in 17.65 s.

| Archive | Teacher | Teacher Y | Days | Decisions | Wall s | SHA-256 |
|---|---|---|---|---|---|---|
| offline | none | — | 48 | 21504 | 1.55 | f44b207221490c59b1dcba16ccc6393662202e26e9e6fae3c1cf4d8909978d3f |
| teacher | L_MPC_matched | 775.947212 | 48 | 21504 | 2.31 | 61cfce9bc5a6a96051f696c65c78bed0e0451d5924b5e0656843d39c74c1d18f |
| teacher_L0 | L0_MPC_matched | 777.435205 | 48 | 21504 | 2.02 | 31fb4304196ed5b21dc7d8dc01446eec8472fefe867c4b848b57e3405561988c |

All three archives contain 21,504 decisions with two byte-identical 19-element local vectors per decision. The published nominal rate and stop-specific captive and shared rates are scaled by headway and capacity. The tracker removes pressure and shocks before computing the priors. Both the plain and quadratic actors use all 19 inputs. Two Linear, LayerNorm and SiLU stages encode each input block. The actor combines 19 local features with 64 pooled vehicle features. The separate critic combines the 19 local features with two clock features. Linear layers use standard PyTorch initialization. Subtracting the reference score gives an exact zero at own_skip6 for every head.

### BC students

BC_MPC_student_L1 (JSON key BC_MPC_student) learns L_MPC_matched decisions. BC_MPC_student_L0 uses the restricted mask and L0_MPC_matched labels. The two students use the same architecture. The teacher cost averages daily core passenger costs. Both use 10,000 AdamW updates in batches of 256 with weight decay 0.0001 and cosine decay from 0.001 to 0.0001, retaining the lowest validation cost across evaluations every 2,000 updates.

The scores below separate final training fit from validation-based selection. Intermediate holds count predictions at 15, 30 and 45 seconds out of 21,504 training decisions.

| Seed | Student | Final CE | Train accuracy | Intermediate holds | Selected step | Validation Y |
|---|---|---|---|---|---|---|
| 42 | BC_MPC_student_L1 | 0.069509 | 97.275% | 1554 | 6000 | 781.70833 |
| 42 | BC_MPC_student_L0 | 0.051056 | 98.052% | 1576 | 8000 | 784.38798 |
| 43 | BC_MPC_student_L1 | 0.065952 | 97.433% | 1617 | 8000 | 782.59490 |
| 43 | BC_MPC_student_L0 | 0.052687 | 97.986% | 1528 | 10000 | 784.45391 |
| 44 | BC_MPC_student_L1 | 0.061263 | 97.526% | 1500 | 6000 | 782.13552 |
| 44 | BC_MPC_student_L0 | 0.056610 | 97.749% | 1527 | 8000 | 784.75342 |

### Architecture A, unbranched trajectory-only RL

RL fits only logged trajectories. Its action forks are held-out diagnostics. Only the value branches receive the normalized clock and remaining core fraction. The critic uses the same local information under both masks. The actor also receives the masked vehicle set. Mean calibration under greedy deployment is an empirical check. The mean head fits complete returns and the lower cost expectile (0.25) supplies offline continuation values for physical-time λ-returns with a 600 s decay horizon. The action head subtracts the same frozen value used in continuation. Offline and older replay use the lower expectile, and fresh online rows use the mean. Each cost is standardized by its own residual SD. Greedy decisions minimize core cost. The three other costs provide auxiliary targets.

Offline RL fitting uses 10,000 Adam updates at 0.0003 with batch size 256. RL refreshes frozen targets every 500 updates. The conservative penalty uses temperature 1 in advantage units and α in {0.01, 0.05} for offline fitting only. Online training adds four new days per batch with exploration falling from 10% to 2%. Each batch uses 150 AdamW updates at learning rate and weight decay 0.0001, with gradient norm clipped at 1 throughout RL fitting. New days use on-policy traces with frozen mean continuation and complete returns for the mean head. Earlier trajectories receive fresh one-step targets with mean continuation for the mean head and lower expectile continuation for the other heads. Warm starts carry no offline transitions into replay. Only days 11201–11208 select the regularizer and the best checkpoint, including batch zero. RL1_online24 and RL1_scratch72 use cold-initialized weights with shared offline return normalization (`mu`, `sd`) from the behavior archive (P2-01). Both arms validate own_skip6 before fitting and explore around it on the first batch. They deploy own_skip6 if no later batch improves its validation cost. Dropout validation averages both masks.

### Architecture B, paired-branch simulator RL

The first base and continuation policies use own_skip6. Three iterations use eight disjoint ONLINE days each, covering 11101–11124. Each iteration covers the complete headway × demand ratio × pressure factorial. Each day contributes the second visit in each of 64 strata crossing direction, control stop and 900 s core interval. A singleton contributes its only visit. Missing strata stop the run. After the full tape is drawn the simulator separates the two directions, whose routes, queues, passengers and observations are disjoint. Both interacting lines remain together. Each base episode covers both directions. Only the affected direction is simulated and charged again in each suffix. Every feasible hold, including the reference, runs to the horizon on the same traffic tape under that arm's frozen continuation. Differences from the reference use directional core and background passenger costs, unfinished core fraction and active bus-hours. No MPC teacher or fluid surrogate enters this training. The stationary ResidualQ actor uses the same masked vehicle set and menu at deployment with no simulator calls.

ArchB_L0 uses only its own restricted continuation. ArchB_L1 uses live observations with the local quadratic feature, and ArchB_plain removes that feature. ArchB_drop shares weights across masks and randomizes the rival channel with probability 0.5, using common bus-stop mask draws for paired continuations. All training tapes are coupled. The uncoupled controls test unseen layouts.

The first target is ΔY_stationary = ΔY_core + (N_bg / N_core) × ΔY_bg. This prices every passenger's 2W + V equally in seconds per core passenger. Whenever ΔY_bg is zero it recovers ΔY_core exactly. The three auxiliary targets remain ΔY_bg, Δu and ΔB. Training standardizes each target over all feasible actions in the cumulative buffer. Sampling weights are 1, 0.5 and 0.25 from newest to oldest. The final buffer contains 1,536 states per fit. The loss adds stationary MSE, 0.1 times mean auxiliary MSE and 0.1 times regret-weighted softmin cross-entropy. The temperature is 0.25 in stationary SD units and the range weight is capped at 2. A separate mean head fits normalized Monte Carlo returns from all base trajectories collected so far. Start MAPE tests how these estimates transfer to the selected greedy policy. Each iteration uses 3,000 AdamW updates in batches of 64 with cosine decay from 0.001 to 0.0001, weight decay 0.001 and gradient norm clipping at 1. The eight validation days select the lowest core cost at updates 1,000, 2,000 and 3,000. Each iteration's winner supplies the next continuation. The best of all nine checkpoints is deployed. Dropout selection averages the two validation masks.

## Training seed 42

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | FAIL | A, B -8.428735, -6.325598 |
| RL | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw -17.574014 / -39.651922 / +4.503893, anchored -45.726228 / -71.537273 / -19.915182 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 -13.348255 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -29.668489 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -29.582531 |
| RL | Engineering margin | FAIL | RL1 loss +29.668489, p99 0.709220 vs 1.256806 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +29.582531 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.043403 pp vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 73.599375 s/pax vs BC_MPC_student_L1 at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 84.545365 s/pax vs BC_MPC_student_L1 at (360, 'sigma_45', 0.5, 1.0), limit 5 |
| RL | Start value | PASS | MAPE 5.8225% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 62.0420%, 119/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.868910, +2.069560 |
| BC | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw +0.705836 / +1.737922 / -0.326250, anchored +0.705836 / +1.737922 / -0.326250 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -1.738639 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.085958 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.302154 |
| BC | Engineering margin | PASS | BC1 loss +0.085958, p99 0.723372 vs 1.256806 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.302154 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.008681 pp vs own_skip6 at (600, 'sigma_75', 0.5, 1.0), limit 0.1 |
| BC | Core harm | PASS | 1.661849 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 1.506944 s/pax vs L0_MPC_matched at (600, 'sigma_75', 0.5, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | PASS | A, B +0.656843, +0.618165 |
| ArchB | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw -1.743122 / -3.526336 / +0.040091, anchored -1.743122 / -3.526336 / +0.040091 |
| ArchB | Day-shuffle falsification | PASS | Restricted minus shuffled ArchB1 -2.791113 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -2.759134 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -2.673176 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +2.759134, p99 0.615361 vs 1.256806 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +2.673176 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 8.130143 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| ArchB | Background harm | FAIL | 24.051360 s/pax vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 1.2039% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 66.9794%, 121/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Each retention cell shows raw / anchored retention relative to the matched MPC live gain. The anchor uses the lower of the two restricted mean costs (learned and matched MPC) in that stratum. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | -226.248% / -716.834% | -436.180% / -851.257% | 198.674% / -444.749% | +20.17295 | +2.90039 | +23.86771 | +29.66849 |
| BC | 92.300% / 92.300% | 102.624% / 102.624% | 71.404% / 71.404% | -0.06318 | +0.04340 | -0.00085 | +0.08596 |
| ArchB | 49.624% / 49.624% | 34.095% / 34.095% | 81.056% / 81.056% | +1.27826 | -3.88463 | +10.52839 | +2.75913 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The gate subtracts 80% of matched MPC live gain from each of the raw and anchored gains. The paired differences table reports raw margins. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 466.32 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 815.84115 | 12.0494 | 12634 | -2.137993714725541 | -21.0461571311244 | 10000 | 184.20 |
| RL0_hybrid | 0.05 | 813.08674 | 13.0693 | 12634 | -2.8010705961057303 | -14.645393615930862 | 10000 | 186.86 |
| RL1_hybrid | 0.01 | 827.24965 | 11.7229 | 12634 | -2.1105355289669103 | -15.590540970487327 | 10000 | 182.66 |
| RL1_hybrid | 0.05 | 829.14878 | 12.1071 | 12634 | -2.458527198798829 | -7.691828891421493 | 10000 | 187.90 |
| RL1_hybrid_plain | 0.01 | 860.26557 | 9.9346 | 12634 | -2.0411318524330255 | -4.393676652981691 | 10000 | 184.77 |
| RL1_hybrid_plain | 0.05 | 854.18899 | 11.7890 | 12634 | -2.040229231636415 | -20.999361403359064 | 10000 | 184.00 |
| RL_drop | 0.01 | 827.74158 | 11.7312 | 12634 | -2.318140441909208 | -17.687223099453146 | 10000 | 201.74 |
| RL_drop | 0.05 | 808.65927 | 13.0842 | 12634 | -2.1590087360450982 | -20.901041264044164 | 10000 | 199.60 |
| BC_MPC_student_L1 | BC | 781.70833 | — | — | — | — | 10000 | 179.45 |
| BC_MPC_student_L0 | BC | 784.38798 | — | — | — | — | 10000 | 178.33 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 813.08674 | 1 | 804.29058 | 24 | 10752 | 61 | 464 | -0.2085406159483653 | -0.2085406159483653 | 900 | 82.95 |
| RL1_hybrid | 0.01 | 827.24965 | 2 | 811.55851 | 24 | 10752 | 61 | 1897 | 0.2697015420304242 | -2.1126001223471293 | 900 | 80.17 |
| RL1_hybrid_plain | 0.05 | 854.18899 | 1 | 802.91461 | 24 | 10752 | 61 | 807 | 0.29399825293035264 | 0.29399825293035264 | 900 | 80.44 |
| RL_drop | 0.05 | 808.65927 | 0 | 808.65927 | 24 | 10752 | 61 | — | — | — | 900 | 101.74 |
| RL1_scratch72 | none | 800.87422 | 3 | 794.17031 | 72 | 32256 | 61 | 4089 | 1.797135143847312 | -73.50288690956222 | 2700 | 298.59 |
| RL1_online24 | none | 800.87422 | 5 | 795.08769 | 24 | 10752 | 61 | 6053 | 2.2086488875269743 | -68.9881539598029 | 900 | 97.02 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 782.29362 | 782.08248 | **781.70833** | 782.72178 | 782.85428 | 6000 |
| BC_MPC_student_L0 | 784.68650 | 785.14106 | 785.91196 | **784.38798** | 784.74477 | 8000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.069509 | 97.275% | 18601 | 818 | 425 | 311 | 711 | 638 |
| BC_MPC_student_L0 | 0.051056 | 98.052% | 18460 | 753 | 554 | 269 | 609 | 859 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 787.94247 | 793.02205 | 793.46360 | 1000 | — | 181.35 | 21.63 | 17.21 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2790 | 1.2337214 | 0.0 | 786.89369 | 786.85763 | 787.72816 | 2000 | — | 226.38 | 15.78 | 12.41 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2750 | 1.2160207 | 0.0 | 786.62655 | 786.93516 | 787.71054 | 1000 | yes | 227.81 | 16.86 | 12.43 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.37056 | 792.83671 | 795.40979 | 1000 | — | 179.32 | 21.11 | 17.21 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2792 | 1.2498971 | 0.0 | 787.06911 | 785.95125 | 785.13567 | 3000 | — | 233.29 | 15.54 | 12.66 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2740 | 1.2125735 | 0.0 | 784.09196 | 786.64993 | 787.49734 | 1000 | yes | 236.01 | 16.59 | 11.42 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 792.37455 | 791.51055 | 794.35597 | 2000 | — | 184.55 | 23.85 | 16.05 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2785 | 1.2121813 | 0.0 | 788.50463 | 789.48852 | 789.63414 | 1000 | — | 228.60 | 16.36 | 11.82 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2731 | 1.1949216 | 0.0 | 786.76801 | 785.94607 | 788.65284 | 2000 | yes | 232.75 | 16.37 | 11.49 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 791.35666 | 792.48609 | 795.06283 | 1000 | — | 179.82 | 23.71 | 31.20 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2783 | 1.2865069 | 0.0 | 786.98271 | 785.77001 | 786.26172 | 2000 | — | 224.33 | 16.37 | 25.40 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2750 | 1.2485296 | 0.0 | 785.40956 | 787.28442 | 789.21060 | 1000 | yes | 232.80 | 14.51 | 20.31 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,344 | 232,413,443 | 2,617,413 | 2,560.20 | 72 | 6,518,664 | 72,576 | 9,000 | 731.90 |
| ArchB_L1 | 24 | 1,536 | 8,336 | 233,546,774 | 2,613,234 | 2,569.00 | 72 | 6,550,280 | 72,576 | 9,000 | 743.20 |
| ArchB_plain | 24 | 1,536 | 8,320 | 231,062,599 | 2,608,969 | 2,551.61 | 72 | 6,541,610 | 72,576 | 9,000 | 741.86 |
| ArchB_drop | 24 | 1,536 | 8,337 | 233,546,194 | 2,613,528 | 2,565.62 | 144 | 13,096,287 | 145,152 | 9,000 | 768.48 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 41 | 17.750 | 10.854 |
| 1 | 192 | 0 | 0 | 13.656 | 13.656 |
| 2 | 192 | 0 | 0 | 13.729 | 13.729 |
| 3 | 192 | 0 | 0 | 9.229 | 9.229 |
| 4 | 192 | 3 | 1 | 13.578 | 13.656 |
| 5 | 192 | 14 | 2 | 15.766 | 15.688 |
| 6 | 192 | 37 | 3 | 12.521 | 11.974 |
| 7 | 192 | 114 | 18 | 12.682 | 13.562 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | 9e3707a8fe8287f7d5147eea9d08a8af111d5e7524c464bdd855b4b547243cd4 |
| RL1_hybrid | 2ff3fab28cd45b2f38c994ecbd0ba3bb014deafac3fe3de44eaa59549680028e |
| RL1_hybrid_plain | 7e51053bd8a1d532cf80d84db0a9c753f065d66637adc9fc757ea5b79d4e6ca0 |
| RL_drop | d0d497c4120ac11d11ac0d00537d4b8956eaa122fce335dd9e870985cccbb5ef |
| RL1_scratch72 | 5478954e5a877485e86a0a657faafde863d5773cb250d451e96d0fbe30127fd8 |
| RL1_online24 | 416b0dbc98614ff03ba73d22cdbf13df11dc743debf814f2723be3b25a5ba665 |
| RL1_offline_only | 4a466cf52635a2a8feb79de21619f9636a7e782e76fa807afae25521de1e98e5 |
| BC_MPC_student_L1 | 1374e0e3c72f80a0ec9eafc0623a2a264c552fcd4df2702705d3bdc289a85c25 |
| BC_MPC_student_L0 | 671fe76243a2b1bf94549bb3192d371f5904900e5aaafc8e686260da04686ff1 |
| ArchB_L0 | 8f02ebee921ac7e00a735f456d51d2040e6ca83107f64d8c90eaff8750caa37b |
| ArchB_L1 | fcb2a1ffda358fc83e30fa1f3ecc80a4d0800705c2e9b9c2aa879503a5e943b1 |
| ArchB_plain | 9c7fc25de0a333f8b8a650fea3ef244b2ea803beb69e6a5cd3bcca3a8ce79942 |
| ArchB_drop | bdb2f7dafa8f08ea247f1c2e3ca1fb0474fc2cd6eebf7ca691dac24116232872 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | -7.3772 [-9.2842, -5.4702] | -8.4287 [-11.7769, -5.0806] | -6.3256 [-9.7989, -2.8523] | -12.9832 [-17.4074, -8.5591] | -33.5065 [-43.3400, -23.6730] | +7.5400 [+2.6276, +12.4524] |
| BC live | +1.9692 [+1.3688, +2.5697] | +1.8689 [+0.4737, +3.2641] | +2.0696 [+1.0533, +3.0858] | +5.2966 [+3.6735, +6.9197] | +7.8834 [+4.8485, +10.9183] | +2.7099 [+1.1134, +4.3064] |
| ArchB live | +0.6375 [-0.3593, +1.6343] | +0.6568 [-1.0255, +2.3392] | +0.6182 [-1.7412, +2.9775] | +2.8477 [+0.2757, +5.4196] | +2.6191 [-0.3019, +5.5401] | +3.0762 [+0.5610, +5.5915] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | +0.4415 [-0.5517, +1.4347] | +0.7689 [-1.4498, +2.9876] | +0.1140 [-1.5267, +1.7548] | +2.7236 [-0.1873, +5.6346] | +3.8029 [-1.0775, +8.6833] | +1.6444 [-1.6356, +4.9244] |
| ArchB dropout live | +1.1666 [+0.3906, +1.9426] | +1.2969 [-0.7489, +3.3426] | +1.0363 [+0.1470, +1.9257] | +1.3763 [-0.1135, +2.8661] | +1.2849 [+0.1800, +2.3898] | +1.4677 [-1.2510, +4.1865] |
| ArchB prior gain | +2.2154 [+1.0670, +3.3638] | +1.7885 [-0.3940, +3.9709] | +2.6423 [+0.3720, +4.9126] | +2.0565 [+0.2534, +3.8596] | +1.2748 [-1.0919, +3.6414] | +2.8383 [-0.1871, +5.8637] |
| Prior gain | -9.7756 [-13.2895, -6.2618] | -9.4070 [-17.0464, -1.7675] | -10.1443 [-16.8592, -3.4294] | -25.5709 [-30.9367, -20.2051] | -48.3250 [-54.7005, -41.9495] | -2.8168 [-10.1132, +4.4796] |
| Online gain | +12.4252 [+9.4100, +15.4404] | +11.0636 [+6.6289, +15.4983] | +13.7868 [+7.1037, +20.4700] | -8.5391 [-12.8452, -4.2331] | -25.8610 [-33.1727, -18.5494] | +8.7827 [+3.2351, +14.3304] |
| Warm vs 24 | -15.5461 [-17.5048, -13.5874] | -15.9739 [-21.0800, -10.8679] | -15.1183 [-17.3815, -12.8551] | -32.5656 [-36.2421, -28.8892] | -58.7273 [-64.9707, -52.4838] | -6.4040 [-10.2226, -2.5854] |
| Warm vs 72 | -16.0134 [-18.7311, -13.2956] | -16.9832 [-23.1495, -10.8169] | -15.0435 [-19.2932, -10.7937] | -30.5625 [-35.0386, -26.0864] | -57.7689 [-64.0135, -51.5243] | -3.3561 [-7.3197, +0.6074] |
| L0_MPC_matched minus RL1 | -27.5501 [-29.2241, -25.8761] | -28.1067 [-30.8583, -25.3551] | -26.9935 [-30.7384, -23.2487] | -41.1354 [-45.1514, -37.1194] | -65.3918 [-73.0941, -57.6896] | -16.8790 [-25.1554, -8.6027] |
| L_MPC_matched minus RL1 | -29.6685 [-31.4960, -27.8410] | -30.0793 [-32.1443, -28.0143] | -29.2576 [-34.0355, -24.4798] | -46.8739 [-51.7686, -41.9793] | -73.0736 [-79.4362, -66.7111] | -20.6742 [-30.2087, -11.1397] |
| one_move_MPC minus RL1 | -28.2804 [-29.9172, -26.6435] | -28.8644 [-30.9210, -26.8077] | -27.6964 [-31.7107, -23.6821] | -46.2610 [-51.2314, -41.2905] | -73.0955 [-78.9593, -67.2317] | -19.4264 [-28.8052, -10.0476] |
| BC_MPC_student_L1 minus RL1 | -29.5825 [-31.1873, -27.9777] | -30.1609 [-31.8522, -28.4696] | -29.0042 [-33.0846, -24.9237] | -47.0735 [-51.3625, -42.7844] | -73.5994 [-79.8879, -67.3109] | -20.5475 [-28.9168, -12.1783] |
| own_skip6 minus RL1 | -12.8394 [-16.4219, -9.2570] | -12.5490 [-20.6572, -4.4407] | -13.1299 [-19.6237, -6.6360] | -34.7737 [-38.8880, -30.6594] | -60.5146 [-66.1406, -54.8885] | -9.0328 [-13.6941, -4.3715] |
| L0_MPC_matched minus BC1 | +2.0324 [+1.5661, +2.4988] | +2.0542 [+0.8608, +3.2476] | +2.0106 [+1.3694, +2.6518] | +5.9380 [+4.4442, +7.4319] | +8.2075 [+4.4476, +11.9675] | +3.6685 [+1.5598, +5.7772] |
| L_MPC_matched minus BC1 | -0.0860 [-0.4550, +0.2831] | +0.0816 [-0.4489, +0.6121] | -0.2535 [-1.0782, +0.5712] | +0.1995 [-0.5538, +0.9528] | +0.5257 [+0.0192, +1.0323] | -0.1267 [-1.8485, +1.5952] |
| one_move_MPC minus BC1 | +1.3022 [+1.0146, +1.5897] | +1.2965 [+0.6731, +1.9199] | +1.3078 [+0.7508, +1.8647] | +0.8125 [-0.1299, +1.7549] | +0.5039 [-0.5550, +1.5628] | +1.1211 [-0.2153, +2.4575] |
| own_skip6 minus BC1 | +16.7431 [+12.9930, +20.4932] | +17.6119 [+9.1538, +26.0701] | +15.8743 [+9.3752, +22.3733] | +12.2998 [+7.4281, +17.1714] | +13.0848 [+9.2406, +16.9290] | +11.5147 [+3.3786, +19.6509] |
| L0_MPC_matched minus ArchB1 | -0.6408 [-1.5508, +0.2693] | -0.7195 [-1.6495, +0.2106] | -0.5620 [-3.0306, +1.9066] | +7.6615 [+3.9856, +11.3374] | +9.5162 [+5.0994, +13.9331] | +5.8067 [-0.0945, +11.7079] |
| L_MPC_matched minus ArchB1 | -2.7591 [-3.9301, -1.5882] | -2.6921 [-3.7818, -1.6024] | -2.8262 [-6.0468, +0.3945] | +1.9230 [-1.8146, +5.6606] | +1.8344 [-2.5256, +6.1945] | +2.0115 [-3.0141, +7.0371] |
| one_move_MPC minus ArchB1 | -1.3710 [-2.4823, -0.2598] | -1.4771 [-2.5253, -0.4290] | -1.2649 [-4.3085, +1.7787] | +2.5359 [-0.9767, +6.0486] | +1.8126 [-1.6741, +5.2992] | +3.2593 [-1.5635, +8.0821] |
| BC_MPC_student_L1 minus ArchB1 | -2.6732 [-3.7903, -1.5560] | -2.7737 [-4.2091, -1.3382] | -2.5727 [-5.4745, +0.3292] | +1.7234 [-1.6326, +5.0795] | +1.3087 [-2.9259, +5.5432] | +2.1382 [-2.0319, +6.3083] |
| own_skip6 minus ArchB1 | +14.0699 [+10.0828, +18.0571] | +14.8383 [+5.5219, +24.1547] | +13.3016 [+6.6988, +19.9044] | +14.0232 [+7.8694, +20.1770] | +14.3935 [+9.7030, +19.0840] | +13.6529 [+4.6714, +22.6345] |
| Restricted MPC minus RL0 | -20.1729 [-22.0061, -18.3398] | -19.6780 [-22.0672, -17.2888] | -20.6679 [-25.2551, -16.0808] | -28.1522 [-32.8595, -23.4449] | -31.8854 [-36.1710, -27.5997] | -24.4191 [-34.2362, -14.6020] |
| Restricted MPC minus BC0 | +0.0632 [-0.1468, +0.2732] | +0.1853 [-0.1354, +0.5060] | -0.0589 [-0.4704, +0.3525] | +0.6414 [-0.5274, +1.8102] | +0.3242 [-0.7886, +1.4370] | +0.9586 [-1.3840, +3.3012] |
| Restricted MPC minus ArchB0 | -1.2783 [-2.0147, -0.5418] | -1.3763 [-2.7717, +0.0191] | -1.1802 [-2.7840, +0.4236] | +4.8138 [+0.7880, +8.8396] | +6.8971 [+0.4979, +13.2963] | +2.7305 [-1.8553, +7.3163] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | -12.4195 [-13.9229, -10.9161] | -13.0292 [-15.8381, -10.2203] | -11.8098 [-14.7602, -8.8593] | -22.6820 [-26.5102, -18.8537] | -45.2876 [-52.7851, -37.7901] | -0.0763 [-3.5781, +3.4255] |
| Retention margin | -9.0719 [-10.9251, -7.2186] | -10.0068 [-12.8911, -7.1226] | -8.1369 [-11.9852, -4.2886] | -17.5740 [-21.9173, -13.2307] | -39.6519 [-48.6167, -30.6871] | +4.5039 [-0.5132, +9.5210] |
| BC live W + V | +1.4103 [+0.8182, +2.0025] | +1.1991 [+0.5186, +1.8796] | +1.6216 [+0.1385, +3.1047] | +2.7674 [+1.6021, +3.9327] | +4.6235 [+2.5589, +6.6881] | +0.9113 [+0.2466, +1.5759] |
| BC retention margin | +0.2745 [-0.0305, +0.5796] | +0.2908 [-0.5017, +1.0833] | +0.2583 [-0.1377, +0.6542] | +0.7058 [-0.6327, +2.0443] | +1.7379 [+0.9338, +2.5420] | -0.3263 [-2.9600, +2.3075] |
| ArchB live W + V | -2.9014 [-3.4680, -2.3347] | -2.9430 [-4.5090, -1.3770] | -2.8598 [-3.3599, -2.3596] | -0.0822 [-1.7254, +1.5610] | +1.9731 [+0.1500, +3.7962] | -2.1375 [-3.8121, -0.4629] |
| ArchB retention margin | -1.0572 [-2.1294, +0.0150] | -0.9213 [-3.0360, +1.1934] | -1.1931 [-3.4560, +1.0697] | -1.7431 [-4.7602, +1.2739] | -3.5263 [-7.6276, +0.5750] | +0.0401 [-3.0059, +3.0861] |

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
| RL0_hybrid | 793.67046 | 797.60413 | 741.88630 |
| RL1_hybrid | 802.09920 | 803.92973 | 754.86952 |
| RL1_hybrid_plain | 792.69223 | 793.78541 | 729.29863 |
| RL_drop_L0 | 797.57886 | 799.68982 | 736.79193 |
| RL_drop_L1 | 796.80993 | 799.57580 | 734.06829 |
| RL1_scratch72 | 785.11597 | 788.88625 | 724.30703 |
| RL1_online24 | 786.12526 | 788.81140 | 722.30391 |
| RL1_offline_only | 813.16277 | 817.71658 | 746.33039 |
| BC_MPC_student_L1 | 771.93830 | 774.92557 | 707.79607 |
| BC_MPC_student_L0 | 773.80721 | 776.99513 | 713.09270 |
| ArchB_L0 | 775.36881 | 778.11642 | 708.92030 |
| ArchB_L1 | 774.71197 | 777.49825 | 706.07263 |
| ArchB_plain | 776.50043 | 780.14056 | 708.12915 |
| ArchB_drop_L0 | 775.79827 | 778.90688 | 707.83107 |
| ArchB_drop_L1 | 774.50139 | 777.87057 | 706.45478 |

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
| RL0_hybrid | 795.6373 [791.7439, 799.5307] | 196.9534 | 401.7305 | 598.6839 | 830.1099 | 18.6641 | 26.8906 | 100.0000% | 98.7430% | 24.8519 |
| RL1_hybrid | 803.0145 [799.7010, 806.3279] | 191.9111 | 419.1923 | 611.1034 | 845.4517 | 17.8438 | 34.1875 | 100.0000% | 98.7423% | 25.7635 |
| RL1_hybrid_plain | 793.2388 [788.6548, 797.8228] | 187.2492 | 418.7404 | 605.9896 | 846.0962 | 7.8984 | 31.6562 | 100.0000% | 98.7506% | 25.7793 |
| RL_drop_L0 | 798.6343 [794.4699, 802.7988] | 189.9635 | 418.7073 | 608.6708 | 834.6577 | 11.8516 | 31.6562 | 100.0000% | 98.7430% | 25.4900 |
| RL_drop_L1 | 798.1929 [793.9353, 802.4504] | 189.5361 | 419.1208 | 608.6568 | 834.1814 | 10.7969 | 31.0469 | 100.0000% | 98.7441% | 25.5239 |
| RL1_scratch72 | 787.0011 [782.5996, 791.4026] | 193.5161 | 399.9689 | 593.4850 | 825.3875 | 8.1016 | 22.3984 | 100.0000% | 98.7433% | 24.8844 |
| RL1_online24 | 787.4683 [784.0102, 790.9265] | 191.9006 | 403.6671 | 595.5677 | 845.6170 | 7.8594 | 42.3594 | 100.0000% | 98.7390% | 25.1482 |
| RL1_offline_only | 815.4397 [812.0665, 818.8129] | 194.2470 | 426.9456 | 621.1927 | 861.1892 | 12.5938 | 34.2656 | 100.0000% | 98.7448% | 26.3345 |
| BC_MPC_student_L1 | 773.4319 [770.3561, 776.5078] | 189.0541 | 395.3237 | 584.3778 | 813.6606 | 7.0859 | 21.8359 | 100.0000% | 98.7437% | 24.6440 |
| BC_MPC_student_L0 | 775.4012 [772.1471, 778.6552] | 189.6130 | 396.1751 | 585.7881 | 813.6640 | 9.3594 | 22.3984 | 100.0000% | 98.7437% | 24.6558 |
| ArchB_L0 | 776.7426 [773.5016, 779.9836] | 188.6650 | 399.4127 | 588.0776 | 825.2914 | 4.6562 | 27.5938 | 100.0000% | 98.7423% | 24.9857 |
| ArchB_L1 | 776.1051 [773.1962, 779.0140] | 185.1261 | 405.8529 | 590.9790 | 825.6913 | 3.6406 | 22.5859 | 100.0000% | 98.7480% | 25.2670 |
| ArchB_plain | 778.3205 [775.2694, 781.3716] | 188.7601 | 400.8003 | 589.5604 | 828.3557 | 4.6016 | 30.8125 | 100.0000% | 98.7430% | 24.9431 |
| ArchB_drop_L0 | 777.3526 [773.8477, 780.8574] | 187.3554 | 402.6419 | 589.9972 | 821.5051 | 3.5781 | 24.6719 | 100.0000% | 98.7441% | 25.1221 |
| ArchB_drop_L1 | 776.1860 [773.0491, 779.3229] | 187.0587 | 402.0686 | 589.1273 | 822.3292 | 3.3906 | 24.5781 | 100.0000% | 98.7459% | 25.1255 |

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
| RL0_hybrid | 652.8977 [645.1786, 660.6168] | 147.9228 | 357.0522 | 504.9750 | 673.6383 | 144.0000 | 172.0000 | 100.0000% | 99.4167% | 32.5191 |
| RL1_hybrid | 686.4042 [682.4660, 690.3425] | 136.1416 | 414.1209 | 550.2626 | 745.0710 | 144.2500 | 240.2500 | 100.0000% | 99.4167% | 36.2871 |
| RL1_hybrid_plain | 638.0792 [633.2275, 642.9310] | 127.7724 | 382.5345 | 510.3068 | 698.5002 | 62.3750 | 207.8750 | 100.0000% | 99.4167% | 34.3086 |
| RL_drop_L0 | 648.5737 [641.3260, 655.8215] | 133.4111 | 381.7515 | 515.1626 | 708.9880 | 87.7500 | 212.3750 | 100.0000% | 99.4167% | 34.1711 |
| RL_drop_L1 | 644.7708 [640.2599, 649.2817] | 131.7882 | 381.1943 | 512.9826 | 703.7381 | 81.2500 | 206.8750 | 100.0000% | 99.4167% | 34.1561 |
| RL1_scratch72 | 628.6354 [623.9560, 633.3147] | 137.3928 | 353.8498 | 491.2426 | 669.3870 | 54.1250 | 149.8750 | 100.0000% | 99.4167% | 32.5810 |
| RL1_online24 | 627.6770 [622.8605, 632.4934] | 134.6544 | 358.3681 | 493.0225 | 700.6714 | 54.0000 | 244.3750 | 100.0000% | 99.4167% | 33.0630 |
| RL1_offline_only | 660.5432 [655.9932, 665.0932] | 136.7307 | 387.0817 | 523.8125 | 722.3553 | 95.7500 | 227.0000 | 100.0000% | 99.4167% | 35.4021 |
| BC_MPC_student_L1 | 612.8048 [609.4837, 616.1260] | 128.5118 | 355.7812 | 484.2930 | 661.4245 | 37.8750 | 149.0000 | 100.0000% | 99.4167% | 32.6349 |
| BC_MPC_student_L0 | 620.6882 [615.6482, 625.7282] | 131.7716 | 357.1449 | 488.9166 | 661.1336 | 64.0000 | 151.8750 | 100.0000% | 99.4167% | 32.6095 |
| ArchB_L0 | 614.1153 [607.6330, 620.5976] | 124.5419 | 365.0315 | 489.5734 | 677.2376 | 29.1250 | 178.1250 | 100.0000% | 99.4167% | 33.7101 |
| ArchB_L1 | 611.4962 [607.3199, 615.6725] | 123.8959 | 363.7045 | 487.6003 | 666.3957 | 19.5000 | 155.6250 | 100.0000% | 99.4167% | 33.3764 |
| ArchB_plain | 612.7709 [608.6134, 616.9285] | 126.2410 | 360.2890 | 486.5300 | 674.2089 | 25.6250 | 192.5000 | 100.0000% | 99.4167% | 33.0446 |
| ArchB_drop_L0 | 612.6145 [606.4260, 618.8030] | 123.8339 | 364.9466 | 488.7805 | 673.8427 | 22.3750 | 168.7500 | 100.0000% | 99.4167% | 33.8144 |
| ArchB_drop_L1 | 611.3296 [605.9094, 616.7498] | 122.7389 | 365.8519 | 488.5907 | 676.4371 | 14.0000 | 168.8750 | 100.0000% | 99.4167% | 33.9344 |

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
| RL0_hybrid | 830.8749 [822.6961, 839.0536] | 235.6351 | 359.6047 | 595.2398 | 860.5830 | 38.0000 | 27.7500 | 100.0000% | 98.8542% | 19.8490 |
| RL1_hybrid | 823.3348 [813.6122, 833.0574] | 228.0188 | 367.2973 | 595.3161 | 850.8154 | 26.7500 | 16.7500 | 100.0000% | 98.8628% | 20.1415 |
| RL1_hybrid_plain | 820.5180 [807.3000, 833.7361] | 226.3195 | 367.8791 | 594.1986 | 856.3730 | 28.0000 | 27.5000 | 100.0000% | 98.8628% | 20.2823 |
| RL_drop_L0 | 825.0102 [816.5264, 833.4939] | 225.7526 | 373.5049 | 599.2576 | 856.2405 | 26.2500 | 22.1250 | 100.0000% | 98.8542% | 20.3185 |
| RL_drop_L1 | 823.3658 [814.0767, 832.6548] | 224.0762 | 375.2134 | 599.2896 | 857.0591 | 22.2500 | 22.2500 | 100.0000% | 98.8628% | 20.4187 |
| RL1_scratch72 | 819.9787 [810.8858, 829.0716] | 233.0447 | 353.8893 | 586.9340 | 840.9074 | 29.0000 | 16.0000 | 100.0000% | 98.8628% | 19.6827 |
| RL1_online24 | 816.9309 [808.4126, 825.4491] | 229.6221 | 357.6867 | 587.3088 | 865.2845 | 25.3750 | 41.8750 | 100.0000% | 98.8368% | 19.9486 |
| RL1_offline_only | 832.1176 [822.4705, 841.7646] | 227.4722 | 377.1732 | 604.6454 | 867.4345 | 31.2500 | 22.0000 | 100.0000% | 98.8542% | 20.7636 |
| BC_MPC_student_L1 | 802.7873 [790.3848, 815.1898] | 222.4127 | 357.9619 | 580.3746 | 828.8583 | 22.0000 | 14.5000 | 100.0000% | 98.8455% | 19.7824 |
| BC_MPC_student_L0 | 805.4972 [791.6794, 819.3150] | 224.2113 | 357.0745 | 581.2859 | 827.6155 | 27.7500 | 15.7500 | 100.0000% | 98.8455% | 19.6543 |
| ArchB_L0 | 803.7253 [792.2050, 815.2457] | 218.6329 | 366.4596 | 585.0924 | 846.6604 | 17.1250 | 26.5000 | 100.0000% | 98.8628% | 20.2943 |
| ArchB_L1 | 800.6491 [790.8865, 810.4117] | 213.4191 | 373.8108 | 587.2299 | 849.6405 | 9.6250 | 12.5000 | 100.0000% | 98.8802% | 20.7467 |
| ArchB_plain | 803.4874 [793.9463, 813.0284] | 215.6007 | 372.2861 | 587.8867 | 860.3531 | 12.0000 | 30.6250 | 100.0000% | 98.8542% | 20.5324 |
| ArchB_drop_L0 | 803.0477 [791.3843, 814.7110] | 215.0680 | 372.9116 | 587.9796 | 837.3418 | 11.5000 | 14.6250 | 100.0000% | 98.8628% | 20.4622 |
| ArchB_drop_L1 | 801.5799 [791.4530, 811.7068] | 213.3994 | 374.7811 | 588.1805 | 839.9650 | 10.2500 | 13.6250 | 100.0000% | 98.8628% | 20.6092 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | -13.5565 [-18.0240, -9.0890] | +5.0859 [+3.4959, +6.6758] | +3.0611 [+0.4613, +5.6608] | +2.0370 [-1.0405, +5.1145] | +0.8113 [-0.3258, +1.9485] | 763.12392 | 716.29161 | 714.00119 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | -32.9436 [-42.8298, -23.0573] | +8.3519 [+5.6966, +11.0071] | +3.6184 [+0.8386, +6.3982] | +3.0581 [-1.2601, +7.3763] | +1.2406 [-0.0241, +2.5053] | 694.93000 | 620.21883 | 619.72680 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +5.8305 [-1.8897, +13.5507] | +1.8199 [-0.9332, +4.5731] | +2.5037 [-0.8812, +5.8886] | +1.0160 [-2.1563, +4.1882] | +0.3821 [-1.3724, +2.1366] | 831.31784 | 812.36439 | 808.27559 |
| launch | +8.4014 [+5.8533, +10.9494] | -12.5140 [-15.4703, -9.5577] | +8.0991 [+5.4699, +10.7283] | +2.2796 [+0.1376, +4.4216] | +4.8228 [-0.4313, +10.0769] | +1.5942 [+0.0411, +3.1474] | 755.16798 | 705.25138 | 706.87818 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | -31.0029 [-38.8476, -23.1582] | +10.7445 [+7.0094, +14.4796] | +3.4634 [+1.3902, +5.5366] | +9.2351 [+2.0120, +16.4583] | +1.4536 [+0.3814, +2.5257] | 684.65477 | 610.50895 | 611.12687 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +5.9749 [+2.1775, +9.7724] | +5.4536 [+1.6884, +9.2189] | +1.0958 [-1.7196, +3.9113] | +0.4105 [-5.9860, +6.8071] | +1.7349 [-0.8648, +4.3345] | 825.68118 | 799.99382 | 802.62949 |
| fixed | +0.0000 [+0.0000, +0.0000] | +15.4380 [+11.2351, +19.6409] | -3.5089 [-7.2612, +0.2434] | -5.0893 [-7.1814, -2.9973] | +6.1038 [+3.6356, +8.5721] | -0.3421 [-1.6245, +0.9404] | 833.68987 | 812.79055 | 816.83394 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | +13.3039 [+11.1573, +15.4505] | -5.6080 [-9.4987, -1.7172] | -3.0011 [-5.2323, -0.7699] | +9.1040 [+6.3710, +11.8371] | -0.6542 [-1.5844, +0.2760] | 716.81613 | 691.28820 | 692.24789 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +17.5721 [+10.6102, +24.5341] | -1.4098 [-5.2308, +2.4113] | -7.1776 [-10.6005, -3.7547] | +3.1036 [+0.7742, +5.4331] | -0.0299 [-2.1672, +2.1074] | 950.56361 | 934.29290 | 941.41999 |
| split | +0.0000 [+0.0000, +0.0000] | +15.4698 [+11.2622, +19.6774] | -3.5089 [-7.2612, +0.2434] | -5.0893 [-7.1814, -2.9973] | +6.1785 [+3.6711, +8.6859] | -0.3421 [-1.6245, +0.9404] | 833.69835 | 812.79055 | 816.83394 |
| split H360 | +0.0000 [+0.0000, +0.0000] | +13.3675 [+11.2179, +15.5171] | -5.6080 [-9.4987, -1.7172] | -3.0011 [-5.2323, -0.7699] | +9.2239 [+6.4014, +12.0463] | -0.6542 [-1.5844, +0.2760] | 716.83309 | 691.28820 | 692.24789 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +17.5721 [+10.6102, +24.5341] | -1.4098 [-5.2308, +2.4113] | -7.1776 [-10.6005, -3.7547] | +3.1331 [+0.8233, +5.4430] | -0.0299 [-2.1672, +2.1074] | 950.56361 | 934.29290 | 941.41999 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 754.86952 | 755.23456 | +0.3650 [-3.6574, +4.3875] | -13.3483 [-15.9220, -10.7746] |
| BC_MPC_student_L1 | 707.79607 | 714.83134 | +7.0353 [+4.4676, +9.6029] | -1.7386 [-3.6840, +0.2067] |
| ArchB_L1 | 706.07263 | 711.71141 | +5.6388 [+3.5153, +7.7623] | -2.7911 [-4.9130, -0.6692] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid had no positive gain to remove (-12.98322 to -13.34826 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+5.29663 to -1.73864 s/pax).

ArchB_L1 lost its positive gain after shuffling (+2.84767 to -2.79111 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 15.56055 | 12.02752 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 73.53477 | 84.54536 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 13.06322 | 14.65972 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 54.70910 | 53.41651 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 24.89121 | 12.76623 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 73.59938 | 83.64651 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 14.80658 | 15.77431 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 48.30109 | 53.76516 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 20.79514 | 18.28993 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 16.13861 | 23.05530 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 14.61144 | 23.66970 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 24.93685 | 25.83073 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 24.19412 | 17.94488 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 20.67422 | 22.79905 | 0.00000 | -0.00868 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 13.72580 | 24.12240 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 24.70703 | 26.70703 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | -0.03320 | -1.04592 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.33758 | -0.55687 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | -0.27441 | -0.60304 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.52883 | 0.27135 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 0.70234 | -1.50365 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | -0.50391 | -0.20469 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | -0.02096 | -0.81267 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.08578 | 0.43224 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | -0.19423 | -0.82335 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 1.0) | -0.09850 | 1.50694 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.58539 | -0.41753 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.08216 | 0.71701 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -1.00543 | -0.97078 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 1.0) | 0.12669 | 0.84201 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.34679 | -0.44936 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.66185 | 0.59262 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 1.17598 | 10.07231 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 0.27914 | 5.23599 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 2.96966 | 10.35399 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 0.88922 | 3.48021 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 0.82956 | 10.32795 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | -1.30867 | 4.97125 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 5.78210 | 10.75503 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 2.92043 | 3.15958 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 4.24034 | 24.05136 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 3.92201 | 22.46632 | 0.00000 | -0.02604 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 4.29590 | 14.41146 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 7.82689 | 9.30382 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 1.97776 | 23.32639 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | -2.01152 | 21.62422 | 0.00000 | -0.02604 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 5.78049 | 14.15234 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 8.13014 | 9.16111 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -2.07603 s/pax with SD 10.71094. It was negative on 50.191% of decisions. The 12,634 reference actions had a mean residual of **-2.1105355289669103 s/pax** and the remaining actions -2.02689 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -15.590541 s/pax on reference actions. The measured expectile minus mean was -13.480005 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 5.822% | -24.24075 | 128 | 45 | 74 | 48 | 92.969% | 62.042% | 2.706615 | 0.601042 |
| ArchB_L1 | 16 | 1.204% | -3.46682 | 128 | 39 | 82 | 31 | 94.531% | 66.979% | 0.739840 | 0.164544 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 119 | 63.586% | 2.791320 |
| ArchB_L1 | 128 | 121 | 69.508% | 0.685602 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 12.14 |
| ArchB_L1 | 8 | 8 | 256 | 14.17 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.827686 | 0.423227 | 1.043537 | 1.256806 | 1.863172 | 0 |
| one_move_MPC | 0.417858 | 0.272134 | 0.364454 | 0.484037 | 2.396223 | 0 |
| BC_MPC_student_L0 | 2.515102 | 0.473770 | 0.612784 | 0.825673 | 1.980854 | 0 |
| BC_MPC_student_L1 | 0.723945 | 0.442224 | 0.556875 | 0.723372 | 0.889938 | 0 |
| RL1_hybrid | 0.662353 | 0.435611 | 0.557359 | 0.709220 | 1.331423 | 0 |
| ArchB_L1 | 0.604099 | 0.429053 | 0.542908 | 0.615361 | 0.891993 | 0 |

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

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 13.84 s.

The 4,864 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

## Training seed 43

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | FAIL | A, B -3.176702, -4.982805 |
| RL | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw -17.540212 / -25.204500 / -9.875924, anchored -36.336540 / -44.558289 / -28.114792 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 -12.352799 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -31.502977 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -31.305118 |
| RL | Engineering margin | FAIL | RL1 loss +31.502977, p99 0.720967 vs 1.080633 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +31.305118 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.043403 pp vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 46.116484 s/pax vs one_move_MPC at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 54.865017 s/pax vs L0_MPC_matched at (600, 'sigma_75', 2.0, 1.0), limit 5 |
| RL | Start value | PASS | MAPE 2.2159% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 42.6238%, 112/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.586993, +2.227956 |
| BC | Numerical 80% retention | PASS | Margins in s/pax (pooled / H360 / H600), raw +1.153460 / +2.109797 / +0.197122, anchored +1.139026 / +1.468625 / +0.197122 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -1.423216 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.197859 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.190252 |
| BC | Engineering margin | PASS | BC1 loss +0.197859, p99 0.743055 vs 1.080633 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.190252 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.008681 pp vs own_skip6 at (600, 'sigma_75', 0.5, 1.0), limit 0.1 |
| BC | Core harm | PASS | 1.404753 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 1.504688 s/pax vs L0_MPC_matched at (600, 'sigma_75', 0.5, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | FAIL | A, B -0.241742, +0.980294 |
| ArchB | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw -6.840701 / -8.681844 / -4.999557, anchored -6.840701 / -8.681844 / -4.999557 |
| ArchB | Day-shuffle falsification | FAIL | Restricted minus shuffled ArchB1 -4.829544 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -5.734076 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -5.536217 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +5.734076, p99 0.744378 vs 1.080633 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +5.536217 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.028935 pp vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 9.769271 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| ArchB | Background harm | FAIL | 36.012153 s/pax vs BC_MPC_student_L1 at (600, 'sigma_75', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 2.2504% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 62.3860%, 117/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Each retention cell shows raw / anchored retention relative to the matched MPC live gain. The anchor uses the lower of the two restricted mean costs (learned and matched MPC) in that stratum. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | -225.659% / -553.207% | -248.107% / -500.050% | -180.223% / -660.802% | +25.30485 | -2.01091 | +35.52479 | +31.50298 |
| BC | 100.100% / 99.849% | 107.465% / 99.118% | 85.194% / 85.194% | -0.01304 | +0.12128 | -0.04470 | +0.19786 |
| ArchB | -39.207% / -39.207% | -33.018% / -33.018% | -51.734% / -51.734% | +3.98498 | -0.57303 | +6.88014 | +5.73408 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The gate subtracts 80% of matched MPC live gain from each of the raw and anchored gains. The paired differences table reports raw margins. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 472.08 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 841.12079 | 10.0016 | 12634 | -0.1071863672428434 | -27.93620753546598 | 10000 | 188.99 |
| RL0_hybrid | 0.05 | 830.68403 | 9.4264 | 12634 | -1.8955124646044659 | -8.966289834712532 | 10000 | 184.99 |
| RL1_hybrid | 0.01 | 823.58568 | 9.7025 | 12634 | -0.8730901246061404 | -18.31317915607744 | 10000 | 197.97 |
| RL1_hybrid | 0.05 | 820.89068 | 10.4176 | 12634 | -0.2569335314432959 | -23.007862015593208 | 10000 | 190.27 |
| RL1_hybrid_plain | 0.01 | 826.07561 | 11.1687 | 12634 | -0.6320945810748859 | -26.297443023554706 | 10000 | 169.97 |
| RL1_hybrid_plain | 0.05 | 843.62863 | 12.2382 | 12634 | -3.1093617157663678 | -11.891343921453048 | 10000 | 173.56 |
| RL_drop | 0.01 | 832.59214 | 10.1344 | 12634 | -1.7518896771239187 | -16.888563096418686 | 10000 | 176.86 |
| RL_drop | 0.05 | 832.69249 | 10.9509 | 12634 | -3.118766028349537 | -10.77477397231136 | 10000 | 183.20 |
| BC_MPC_student_L1 | BC | 782.59490 | — | — | — | — | 10000 | 169.51 |
| BC_MPC_student_L0 | BC | 784.45391 | — | — | — | — | 10000 | 167.89 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 830.68403 | 1 | 809.47736 | 24 | 10752 | 61 | 664 | -0.36045448270924807 | -0.36045448270924807 | 900 | 76.74 |
| RL1_hybrid | 0.05 | 820.89068 | 5 | 814.71651 | 24 | 10752 | 61 | 4388 | 1.3527493509430861 | -15.131993654327857 | 900 | 78.27 |
| RL1_hybrid_plain | 0.01 | 826.07561 | 1 | 813.04121 | 24 | 10752 | 61 | 911 | 0.2816016581307826 | 0.2816016581307826 | 900 | 76.58 |
| RL_drop | 0.01 | 832.59214 | 1 | 801.36086 | 24 | 10752 | 61 | 718 | -0.4683607473874971 | -0.4683607473874971 | 900 | 97.96 |
| RL1_scratch72 | none | 800.87422 | 7 | 800.76335 | 72 | 32256 | 61 | 8895 | 1.683789481295497 | -75.85182730108751 | 2700 | 298.38 |
| RL1_online24 | none | 800.87422 | 4 | 797.49852 | 24 | 10752 | 61 | 5017 | 2.6638974165645437 | -58.99941143855267 | 900 | 94.22 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 782.87704 | 782.87355 | 783.37083 | **782.59490** | 783.06499 | 8000 |
| BC_MPC_student_L0 | 784.46823 | 785.35035 | 784.66753 | 784.77554 | **784.45391** | 10000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.065952 | 97.433% | 18462 | 840 | 464 | 313 | 732 | 693 |
| BC_MPC_student_L0 | 0.052687 | 97.986% | 18386 | 781 | 494 | 253 | 604 | 986 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.33338 | 792.26054 | 790.96329 | 1000 | — | 183.96 | 25.26 | 16.05 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2794 | 1.2305093 | 0.0 | 788.18395 | 788.50112 | 787.95845 | 3000 | — | 227.29 | 17.02 | 12.06 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2752 | 1.2010365 | 0.0 | 789.68274 | 787.56313 | 787.30223 | 3000 | yes | 228.76 | 15.76 | 12.49 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 789.78622 | 790.34872 | 791.75514 | 1000 | — | 183.86 | 24.80 | 16.92 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2801 | 1.2378395 | 0.0 | 789.55858 | 786.20266 | 789.64313 | 2000 | yes | 235.61 | 16.81 | 12.74 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2734 | 1.2147309 | 0.0 | 788.29997 | 788.39303 | 788.92464 | 1000 | — | 238.80 | 14.55 | 11.13 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 787.98949 | 791.47786 | 791.80609 | 1000 | — | 180.36 | 22.00 | 18.33 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2800 | 1.2512163 | 0.0 | 786.90147 | 789.27020 | 790.74893 | 1000 | yes | 233.48 | 16.54 | 12.11 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2731 | 1.2370639 | 0.0 | 786.98493 | 788.22185 | 787.85398 | 1000 | — | 233.59 | 16.17 | 11.88 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 794.37562 | 794.10859 | 792.27719 | 3000 | — | 180.69 | 23.79 | 30.49 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2780 | 1.2662799 | 0.0 | 785.99149 | 788.17202 | 790.18119 | 1000 | yes | 227.47 | 15.97 | 25.09 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2748 | 1.1997442 | 0.0 | 786.36935 | 786.72535 | 787.53669 | 1000 | — | 232.18 | 13.89 | 20.12 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,350 | 232,529,248 | 2,615,377 | 2,564.85 | 72 | 6,521,566 | 72,576 | 9,000 | 738.70 |
| ArchB_L1 | 24 | 1,536 | 8,339 | 232,381,939 | 2,612,229 | 2,559.51 | 72 | 6,537,224 | 72,576 | 9,000 | 755.26 |
| ArchB_plain | 24 | 1,536 | 8,335 | 232,074,757 | 2,610,099 | 2,560.52 | 72 | 6,544,443 | 72,576 | 9,000 | 744.51 |
| ArchB_drop | 24 | 1,536 | 8,332 | 233,739,094 | 2,611,978 | 2,558.98 | 144 | 13,145,786 | 145,152 | 9,000 | 769.74 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 52 | 16.750 | 8.354 |
| 1 | 192 | 0 | 0 | 13.771 | 13.771 |
| 2 | 192 | 0 | 0 | 12.703 | 12.703 |
| 3 | 192 | 0 | 0 | 9.677 | 9.677 |
| 4 | 192 | 4 | 0 | 12.396 | 12.396 |
| 5 | 192 | 12 | 0 | 13.672 | 13.672 |
| 6 | 192 | 47 | 4 | 11.464 | 10.995 |
| 7 | 192 | 115 | 16 | 11.651 | 11.021 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | 9bdcccfcc5e3f8e684fd6a0a4e039fc0b219999d5ec5f68d385ec0543f335c71 |
| RL1_hybrid | c836f2cbd90593c7de3c83f0f663c8ebc80e38936e4cf658b4ebd51d24e5124b |
| RL1_hybrid_plain | 23fc819a4825896fbe13468287d19853f39dace753476d23df68732f5b4069e9 |
| RL_drop | 0902cb5577043707ef336d6f29db43752067826b1d71dd967420a195fe7f5d15 |
| RL1_scratch72 | 873581aa0c355567ff7cf8f3b3baa20ab0674baa71dccdeab0f132dc8e36def4 |
| RL1_online24 | 0854dd5a4b9b2f463fb07fed1bd592ff1716e33123b2244bea0783872c10a7f5 |
| RL1_offline_only | 9819dd09a813a3b30bcff0cfd56bfd08d6bd319762b84cff2000bd89efc0b644 |
| BC_MPC_student_L1 | 34999166e6bea690cb63a0e23fedaa7fb83e36fc768feb61dfaa4e1c3221f566 |
| BC_MPC_student_L0 | 1b360f0c6e1a15e42ee70ab1c039612d08cb43f6e255fe070f1c8a8685e75c83 |
| ArchB_L0 | 542a0dd9c6464c285e7ef6f60261cfecf034efc8ee10a7a7705cd6db390592d4 |
| ArchB_L1 | ff43aa058945f675d6326ab21efca8abb3699664293631ab69d73b89e3a0f0cc |
| ArchB_plain | e1845bd38a74beda468bb9f0b0a9503540457a35bf1ce3234b838b31fa487c76 |
| ArchB_drop | dcf7168e62706137f1c1f7e76f33b3b1750c02ef3a18ebf528ed48dad2e46144 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | -4.0798 [-6.0468, -2.1127] | -3.1767 [-4.1871, -2.1663] | -4.9828 [-10.0993, +0.1337] | -12.9494 [-17.2053, -8.6936] | -19.0591 [-24.5256, -13.5925] | -6.8398 [-13.7820, +0.1024] |
| BC live | +1.9075 [+1.2708, +2.5442] | +1.5870 [+0.4697, +2.7043] | +2.2280 [+1.0095, +3.4464] | +5.7443 [+3.7439, +7.7446] | +8.2552 [+4.7463, +11.7642] | +3.2333 [+1.1399, +5.3266] |
| ArchB live | +0.3693 [-0.6484, +1.3869] | -0.2417 [-1.9037, +1.4203] | +0.9803 [-0.8828, +2.8434] | -2.2499 [-3.9098, -0.5900] | -2.5364 [-6.2758, +1.2030] | -1.9634 [-5.4074, +1.4805] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | -2.3512 [-3.9205, -0.7820] | -1.3348 [-1.7477, -0.9219] | -3.3677 [-7.0648, +0.3295] | -0.4229 [-3.7281, +2.8824] | +1.7419 [-1.8885, +5.3724] | -2.5876 [-7.6730, +2.4977] |
| ArchB dropout live | +0.5399 [-0.0830, +1.1628] | +0.7437 [-0.2466, +1.7340] | +0.3361 [-1.0847, +1.7569] | +1.3372 [-0.6785, +3.3530] | +1.6580 [-1.8352, +5.1512] | +1.0164 [-1.0272, +3.0600] |
| ArchB prior gain | -2.2413 [-2.9472, -1.5353] | -2.2668 [-4.0553, -0.4782] | -2.2158 [-3.2206, -1.2111] | -3.8842 [-5.5630, -2.2053] | -3.2023 [-6.6157, +0.2112] | -4.5661 [-7.6794, -1.4528] |
| Prior gain | -6.7046 [-9.4835, -3.9257] | -5.4863 [-8.7208, -2.2519] | -7.9229 [-14.6156, -1.2303] | -21.3293 [-26.4430, -16.2156] | -21.4691 [-25.1637, -17.7746] | -21.1895 [-33.0955, -9.2836] |
| Online gain | +6.8030 [+3.7407, +9.8652] | +6.8976 [+0.9285, +12.8667] | +6.7084 [+0.1073, +13.3095] | -4.9825 [-10.1719, +0.2069] | -2.5413 [-7.7517, +2.6691] | -7.4236 [-14.5601, -0.2872] |
| Warm vs 24 | -17.6007 [-20.2345, -14.9670] | -17.6465 [-22.0323, -13.2608] | -17.5549 [-23.8307, -11.2791] | -16.7909 [-20.2863, -13.2955] | -26.9555 [-32.2202, -21.6909] | -6.6263 [-14.4128, +1.1602] |
| Warm vs 72 | -14.2278 [-18.1621, -10.2935] | -14.4521 [-22.9950, -5.9092] | -14.0036 [-21.5876, -6.4195] | -14.1786 [-20.2181, -8.1391] | -21.6935 [-25.7206, -17.6664] | -6.6637 [-16.6453, +3.3179] |
| L0_MPC_matched minus RL1 | -29.3846 [-31.7635, -27.0057] | -28.6055 [-33.0185, -24.1925] | -30.1637 [-35.0896, -25.2378] | -31.7457 [-36.2803, -27.2112] | -38.4129 [-42.5128, -34.3129] | -25.0786 [-36.2147, -13.9426] |
| L_MPC_matched minus RL1 | -31.5030 [-34.1155, -28.8904] | -30.5781 [-35.0764, -26.0799] | -32.4278 [-38.0567, -26.7989] | -37.4842 [-43.5016, -31.4668] | -46.0946 [-50.4727, -41.7166] | -28.8738 [-41.2353, -16.5124] |
| one_move_MPC minus RL1 | -30.1149 [-32.5589, -27.6708] | -29.3632 [-34.0488, -24.6775] | -30.8666 [-35.8386, -25.8945] | -36.8713 [-42.6477, -31.0948] | -46.1165 [-49.9801, -42.2529] | -27.6260 [-39.1350, -16.1171] |
| BC_MPC_student_L1 minus RL1 | -31.3051 [-33.9087, -28.7015] | -30.3006 [-34.4188, -26.1823] | -32.3097 [-38.0997, -26.5196] | -37.4756 [-43.4193, -31.5318] | -46.0269 [-50.3564, -41.6975] | -28.9242 [-41.4973, -16.3511] |
| own_skip6 minus RL1 | -14.6739 [-17.7330, -11.6149] | -13.0478 [-20.3940, -5.7016] | -16.3001 [-18.9983, -13.6018] | -25.3840 [-30.7856, -19.9824] | -33.5356 [-37.5650, -29.5062] | -17.2324 [-25.7409, -8.7239] |
| L0_MPC_matched minus BC1 | +1.9205 [+1.4662, +2.3748] | +1.6950 [+1.1959, +2.1942] | +2.1460 [+1.0725, +3.2195] | +5.7298 [+3.9407, +7.5190] | +7.6141 [+4.0755, +11.1526] | +3.8456 [+0.7079, +6.9833] |
| L_MPC_matched minus BC1 | -0.1979 [-0.5291, +0.1333] | -0.2776 [-0.8261, +0.2710] | -0.1181 [-0.8820, +0.6457] | -0.0087 [-0.9017, +0.8843] | -0.0677 [-0.6319, +0.4965] | +0.0504 [-1.8317, +1.9325] |
| one_move_MPC minus BC1 | +1.1903 [+0.6736, +1.7069] | +0.9374 [+0.1278, +1.7469] | +1.4431 [+0.3618, +2.5244] | +0.6043 [-0.3418, +1.5504] | -0.0896 [-1.5011, +1.3220] | +1.2982 [-1.0216, +3.6179] |
| own_skip6 minus BC1 | +16.6312 [+12.8309, +20.4315] | +17.2528 [+8.8074, +25.6981] | +16.0096 [+9.0707, +22.9485] | +12.0916 [+6.6657, +17.5174] | +12.4913 [+8.7250, +16.2576] | +11.6918 [+2.2383, +21.1453] |
| L0_MPC_matched minus ArchB1 | -3.6157 [-4.4275, -2.8039] | -3.6963 [-4.7511, -2.6415] | -3.5351 [-5.6360, -1.4342] | +2.0020 [-0.3186, +4.3225] | +4.6897 [+0.6706, +8.7089] | -0.6858 [-5.0987, +3.7271] |
| L_MPC_matched minus ArchB1 | -5.7341 [-6.9322, -4.5359] | -5.6690 [-7.4279, -3.9100] | -5.7992 [-8.8012, -2.7972] | -3.7365 [-6.4558, -1.0173] | -2.9921 [-6.9706, +0.9864] | -4.4810 [-8.6962, -0.2658] |
| one_move_MPC minus ArchB1 | -4.3460 [-5.5094, -3.1825] | -4.4540 [-6.3905, -2.5175] | -4.2379 [-6.9970, -1.4789] | -3.1236 [-5.6085, -0.6386] | -3.0139 [-6.3930, +0.3652] | -3.2332 [-7.3384, +0.8720] |
| BC_MPC_student_L1 minus ArchB1 | -5.5362 [-6.5580, -4.5144] | -5.3914 [-6.8727, -3.9100] | -5.6811 [-8.2284, -3.1337] | -3.7279 [-5.7522, -1.7036] | -2.9243 [-6.9079, +1.0592] | -4.5314 [-8.2181, -0.8447] |
| own_skip6 minus ArchB1 | +11.0950 [+7.2325, +14.9574] | +11.8614 [+3.0105, +20.7123] | +10.3286 [+3.7105, +16.9467] | +8.3637 [+2.9234, +13.8041] | +9.5670 [+6.1391, +12.9949] | +7.1604 [-1.1466, +15.4674] |
| Restricted MPC minus RL0 | -25.3049 [-27.7373, -22.8724] | -25.4288 [-28.8838, -21.9738] | -25.1809 [-31.3432, -19.0186] | -18.7963 [-21.2561, -16.3366] | -19.3538 [-26.2119, -12.4956] | -18.2389 [-25.7383, -10.7394] |
| Restricted MPC minus BC0 | +0.0130 [-0.3576, +0.3836] | +0.1081 [-0.8825, +1.0986] | -0.0820 [-0.4265, +0.2626] | -0.0144 [-0.8572, +0.8283] | -0.6412 [-1.2904, +0.0081] | +0.6123 [-1.0710, +2.2956] |
| Restricted MPC minus ArchB0 | -3.9850 [-4.7999, -3.1701] | -3.4546 [-4.4557, -2.4534] | -4.5154 [-6.1621, -2.8687] | +4.2519 [+1.8000, +6.7037] | +7.2261 [+3.0162, +11.4361] | +1.2776 [-2.5818, +5.1370] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | -1.0921 [-2.6458, +0.4616] | -0.5503 [-2.5809, +1.4803] | -1.6339 [-5.4154, +2.1476] | -5.0976 [-8.0874, -2.1078] | -6.8052 [-10.2974, -3.3130] | -3.3901 [-7.7595, +0.9793] |
| Retention margin | -5.7745 [-8.0333, -3.5156] | -4.7548 [-5.8402, -3.6694] | -6.7941 [-12.7045, -0.8837] | -17.5402 [-22.9562, -12.1242] | -25.2045 [-31.8066, -18.6024] | -9.8759 [-17.3852, -2.3666] |
| BC live W + V | +1.4685 [+0.7982, +2.1389] | +1.2917 [+0.1751, +2.4084] | +1.6453 [+0.1154, +3.1752] | +2.9855 [+1.5553, +4.4157] | +4.8585 [+2.4698, +7.2472] | +1.1126 [-0.0044, +2.2296] |
| BC retention margin | +0.2128 [-0.3082, +0.7337] | +0.0089 [-1.3223, +1.3400] | +0.4167 [-0.0747, +0.9080] | +1.1535 [+0.2206, +2.0863] | +2.1098 [+1.3401, +2.8795] | +0.1971 [-1.3074, +1.7016] |
| ArchB live W + V | -0.0452 [-0.7828, +0.6925] | -0.3759 [-1.8686, +1.1168] | +0.2856 [-0.9921, +1.5632] | -3.6669 [-5.2687, -2.0651] | -2.0037 [-4.3779, +0.3705] | -5.3301 [-8.2628, -2.3973] |
| ArchB retention margin | -1.3254 [-2.3646, -0.2863] | -1.8199 [-3.8877, +0.2480] | -0.8310 [-2.6203, +0.9583] | -6.8407 [-9.0112, -4.6702] | -8.6818 [-12.9791, -4.3846] | -4.9996 [-8.9740, -1.0251] |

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
| RL0_hybrid | 799.42131 | 802.11709 | 732.53042 |
| RL1_hybrid | 802.59801 | 807.09990 | 745.47984 |
| RL1_hybrid_plain | 797.11168 | 799.17696 | 724.15051 |
| RL_drop_L0 | 791.87341 | 792.76544 | 722.79293 |
| RL_drop_L1 | 793.20821 | 796.13311 | 723.21579 |
| RL1_scratch72 | 788.14594 | 793.09634 | 731.30126 |
| RL1_online24 | 784.95147 | 789.54500 | 728.68891 |
| RL1_offline_only | 809.49560 | 813.80827 | 740.49736 |
| BC_MPC_student_L1 | 772.29745 | 774.79022 | 708.00427 |
| BC_MPC_student_L0 | 773.88444 | 777.01818 | 713.74852 |
| ArchB_L0 | 777.44708 | 781.45157 | 709.48222 |
| ArchB_L1 | 777.68883 | 780.47128 | 711.73213 |
| ArchB_plain | 775.42207 | 778.25546 | 707.84796 |
| ArchB_drop_L0 | 776.03072 | 778.81540 | 709.35069 |
| ArchB_drop_L1 | 775.28702 | 778.47934 | 708.01348 |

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
| RL0_hybrid | 800.7692 [796.7821, 804.7563] | 184.0122 | 432.7449 | 616.7570 | 868.9014 | 6.4531 | 36.3125 | 100.0000% | 98.7549% | 26.5592 |
| RL1_hybrid | 804.8490 [800.2326, 809.4653] | 186.9998 | 430.8493 | 617.8491 | 851.2024 | 15.2500 | 31.5156 | 100.0000% | 98.7372% | 26.0892 |
| RL1_hybrid_plain | 798.1443 [793.3885, 802.9001] | 184.8077 | 428.5290 | 613.3367 | 862.6403 | 5.5000 | 40.1172 | 100.0000% | 98.7466% | 26.1786 |
| RL_drop_L0 | 792.3194 [788.4270, 796.2118] | 187.8942 | 416.5310 | 604.4252 | 833.7570 | 7.2500 | 28.3594 | 100.0000% | 98.7477% | 25.4377 |
| RL_drop_L1 | 794.6707 [790.5761, 798.7653] | 189.1912 | 416.2882 | 605.4795 | 828.3869 | 7.6250 | 27.1094 | 100.0000% | 98.7383% | 25.3563 |
| RL1_scratch72 | 790.6211 [785.9181, 795.3241] | 192.5372 | 405.5467 | 598.0839 | 848.2684 | 11.2266 | 27.4531 | 100.0000% | 98.7517% | 25.3736 |
| RL1_online24 | 787.2482 [783.0607, 791.4357] | 192.8630 | 401.5222 | 594.3852 | 851.6948 | 12.6641 | 33.0703 | 100.0000% | 98.7549% | 25.2901 |
| RL1_offline_only | 811.6519 [808.1416, 815.1623] | 190.3050 | 431.0419 | 621.3469 | 836.1305 | 15.0547 | 29.6953 | 100.0000% | 98.7394% | 25.7559 |
| BC_MPC_student_L1 | 773.5438 [770.2964, 776.7912] | 189.1320 | 395.2798 | 584.4118 | 813.8821 | 7.1719 | 21.7734 | 100.0000% | 98.7437% | 24.6448 |
| BC_MPC_student_L0 | 775.4513 [772.3425, 778.5602] | 189.5709 | 396.3094 | 585.8804 | 814.0728 | 9.5625 | 22.4922 | 100.0000% | 98.7437% | 24.6615 |
| ArchB_L0 | 779.4493 [775.7696, 783.1291] | 188.8521 | 401.7451 | 590.5972 | 821.3170 | 5.2188 | 24.2031 | 100.0000% | 98.7477% | 24.9869 |
| ArchB_L1 | 779.0801 [775.9865, 782.1736] | 188.4377 | 402.2047 | 590.6424 | 837.7197 | 3.9844 | 34.0312 | 100.0000% | 98.7412% | 25.1152 |
| ArchB_plain | 776.8388 [773.4518, 780.2257] | 187.6459 | 401.5470 | 589.1929 | 834.8424 | 3.9688 | 35.8359 | 100.0000% | 98.7430% | 25.1839 |
| ArchB_drop_L0 | 777.4231 [774.2247, 780.6214] | 186.5293 | 404.3645 | 590.8938 | 831.2088 | 4.8594 | 29.3203 | 100.0000% | 98.7459% | 25.2729 |
| ArchB_drop_L1 | 776.8832 [773.8197, 779.9467] | 186.5049 | 403.8733 | 590.3782 | 828.0121 | 3.2812 | 24.8594 | 100.0000% | 98.7459% | 25.2560 |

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
| RL0_hybrid | 640.3662 [633.4466, 647.2858] | 123.3599 | 393.6463 | 517.0063 | 712.1246 | 51.2500 | 227.0000 | 100.0000% | 99.4167% | 35.4923 |
| RL1_hybrid | 659.4252 [655.7192, 663.1312] | 135.6138 | 388.1976 | 523.8114 | 684.0502 | 116.6250 | 194.3750 | 100.0000% | 99.4167% | 34.1830 |
| RL1_hybrid_plain | 637.9561 [632.3624, 643.5497] | 124.4692 | 389.0177 | 513.4869 | 702.4993 | 41.6250 | 232.7500 | 100.0000% | 99.4167% | 34.3109 |
| RL_drop_L0 | 632.6761 [626.7737, 638.5785] | 130.7934 | 371.0894 | 501.8827 | 677.8803 | 60.6250 | 181.5000 | 100.0000% | 99.4167% | 33.3662 |
| RL_drop_L1 | 630.9342 [625.3279, 636.5404] | 131.4259 | 368.0823 | 499.5082 | 674.5003 | 61.2500 | 181.1250 | 100.0000% | 99.4167% | 33.1870 |
| RL1_scratch72 | 637.7318 [631.9284, 643.5351] | 134.4678 | 368.7961 | 503.2639 | 688.9666 | 67.2500 | 177.0000 | 100.0000% | 99.4167% | 33.3834 |
| RL1_online24 | 632.4697 [626.4461, 638.4932] | 131.9818 | 368.5060 | 500.4879 | 694.0047 | 70.6250 | 203.0000 | 100.0000% | 99.4167% | 33.4196 |
| RL1_offline_only | 656.8839 [651.0119, 662.7559] | 136.4863 | 383.9113 | 520.3976 | 688.0197 | 107.6250 | 192.3750 | 100.0000% | 99.4167% | 33.8234 |
| BC_MPC_student_L1 | 613.3983 [609.6838, 617.1129] | 128.8875 | 355.6233 | 484.5108 | 661.5552 | 40.5000 | 148.6250 | 100.0000% | 99.4167% | 32.6101 |
| BC_MPC_student_L0 | 621.6536 [616.2033, 627.1038] | 132.2842 | 357.0851 | 489.3693 | 661.4929 | 65.8750 | 152.3750 | 100.0000% | 99.4167% | 32.6082 |
| ArchB_L0 | 613.7862 [608.2034, 619.3691] | 125.4395 | 362.9073 | 488.3468 | 674.8104 | 30.5000 | 165.7500 | 100.0000% | 99.4167% | 33.5884 |
| ArchB_L1 | 616.3227 [612.8609, 619.7844] | 125.9722 | 364.3783 | 490.3505 | 686.4564 | 18.7500 | 214.7500 | 100.0000% | 99.4167% | 33.4402 |
| ArchB_plain | 613.1204 [609.4418, 616.7989] | 123.9852 | 365.1499 | 489.1352 | 691.1294 | 18.0000 | 221.7500 | 100.0000% | 99.4167% | 33.8425 |
| ArchB_drop_L0 | 615.4136 [609.5802, 621.2469] | 127.1557 | 361.1021 | 488.2579 | 679.2796 | 35.2500 | 185.0000 | 100.0000% | 99.4167% | 33.4183 |
| ArchB_drop_L1 | 613.7555 [608.7432, 618.7679] | 125.3920 | 362.9716 | 488.3636 | 673.6671 | 18.6250 | 164.2500 | 100.0000% | 99.4167% | 33.5194 |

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
| RL0_hybrid | 824.6947 [814.9352, 834.4541] | 217.6301 | 389.4345 | 607.0646 | 894.9783 | 14.6250 | 44.0000 | 100.0000% | 98.8889% | 21.3163 |
| RL1_hybrid | 831.5344 [819.4151, 843.6538] | 221.0798 | 389.3749 | 610.4547 | 878.6120 | 27.1250 | 34.0000 | 100.0000% | 98.8368% | 20.9483 |
| RL1_hybrid_plain | 810.3449 [797.4728, 823.2170] | 215.6484 | 379.0482 | 594.6965 | 877.0970 | 15.5000 | 39.1250 | 100.0000% | 98.8542% | 20.8160 |
| RL_drop_L0 | 812.9098 [800.6122, 825.2073] | 220.3690 | 372.1717 | 592.5408 | 855.6939 | 20.1250 | 30.0000 | 100.0000% | 98.8628% | 20.3230 |
| RL_drop_L1 | 815.4974 [803.9567, 827.0381] | 222.8077 | 369.8820 | 592.6897 | 845.7217 | 21.2500 | 20.7500 | 100.0000% | 98.8455% | 20.2078 |
| RL1_scratch72 | 824.8708 [819.0710, 830.6706] | 234.8408 | 355.1893 | 590.0300 | 867.9479 | 41.8750 | 22.1250 | 100.0000% | 98.8715% | 19.9640 |
| RL1_online24 | 824.9081 [817.5777, 832.2386] | 236.4430 | 352.0221 | 588.4651 | 868.7464 | 49.7500 | 27.5000 | 100.0000% | 98.8889% | 19.9226 |
| RL1_offline_only | 824.1108 [815.6271, 832.5945] | 224.1345 | 375.8418 | 599.9763 | 848.0922 | 28.0000 | 23.8750 | 100.0000% | 98.8542% | 20.2330 |
| BC_MPC_student_L1 | 802.6102 [788.1505, 817.0699] | 222.2809 | 358.0485 | 580.3294 | 828.8940 | 22.1250 | 14.5000 | 100.0000% | 98.8455% | 19.7792 |
| BC_MPC_student_L0 | 805.8435 [792.5664, 819.1206] | 224.4016 | 357.0404 | 581.4419 | 828.0167 | 28.3750 | 16.0000 | 100.0000% | 98.8455% | 19.6541 |
| ArchB_L0 | 805.1782 [793.0990, 817.2574] | 218.6842 | 367.8098 | 586.4940 | 836.1025 | 19.0000 | 15.3750 | 100.0000% | 98.8628% | 20.2277 |
| ArchB_L1 | 807.1416 [792.2892, 821.9940] | 215.3175 | 376.5066 | 591.8241 | 860.0509 | 11.7500 | 29.7500 | 100.0000% | 98.8542% | 20.6433 |
| ArchB_plain | 802.5755 [790.2795, 814.8716] | 216.3781 | 369.8193 | 586.1974 | 854.7140 | 13.7500 | 31.0000 | 100.0000% | 98.8542% | 20.4149 |
| ArchB_drop_L0 | 803.2878 [792.6018, 813.9739] | 217.1251 | 369.0377 | 586.1628 | 855.9672 | 13.7500 | 29.5000 | 100.0000% | 98.8628% | 20.5192 |
| ArchB_drop_L1 | 802.2714 [792.8752, 811.6676] | 215.2932 | 371.6850 | 586.9782 | 854.7494 | 10.3750 | 20.7500 | 100.0000% | 98.8628% | 20.6862 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | -11.8782 [-14.9148, -8.8417] | +6.5421 [+4.5770, +8.5071] | -1.2685 [-2.7903, +0.2533] | +0.3947 [-2.4511, +3.2404] | +0.8357 [-1.2121, +2.8834] | 752.19163 | 715.93403 | 718.92868 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | -17.5270 [-22.5075, -12.5465] | +9.2712 [+5.8938, +12.6486] | -1.7187 [-5.9331, +2.4957] | +2.9944 [-1.3877, +7.3765] | +1.6181 [-1.4963, +4.7325] | 666.10266 | 620.57613 | 624.42879 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | -6.2295 [-11.3481, -1.1109] | +3.8130 [+2.3431, +5.2828] | -0.8183 [-3.9746, +2.3380] | -2.2050 [-6.4139, +2.0038] | +0.0532 [-1.7469, +1.8533] | 838.28060 | 811.29193 | 813.42858 |
| launch | +8.4014 [+5.8533, +10.9494] | -11.1697 [-13.6162, -8.7232] | +8.4135 [+6.4929, +10.3340] | -1.0361 [-2.8726, +0.8005] | -1.0690 [-3.9537, +1.8157] | +1.5014 [-0.8592, +3.8620] | 744.25368 | 705.63491 | 710.74566 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | -16.0210 [-20.5212, -11.5207] | +11.5707 [+7.8969, +15.2446] | -1.2925 [-5.1349, +2.5500] | +0.2476 [-2.8943, +3.3894] | +2.8405 [-0.2661, +5.9470] | 656.16297 | 610.76051 | 615.46703 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | -6.3184 [-11.6357, -1.0010] | +5.2562 [+2.3123, +8.2001] | -0.7797 [-3.7167, +2.1573] | -2.3856 [-6.9475, +2.1762] | +0.1624 [-3.6091, +3.9338] | 832.34440 | 800.50931 | 806.02428 |
| fixed | +0.0000 [+0.0000, +0.0000] | -1.1165 [-3.4750, +1.2420] | -7.8213 [-10.4424, -5.2001] | -6.9746 [-14.9039, +0.9547] | +0.0218 [-0.0890, +0.1326] | -0.9469 [-3.0620, +1.1682] | 820.60587 | 820.47924 | 819.10727 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | -3.2594 [-6.7784, +0.2596] | -8.3131 [-13.2108, -3.4154] | -7.9130 [-14.5708, -1.2552] | +0.0560 [-0.1638, +0.2759] | -0.0236 [-1.2229, +1.1757] | 698.61148 | 699.64313 | 696.64754 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | +1.0264 [-1.5630, +3.6157] | -7.3294 [-12.7157, -1.9432] | -6.0363 [-17.0213, +4.9487] | -0.0124 [-0.0330, +0.0081] | -1.8702 [-5.5084, +1.7681] | 942.60026 | 941.31536 | 941.56699 |
| split | +0.0000 [+0.0000, +0.0000] | -1.1165 [-3.4750, +1.2420] | -7.8213 [-10.4424, -5.2001] | -6.9746 [-14.9039, +0.9547] | +0.0218 [-0.0890, +0.1326] | -0.9469 [-3.0620, +1.1682] | 820.60587 | 820.47924 | 819.10727 |
| split H360 | +0.0000 [+0.0000, +0.0000] | -3.2594 [-6.7784, +0.2596] | -8.3131 [-13.2108, -3.4154] | -7.9130 [-14.5708, -1.2552] | +0.0560 [-0.1638, +0.2759] | -0.0236 [-1.2229, +1.1757] | 698.61148 | 699.64313 | 696.64754 |
| split H600 | +0.0000 [+0.0000, +0.0000] | +1.0264 [-1.5630, +3.6157] | -7.3294 [-12.7157, -1.9432] | -6.0363 [-17.0213, +4.9487] | -0.0124 [-0.0330, +0.0081] | -1.8702 [-5.5084, +1.7681] | 942.60026 | 941.31536 | 941.56699 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 745.47984 | 744.88322 | -0.5966 [-5.4974, +4.3042] | -12.3528 [-16.5037, -8.2019] |
| BC_MPC_student_L1 | 708.00427 | 715.17174 | +7.1675 [+4.7122, +9.6228] | -1.4232 [-3.7458, +0.8993] |
| ArchB_L1 | 711.73213 | 714.31176 | +2.5796 [+0.6696, +4.4897] | -4.8295 [-6.2811, -3.3780] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid had no positive gain to remove (-12.94942 to -12.35280 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+5.74425 to -1.42322 s/pax).

ArchB_L1 had no positive gain to remove (-2.24991 to -4.82954 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 16.44954 | 24.22274 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 38.37133 | 21.34120 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 42.92116 | 43.86441 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 27.42418 | 23.44615 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 23.14824 | 25.90521 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 46.11648 | 22.49505 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 45.73216 | 43.86050 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 34.95098 | 23.76302 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 14.83984 | 35.80078 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 27.15807 | 51.48429 | 0.00000 | 0.01736 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 32.73861 | 46.85764 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 42.41003 | 54.86502 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 15.14290 | 35.65697 | 0.00000 | 0.04340 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 28.92422 | 50.59566 | 0.00000 | 0.01736 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 31.41602 | 45.57176 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 38.68698 | 54.18967 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 0.6) | 0.04805 | -0.46345 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.33512 | -0.66969 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | -0.16270 | -0.29089 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.68801 | 0.27490 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 0.78281 | -0.98498 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.08957 | -0.07401 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.22201 | -0.41033 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.09504 | 0.26109 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | 0.50423 | -1.75984 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 0.08047 | 1.50469 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.55002 | 0.76476 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.13828 | 1.07552 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.58822 | -1.62442 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 1.0) | -0.05039 | 0.87769 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.29850 | 0.70891 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 1.40475 | 1.32847 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 7.04707 | 28.74722 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 5.23539 | 25.87927 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 1.21992 | 16.37127 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 3.34840 | 11.16969 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 7.27318 | 29.26502 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | 3.01391 | 24.90125 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 5.78874 | 16.59540 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 5.27988 | 10.94214 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 4.01866 | 36.01215 | 0.00000 | 0.02894 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 7.31947 | 33.29340 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 6.95888 | 22.69097 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 8.43594 | 21.30911 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 7.65549 | 35.18302 | 0.00000 | 0.02894 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | 4.53138 | 32.03455 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 7.23275 | 22.27402 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 9.76927 | 21.52917 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -0.28670 s/pax with SD 9.53613. It was negative on 45.164% of decisions. The 12,634 reference actions had a mean residual of **-0.2569335314432959 s/pax** and the remaining actions -0.32911 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -23.007862 s/pax on reference actions. The measured expectile minus mean was -22.750928 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 2.216% | +12.35948 | 128 | 39 | 73 | 30 | 87.500% | 42.624% | 2.411258 | 0.523830 |
| ArchB_L1 | 16 | 2.250% | -15.30349 | 128 | 47 | 70 | 21 | 91.406% | 62.386% | 0.960459 | 0.306470 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 114 | 41.959% | 2.452385 |
| ArchB_L1 | 128 | 119 | 63.045% | 0.903011 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 14.55 |
| ArchB_L1 | 8 | 8 | 256 | 13.73 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.415045 | 0.429349 | 1.005577 | 1.080633 | 1.500754 | 0 |
| one_move_MPC | 0.406927 | 0.279381 | 0.370347 | 0.537508 | 0.634618 | 0 |
| BC_MPC_student_L0 | 1.284590 | 0.465017 | 0.569098 | 0.757535 | 0.940262 | 0 |
| BC_MPC_student_L1 | 0.732066 | 0.439790 | 0.576520 | 0.743055 | 0.812971 | 0 |
| RL1_hybrid | 0.707424 | 0.430064 | 0.563398 | 0.720967 | 0.995025 | 0 |
| ArchB_L1 | 0.616963 | 0.425816 | 0.557483 | 0.744378 | 0.846551 | 0 |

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

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 15.69 s.

The 4,864 fast results include per-direction passenger cost and fleet time checks through the full tail. The absolute passenger-cost tolerance was 1e-9 s/pax.

The fixed nonlearned comparisons share the seed-42 runs from this replication after checking the manifest, forecast, layout and donor. Every learned policy, native comparison and CPU benchmark ran separately for this seed.

## Training seed 44

### Decision scorecard

| Pair (ArchB = paired-branch simulator RL) | Gate | Status | Evidence |
|---|---|---|---|
| RL | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| RL | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| RL | Learned live gain | PASS | A, B +18.643745, +17.395881 |
| RL | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw +7.805816 / +4.272844 / +11.338789, anchored -25.822549 / -41.789031 / -9.856068 |
| RL | Day-shuffle falsification | FAIL | Restricted minus shuffled RL1 +11.428372 s/pax |
| RL | Point superiority | FAIL | Full MPC minus RL1 -22.696682 |
| RL | Best low-compute rival | FAIL | BC_MPC_student_L1 minus RL1 -22.341351 |
| RL | Engineering margin | FAIL | RL1 loss +22.696682, p99 0.576820 vs 1.022366 ms |
| RL | 1 s/pax vs low-compute rivals | FAIL | Worst RL1 loss +22.341351 vs BC_MPC_student_L1 |
| RL | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| RL | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| RL | Background completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| RL | Core harm | FAIL | 43.347227 s/pax vs one_move_MPC at (360, 'sigma_75', 0.5, 1.0), limit 5 |
| RL | Background harm | FAIL | 40.197772 s/pax vs L_MPC_matched at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| RL | Start value | PASS | MAPE 2.7528% over 16 starts |
| RL | Action sign | FAIL | Balanced accuracy 57.0281%, 119/128 outside band |
| RL | Three training seeds | PASS | 42, 43, 44 |
| RL | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| BC | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| BC | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| BC | Learned live gain | PASS | A, B +1.751506, +1.916738 |
| BC | Numerical 80% retention | PASS | Margins in s/pax (pooled / H360 / H600), raw +0.459443 / +0.377688 / +0.541198, anchored +0.459443 / +0.377688 / +0.541198 |
| BC | Day-shuffle falsification | PASS | Restricted minus shuffled BC1 -1.421992 s/pax |
| BC | Point superiority | FAIL | Full MPC minus BC1 -0.355332 |
| BC | Best low-compute rival | PASS | one_move_MPC minus BC1 +1.032779 |
| BC | Engineering margin | PASS | BC1 loss +0.355332, p99 0.569072 vs 1.022366 ms |
| BC | 1 s/pax vs low-compute rivals | PASS | Worst BC1 loss -1.032779 vs one_move_MPC |
| BC | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| BC | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| BC | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| BC | Background completion | PASS | 0.014468 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| BC | Core harm | PASS | 2.609505 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| BC | Background harm | PASS | 1.586979 s/pax vs L0_MPC_matched at (600, 'sigma_75', 0.5, 1.0), limit 5 |
| BC | Three training seeds | PASS | 42, 43, 44 |
| BC | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |
| ArchB | Physical integrity | PASS | 72/72 exact, 0 fast violations, 9/9 information and trace checks |
| ArchB | Matched MPC information | PASS | A, B +1.972636, +2.264110 |
| ArchB | Learned live gain | FAIL | A, B -2.262231, -2.303552 |
| ArchB | Numerical 80% retention | FAIL | Margins in s/pax (pooled / H360 / H600), raw -5.688943 / -6.856844 / -4.521042, anchored -5.688943 / -6.856844 / -4.521042 |
| ArchB | Day-shuffle falsification | FAIL | Restricted minus shuffled ArchB1 -9.327324 s/pax |
| ArchB | Point superiority | FAIL | Full MPC minus ArchB1 -4.800457 |
| ArchB | Best low-compute rival | FAIL | BC_MPC_student_L1 minus ArchB1 -4.445125 |
| ArchB | Engineering margin | FAIL | ArchB1 loss +4.800457, p99 0.575400 vs 1.022366 ms |
| ArchB | 1 s/pax vs low-compute rivals | FAIL | Worst ArchB1 loss +4.445125 vs BC_MPC_student_L1 |
| ArchB | CPU measurement | PASS | 6 arms, 1,000 warm requests each, one thread |
| ArchB | Core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0.1 |
| ArchB | Strict core completion | PASS | 0.000000 pp vs L0_MPC_matched at (360, 'sigma_45', 0.5, 0.6), limit 0 |
| ArchB | Background completion | PASS | 0.043403 pp vs own_skip6 at (600, 'sigma_75', 0.5, 0.6), limit 0.1 |
| ArchB | Core harm | FAIL | 9.328385 s/pax vs L_MPC_matched at (600, 'sigma_120', 2.0, 1.0), limit 5 |
| ArchB | Background harm | FAIL | 17.570457 s/pax vs L_MPC_matched at (600, 'sigma_120', 0.5, 0.6), limit 5 |
| ArchB | Start value | PASS | MAPE 2.0924% over 16 starts |
| ArchB | Action sign | FAIL | Balanced accuracy 60.3247%, 114/128 outside band |
| ArchB | Three training seeds | PASS | 42, 43, 44 |
| ArchB | Independent review for expansion | FAIL | Tier-L and Tier-W milestone 3 sign-off outstanding |

Each retention cell shows raw / anchored retention relative to the matched MPC live gain. The anchor uses the lower of the two restricted mean costs (learned and matched MPC) in that stratum. The restricted loss column compares each restricted learner to restricted MPC on the broad panel. Waiting, riding and total changes compare each live learner with full MPC on that same panel in seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Restricted loss | ΔW | ΔV | ΔY |
|---|---|---|---|---|---|---|---|
| RL | 216.026% / -369.989% | 135.623% / -464.001% | 378.768% / -179.699% | +38.59812 | +1.11406 | +20.46857 | +22.69668 |
| BC | 88.006% / 88.006% | 84.917% / 84.917% | 94.260% / 94.260% | +0.07108 | +0.23352 | -0.11171 | +0.35533 |
| ArchB | -19.137% / -19.137% | -9.261% / -9.261% | -39.126% / -39.126% | +0.39919 | -2.54591 | +9.89227 | +4.80046 |

The point and engineering claims are separate. The engineering check allows 1 s/pax loss against full MPC and requires a lower CPU p99. The 0.1 ms p99 aspiration is descriptive. The gate subtracts 80% of matched MPC live gain from each of the raw and anchored gains. The paired differences table reports raw margins. The low-compute rivals are one_move_MPC, the live student and own_skip6. When assessing the student, we exclude self-comparisons.

### Validation and interaction budget

The trajectory and student training pool had run for 527.66 s when this seed was recorded. The following times include each candidate’s own validation overhead. The core Monte Carlo return SD is 310.9732 s/pax. Advantage SD uses the final offline target refresh and the same physical units.

| Offline arm | Alpha | Validation Y | Advantage SD | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.01 | 840.69296 | 11.5714 | 12634 | -1.917570911078415 | -18.88230656571037 | 10000 | 173.04 |
| RL0_hybrid | 0.05 | 825.07404 | 10.9158 | 12634 | -1.736955569440995 | -14.525858023657186 | 10000 | 175.50 |
| RL1_hybrid | 0.01 | 852.74667 | 11.3298 | 12634 | -1.2314191951496962 | -21.722540967648897 | 10000 | 174.07 |
| RL1_hybrid | 0.05 | 821.48502 | 10.5259 | 12634 | -2.8081473141075173 | -14.303497166135186 | 10000 | 174.38 |
| RL1_hybrid_plain | 0.01 | 844.76318 | 13.7273 | 12634 | -3.205652251567339 | -22.314566981801807 | 10000 | 157.95 |
| RL1_hybrid_plain | 0.05 | 843.50210 | 13.4467 | 12634 | -2.1048192699335884 | -24.410469230674753 | 10000 | 152.39 |
| RL_drop | 0.01 | 828.65100 | 11.8565 | 12634 | -2.3315789222686893 | -24.009386045242444 | 10000 | 158.15 |
| RL_drop | 0.05 | 818.62279 | 9.6597 | 12634 | -1.009898582276552 | -16.32034949502509 | 10000 | 154.97 |
| BC_MPC_student_L1 | BC | 782.13552 | — | — | — | — | 10000 | 147.15 |
| BC_MPC_student_L0 | BC | 784.75342 | — | — | — | — | 10000 | 117.59 |

The post-fit core target on reference actions equals its residual in s/pax. For online models this uses replay through the selected batch, with the newest batch centered at the mean. Batch zero has no selected replay.

| Online arm | Offline α | Initial Y | Best batch | Validation Y | Days | Decisions | Unique holds | Reference n | Post-fit mean residual | Mismatched mean | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL0_hybrid | 0.05 | 825.07404 | 3 | 823.17177 | 24 | 10752 | 61 | 2248 | 0.6410843452124743 | -8.782895831448464 | 900 | 40.33 |
| RL1_hybrid | 0.05 | 821.48502 | 1 | 805.98791 | 24 | 10752 | 61 | 694 | 0.05974857829878263 | 0.05974857829878263 | 900 | 41.20 |
| RL1_hybrid_plain | 0.05 | 843.50210 | 2 | 818.26878 | 24 | 10752 | 60 | 1414 | 0.7375785806354033 | -4.70634893066344 | 900 | 41.26 |
| RL_drop | 0.05 | 818.62279 | 1 | 805.59892 | 24 | 10752 | 61 | 697 | 0.15277725242033754 | 0.15277725242033754 | 900 | 61.30 |
| RL1_scratch72 | none | 800.87422 | 1 | 799.81938 | 72 | 32256 | 61 | 1651 | 7.952786436597141 | 7.952786436597141 | 2700 | 259.76 |
| RL1_online24 | none | 800.87422 | 0 | 800.87422 | 24 | 10752 | 61 | — | — | — | 900 | 95.48 |

### Student checkpoint selection and paired-branch training

Each student completed all five blocks. Bold scores mark the retained checkpoint on the eight validation days.

| Student | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | Selected update |
|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 782.21556 | 782.29132 | **782.13552** | 782.77150 | 783.09255 | 6000 |
| BC_MPC_student_L0 | 785.94466 | 785.71145 | 784.91852 | **784.75342** | 785.87661 | 8000 |

The final training scores and predicted hold counts use every teacher decision at update 10,000, before restoring the selected checkpoint. Other holds include off-grid reference and feeder commands.

| Student | Final CE | Train accuracy | 0 s | 15 s | 30 s | 45 s | 60 s | Other |
|---|---|---|---|---|---|---|---|---|
| BC_MPC_student_L1 | 0.061263 | 97.526% | 18523 | 778 | 418 | 304 | 716 | 765 |
| BC_MPC_student_L0 | 0.056610 | 97.749% | 18495 | 758 | 510 | 259 | 588 | 894 |

For paired-branch simulator RL the three validation columns show core Y at each candidate update. The SD uses all feasible stationary differences in the cumulative buffer. The reference check covers all four physical cost components.

| Arm (ArchB = paired-branch simulator RL) | Iteration | Days | New states | Buffer | Suffixes | Stationary SD | Max abs ΔF(r) | 1,000 | 2,000 | 3,000 | Best step | Kept | Rollout s | Fit s | Val s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 794.64198 | 790.92850 | 792.24435 | 2000 | — | 181.94 | 21.55 | 19.03 |
| ArchB_L0 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2789 | 1.2388077 | 0.0 | 783.90713 | 785.76435 | 786.91425 | 1000 | yes | 223.16 | 15.43 | 12.48 |
| ArchB_L0 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2724 | 1.1921852 | 0.0 | 785.75662 | 785.48531 | 785.94168 | 2000 | — | 229.74 | 17.67 | 12.23 |
| ArchB_L1 | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 794.85742 | 793.01269 | 794.20555 | 2000 | — | 182.80 | 20.76 | 19.24 |
| ArchB_L1 | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2762 | 1.2346444 | 0.0 | 785.74667 | 790.70618 | 791.08243 | 1000 | yes | 230.69 | 16.17 | 12.01 |
| ArchB_L1 | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2729 | 1.2051229 | 0.0 | 788.03854 | 788.70163 | 789.39379 | 1000 | — | 232.42 | 16.25 | 11.37 |
| ArchB_plain | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 791.81816 | 793.97934 | 792.86893 | 1000 | — | 183.99 | 24.30 | 16.55 |
| ArchB_plain | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2794 | 1.2338832 | 0.0 | 784.65874 | 786.84862 | 787.30777 | 1000 | yes | 236.62 | 16.31 | 12.92 |
| ArchB_plain | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2733 | 1.1709843 | 0.0 | 786.15701 | 786.46368 | 788.72748 | 1000 | — | 237.94 | 14.21 | 11.03 |
| ArchB_drop | 1 | 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108 | 512 | 512 | 2804 | 1.3537296 | 0.0 | 790.53050 | 792.34202 | 790.76199 | 1000 | — | 183.59 | 23.20 | 32.78 |
| ArchB_drop | 2 | 11109, 11110, 11111, 11112, 11113, 11114, 11115, 11116 | 512 | 1024 | 2800 | 1.2290709 | 0.0 | 788.43732 | 788.90974 | 788.26671 | 3000 | — | 227.06 | 16.41 | 25.66 |
| ArchB_drop | 3 | 11117, 11118, 11119, 11120, 11121, 11122, 11123, 11124 | 512 | 1536 | 2766 | 1.2016073 | 0.0 | 787.06769 | 788.00906 | 790.39519 | 1000 | yes | 233.45 | 13.70 | 20.36 |

Vehicle-seconds and decisions cover the base episodes and all fork suffixes. Each base day counts once, plus that day's suffix vehicle-seconds divided by its base vehicle-seconds. Validation rollouts are counted separately. Wall times include all three iterations and validation.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB_L0 | 24 | 1,536 | 8,317 | 232,605,959 | 2,607,668 | 2,558.61 | 72 | 6,530,582 | 72,576 | 9,000 | 733.27 |
| ArchB_L1 | 24 | 1,536 | 8,295 | 232,617,496 | 2,599,905 | 2,553.49 | 72 | 6,536,005 | 72,576 | 9,000 | 741.75 |
| ArchB_plain | 24 | 1,536 | 8,331 | 233,255,777 | 2,611,007 | 2,555.61 | 72 | 6,553,158 | 72,576 | 9,000 | 753.93 |
| ArchB_drop | 24 | 1,536 | 8,370 | 233,919,338 | 2,622,763 | 2,578.38 | 144 | 13,101,489 | 145,152 | 9,000 | 776.24 |

The ArchB_L1 paired-branch simulator RL training audit compares the two objectives on identical feasible holds. Affected means at least one action changes background cost. The last columns give mean minimizing holds in seconds, taking the shorter hold for ties within 1e−9 s/pax. These are realized branch optima under the frozen continuations.

| Core slot | States | Affected | Changed optimum | Core hold | Stationary hold |
|---|---|---|---|---|---|
| 0 | 192 | 190 | 46 | 17.396 | 10.047 |
| 1 | 192 | 0 | 0 | 13.359 | 13.359 |
| 2 | 192 | 0 | 0 | 13.906 | 13.906 |
| 3 | 192 | 0 | 0 | 10.203 | 10.203 |
| 4 | 192 | 3 | 0 | 12.214 | 12.214 |
| 5 | 192 | 10 | 0 | 14.516 | 14.516 |
| 6 | 192 | 40 | 5 | 11.260 | 11.495 |
| 7 | 192 | 109 | 19 | 9.917 | 9.880 |


| Frozen checkpoint (ArchB = paired-branch simulator RL) | SHA-256 |
|---|---|
| RL0_hybrid | 09ddceebf38697355e6af283a291fb4ed51f4ad9f8c8dc615b143e4bcd2240e9 |
| RL1_hybrid | 88e27bca5984f3aa5a5bb75a79ffc3653cec7a024d55e1336c5e1aa2a3b606dc |
| RL1_hybrid_plain | d396c3c6a10e8a15afdae8057284a50210f82ce96839f439e9933f0a68c7d95a |
| RL_drop | b7e930e59e41d662639b7719f68b3f63d70127c26b0642bbc3b4bbcb9114bcb3 |
| RL1_scratch72 | 53bbf22d37af8eda69ab295e7a3e84a76a7bedd5416ca8924a71b31c35e97bf4 |
| RL1_online24 | 5e353535ccff62ff30a9fa94446c8d0e234fb930f3e542c138d24f3e061617e7 |
| RL1_offline_only | 27ccdc32a35afa7263004b700ffbd9309763e6afaed6e7384c8161cc753388a9 |
| BC_MPC_student_L1 | f16c8358e637f444dfc25f094d8222aaff77949964cadf2bc604783d01b50ec1 |
| BC_MPC_student_L0 | 425383c817621639625884c6c91c2df146b063bb64e212307461e068cb6263b1 |
| ArchB_L0 | a492b32d3f04ccf0e5665c4e7e8f6be51683f92f6a9deff12ed7f59bebd76eb4 |
| ArchB_L1 | ff8118936fd1bc03d498f45c522deedab24b9b3bb5785c13d39e733cff252f2c |
| ArchB_plain | 56b5298d3f83fee60fe9781239ba0cf6b3e97a487fce7728093ca1e2f3986fee |
| ArchB_drop | 9a83b560e3c1f83913f94c02d4329480a546540cea223513510df8734fa9c874 |

### Paired differences in seconds per passenger

G_learn subtracts each live learner's Y from the comparator's Y. A live gain subtracts the live twin's Y from its restricted twin's Y. Intervals are paired by day.

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| RL live | +18.0198 [+16.5543, +19.4853] | +18.6437 [+16.8337, +20.4538] | +17.3959 [+13.8959, +20.8958] | +12.3966 [+7.1951, +17.5981] | +10.4183 [+3.7721, +17.0645] | +14.3749 [+6.0896, +22.6603] |
| BC live | +1.8341 [+1.3717, +2.2966] | +1.7515 [+0.7650, +2.7380] | +1.9167 [+1.0287, +2.8048] | +5.0502 [+3.1886, +6.9119] | +6.5231 [+3.2795, +9.7668] | +3.5773 [+2.3656, +4.7891] |
| ArchB live | -2.2829 [-2.7561, -1.8097] | -2.2622 [-3.6055, -0.9190] | -2.3036 [-2.5957, -2.0114] | -1.0982 [-3.0771, +0.8808] | -0.7114 [-2.9630, +1.5402] | -1.4849 [-4.6769, +1.7071] |
| Tuned MPC live | +2.1184 [+1.5563, +2.6805] | +1.9726 [+1.2002, +2.7451] | +2.2641 [+0.8746, +3.6536] | +5.7385 [+3.8392, +7.6377] | +7.6818 [+4.0534, +11.3102] | +3.7952 [+1.2155, +6.3749] |
| Dropout live | -1.7723 [-2.3414, -1.2032] | -2.1955 [-2.9435, -1.4476] | -1.3490 [-2.3332, -0.3648] | -5.0887 [-6.3182, -3.8593] | -7.1698 [-10.4536, -3.8861] | -3.0076 [-6.9462, +0.9309] |
| ArchB dropout live | +0.9381 [+0.5759, +1.3002] | +1.0150 [+0.0519, +1.9782] | +0.8611 [+0.4857, +1.2365] | +2.5086 [+0.8049, +4.2123] | +3.0176 [+0.6116, +5.4236] | +1.9996 [+0.1785, +3.8208] |
| ArchB prior gain | -1.8970 [-2.4393, -1.3547] | -1.7691 [-2.8148, -0.7234] | -2.0249 [-3.1573, -0.8926] | -1.8140 [-3.6075, -0.0205] | -1.6933 [-3.7406, +0.3540] | -1.9348 [-4.6522, +0.7826] |
| Prior gain | +14.0270 [+11.6730, +16.3811] | +13.3347 [+9.2107, +17.4586] | +14.7194 [+9.5621, +19.8767] | +24.0265 [+17.2608, +30.7923] | +14.8204 [+7.1921, +22.4486] | +33.2327 [+23.8096, +42.6558] |
| Online gain | +14.8554 [+13.0460, +16.6647] | +14.3990 [+11.1479, +17.6501] | +15.3118 [+11.3498, +19.2737] | +21.1094 [+16.8547, +25.3640] | +20.7847 [+14.5418, +27.0277] | +21.4340 [+15.0669, +27.8011] |
| Warm vs 24 | -5.8676 [-8.1054, -3.6298] | -4.9534 [-8.3559, -1.5510] | -6.7818 [-11.7929, -1.7707] | -14.8700 [-18.5167, -11.2233] | -30.7663 [-36.3590, -25.1736] | +1.0263 [-1.9238, +3.9764] |
| Warm vs 72 | -7.1703 [-9.8839, -4.4567] | -6.4423 [-7.9896, -4.8950] | -7.8984 [-15.3998, -0.3969] | -17.4745 [-20.8968, -14.0522] | -34.3457 [-38.3017, -30.3897] | -0.6033 [-5.0088, +3.8021] |
| L0_MPC_matched minus RL1 | -20.5783 [-22.6444, -18.5122] | -20.5112 [-25.8392, -15.1831] | -20.6455 [-23.4142, -17.8767] | -21.2318 [-24.5795, -17.8840] | -35.6436 [-39.2823, -32.0048] | -6.8199 [-13.6971, +0.0572] |
| L_MPC_matched minus RL1 | -22.6967 [-25.0247, -20.3686] | -22.4838 [-28.0509, -16.9167] | -22.9096 [-26.7194, -19.0997] | -26.9702 [-31.4345, -22.5060] | -43.3254 [-47.9981, -38.6526] | -10.6151 [-18.7873, -2.4429] |
| one_move_MPC minus RL1 | -21.3086 [-23.5919, -19.0253] | -21.2688 [-27.1984, -15.3392] | -21.3483 [-24.3311, -18.3655] | -26.3573 [-30.9523, -21.7622] | -43.3472 [-47.5059, -39.1886] | -9.3673 [-17.6250, -1.1097] |
| BC_MPC_student_L1 minus RL1 | -22.3414 [-24.6400, -20.0427] | -22.2135 [-27.9356, -16.4915] | -22.4692 [-25.9058, -19.0325] | -27.0338 [-31.0130, -23.0546] | -42.9861 [-47.4541, -38.5180] | -11.0816 [-19.2019, -2.9613] |
| own_skip6 minus RL1 | -5.8676 [-8.1054, -3.6298] | -4.9534 [-8.3559, -1.5510] | -6.7818 [-11.7929, -1.7707] | -14.8700 [-18.5167, -11.2233] | -30.7663 [-36.3590, -25.1736] | +1.0263 [-1.9238, +3.9764] |
| L0_MPC_matched minus BC1 | +1.7630 [+1.3963, +2.1298] | +1.7024 [+0.8921, +2.5127] | +1.8237 [+1.1489, +2.4985] | +5.8021 [+4.0222, +7.5819] | +7.3425 [+3.7577, +10.9272] | +4.2617 [+1.5307, +6.9926] |
| L_MPC_matched minus BC1 | -0.3553 [-0.7088, -0.0019] | -0.2703 [-0.4534, -0.0871] | -0.4404 [-1.4271, +0.5463] | +0.0636 [-0.8542, +0.9813] | -0.3393 [-1.2826, +0.6039] | +0.4665 [-1.1647, +2.0976] |
| one_move_MPC minus BC1 | +1.0328 [+0.6786, +1.3870] | +0.9447 [+0.6379, +1.2515] | +1.1208 [+0.1649, +2.0768] | +0.6765 [-0.1087, +1.4618] | -0.3612 [-1.7893, +1.0670] | +1.7143 [+0.2908, +3.1377] |
| own_skip6 minus BC1 | +16.4737 [+12.6312, +20.3162] | +17.2601 [+8.5688, +25.9514] | +15.6873 [+8.9724, +22.4023] | +12.1638 [+7.0185, +17.3091] | +12.2197 [+8.8106, +15.6288] | +12.1079 [+3.0546, +21.1612] |
| L0_MPC_matched minus ArchB1 | -2.6821 [-3.6760, -1.6881] | -2.6007 [-4.0734, -1.1280] | -2.7635 [-5.2408, -0.2861] | +4.8869 [+0.6478, +9.1259] | +6.8823 [+2.3027, +11.4619] | +2.8914 [-3.1278, +8.9106] |
| L_MPC_matched minus ArchB1 | -4.8005 [-5.9466, -3.6543] | -4.5733 [-5.9213, -3.2253] | -5.0276 [-8.0175, -2.0377] | -0.8516 [-4.6848, +2.9815] | -0.7995 [-5.3722, +3.7732] | -0.9038 [-5.6844, +3.8768] |
| one_move_MPC minus ArchB1 | -3.4123 [-4.5286, -2.2961] | -3.3584 [-4.5492, -2.1675] | -3.4663 [-6.4820, -0.4507] | -0.2386 [-3.7713, +3.2940] | -0.8213 [-4.4512, +2.8086] | +0.3440 [-4.5122, +5.2002] |
| BC_MPC_student_L1 minus ArchB1 | -4.4451 [-5.3733, -3.5169] | -4.3031 [-5.6434, -2.9627] | -4.5872 [-6.9001, -2.2742] | -0.9152 [-4.0496, +2.2192] | -0.4601 [-4.8836, +3.9633] | -1.3702 [-6.0335, +3.2930] |
| own_skip6 minus ArchB1 | +12.0286 [+7.8429, +16.2143] | +12.9570 [+3.4397, +22.4744] | +11.1002 [+3.9104, +18.2899] | +11.2486 [+4.5014, +17.9958] | +11.7596 [+6.4474, +17.0719] | +10.7376 [+1.2276, +20.2477] |
| Restricted MPC minus RL0 | -38.5981 [-40.8101, -36.3862] | -39.1549 [-43.6297, -34.6801] | -38.0413 [-42.4278, -33.6549] | -33.6284 [-38.5442, -28.7126] | -46.0619 [-51.5731, -40.5506] | -21.1949 [-29.0649, -13.3248] |
| Restricted MPC minus BC0 | -0.0711 [-0.3133, +0.1711] | -0.0491 [-0.5471, +0.4489] | -0.0930 [-0.5876, +0.4016] | +0.7518 [-0.5965, +2.1002] | +0.8193 [-0.3533, +1.9920] | +0.6843 [-1.5969, +2.9656] |
| Restricted MPC minus ArchB0 | -0.3992 [-1.3665, +0.5681] | -0.3385 [-1.5879, +0.9110] | -0.4599 [-2.9744, +2.0546] | +5.9850 [+2.9971, +8.9729] | +7.5937 [+2.1212, +13.0663] | +4.3763 [-0.8556, +9.6082] |
| MPC live W + V | +1.4953 [+1.2331, +1.7575] | +1.4402 [+1.1184, +1.7619] | +1.5504 [+0.8742, +2.2265] | +3.2669 [+1.7998, +4.7340] | +4.9992 [+2.4363, +7.5622] | +1.5346 [+0.3349, +2.7342] |
| RL live W + V | +19.9874 [+18.7372, +21.2376] | +21.0043 [+19.5471, +22.4614] | +18.9706 [+16.9441, +20.9971] | +16.2186 [+13.5728, +18.8643] | +17.1985 [+12.9592, +21.4378] | +15.2386 [+11.0132, +19.4641] |
| Retention margin | +16.3251 [+14.6002, +18.0500] | +17.0656 [+15.4837, +18.6475] | +15.5846 [+11.2322, +19.9370] | +7.8058 [+2.3853, +13.2264] | +4.2728 [-3.1007, +11.6464] | +11.3388 [+2.7911, +19.8864] |
| BC live W + V | +1.6237 [+1.1657, +2.0818] | +1.5315 [+0.9403, +2.1227] | +1.7159 [+0.5469, +2.8850] | +2.8869 [+1.8208, +3.9531] | +4.3875 [+2.6471, +6.1278] | +1.3864 [+0.7022, +2.0706] |
| BC retention margin | +0.1394 [-0.1242, +0.4031] | +0.1734 [-0.5085, +0.8553] | +0.1055 [-0.2332, +0.4441] | +0.4594 [-0.7769, +1.6958] | +0.3777 [-1.2287, +1.9841] | +0.5412 [-0.9670, +2.0494] |
| ArchB live W + V | -3.8077 [-4.1207, -3.4947] | -3.8066 [-4.5111, -3.1022] | -3.8088 [-4.3848, -3.2328] | -1.1968 [-2.5548, +0.1613] | -1.6946 [-2.9363, -0.4529] | -0.6989 [-3.5575, +2.1597] |
| ArchB retention margin | -3.9776 [-4.6189, -3.3363] | -3.8403 [-5.4690, -2.2116] | -4.1148 [-4.9496, -3.2801] | -5.6889 [-7.9754, -3.4025] | -6.8568 [-10.9033, -2.8104] | -4.5210 [-6.4230, -2.6190] |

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
| RL0_hybrid | 813.14740 | 814.97754 | 747.36245 |
| RL1_hybrid | 794.50366 | 797.58166 | 734.96585 |
| RL1_hybrid_plain | 807.83831 | 812.30106 | 758.99236 |
| RL_drop_L0 | 796.07028 | 798.88618 | 734.14895 |
| RL_drop_L1 | 798.26583 | 800.23520 | 739.23768 |
| RL1_scratch72 | 788.06134 | 789.68330 | 717.49132 |
| RL1_online24 | 789.55022 | 790.79984 | 720.09583 |
| RL1_offline_only | 808.90264 | 812.89342 | 756.07520 |
| BC_MPC_student_L1 | 772.29011 | 775.11250 | 707.93203 |
| BC_MPC_student_L0 | 774.04162 | 777.02924 | 712.98227 |
| ArchB_L0 | 774.33096 | 777.39613 | 707.74906 |
| ArchB_L1 | 776.59319 | 779.69968 | 708.84721 |
| ArchB_plain | 774.82412 | 777.67474 | 707.03319 |
| ArchB_drop_L0 | 776.41553 | 778.85608 | 710.19199 |
| ArchB_drop_L1 | 775.40051 | 777.99495 | 707.68337 |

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
| RL0_hybrid | 814.0625 [809.9268, 818.1982] | 188.1572 | 437.7482 | 625.9053 | 866.6937 | 19.8438 | 36.6875 | 100.0000% | 98.7513% | 26.6119 |
| RL1_hybrid | 796.0427 [791.8703, 800.2150] | 190.1248 | 415.7931 | 605.9179 | 844.7650 | 16.8594 | 27.6016 | 100.0000% | 98.7549% | 25.5509 |
| RL1_hybrid_plain | 810.0697 [805.7075, 814.4319] | 194.9525 | 420.1647 | 615.1172 | 841.1737 | 19.1641 | 30.2344 | 100.0000% | 98.7509% | 25.4575 |
| RL_drop_L0 | 797.4782 [792.7611, 802.1953] | 189.7489 | 417.9804 | 607.7293 | 838.0961 | 11.0625 | 24.3672 | 100.0000% | 98.7506% | 25.5366 |
| RL_drop_L1 | 799.2505 [794.5109, 803.9901] | 189.5861 | 420.0784 | 609.6645 | 838.1613 | 12.9062 | 24.8203 | 100.0000% | 98.7506% | 25.5861 |
| RL1_scratch72 | 788.8723 [784.0912, 793.6534] | 187.8840 | 413.1043 | 600.9883 | 845.4432 | 6.3828 | 23.3359 | 100.0000% | 98.7549% | 25.6968 |
| RL1_online24 | 790.1750 [785.6674, 794.6827] | 188.6198 | 412.9355 | 601.5553 | 826.2354 | 6.8203 | 22.4922 | 100.0000% | 98.7448% | 25.3040 |
| RL1_offline_only | 810.8980 [807.1259, 814.6702] | 190.0084 | 430.8812 | 620.8896 | 850.2032 | 23.3594 | 30.3438 | 100.0000% | 98.7419% | 26.0248 |
| BC_MPC_student_L1 | 773.7013 [770.6076, 776.7950] | 189.2442 | 395.2128 | 584.4571 | 814.1622 | 7.4141 | 21.8047 | 100.0000% | 98.7419% | 24.6379 |
| BC_MPC_student_L0 | 775.5354 [772.2768, 778.7941] | 189.4546 | 396.6262 | 586.0808 | 813.9476 | 9.2812 | 22.3516 | 100.0000% | 98.7437% | 24.6785 |
| ArchB_L0 | 775.8635 [772.9858, 778.7413] | 187.9896 | 399.8843 | 587.8739 | 824.6718 | 4.7578 | 26.8203 | 100.0000% | 98.7412% | 25.0495 |
| ArchB_L1 | 778.1464 [774.8631, 781.4297] | 186.4648 | 405.2168 | 591.6816 | 825.4036 | 2.4141 | 25.9531 | 100.0000% | 98.7405% | 25.2436 |
| ArchB_plain | 776.2494 [773.0081, 779.4907] | 185.4423 | 405.3648 | 590.8071 | 836.3731 | 3.4531 | 40.4453 | 100.0000% | 98.7412% | 25.3231 |
| ArchB_drop_L0 | 777.6358 [774.1985, 781.0731] | 187.6019 | 402.4321 | 590.0339 | 821.6785 | 5.1172 | 25.5938 | 100.0000% | 98.7459% | 25.0551 |
| ArchB_drop_L1 | 776.6977 [773.4841, 779.9113] | 186.7997 | 403.0984 | 589.8981 | 822.1389 | 4.3281 | 25.5547 | 100.0000% | 98.7459% | 25.1310 |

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
| RL0_hybrid | 667.0743 [660.7064, 673.4421] | 133.7367 | 399.6008 | 533.3375 | 717.2568 | 132.3750 | 245.8750 | 100.0000% | 99.4167% | 35.1735 |
| RL1_hybrid | 656.6560 [651.2947, 662.0172] | 140.5170 | 375.6221 | 516.1390 | 692.2743 | 142.5000 | 183.0000 | 100.0000% | 99.4167% | 33.4496 |
| RL1_hybrid_plain | 671.4763 [663.9820, 678.9707] | 143.1505 | 385.1752 | 528.3258 | 694.0601 | 140.8750 | 195.1250 | 100.0000% | 99.4167% | 33.8494 |
| RL_drop_L0 | 641.8403 [632.8460, 650.8346] | 131.3328 | 379.1747 | 510.5075 | 677.8165 | 90.5000 | 165.1250 | 100.0000% | 99.4167% | 33.6078 |
| RL_drop_L1 | 649.0101 [640.4021, 657.6182] | 132.0637 | 384.8826 | 516.9464 | 679.1737 | 104.8750 | 166.3750 | 100.0000% | 99.4167% | 33.7673 |
| RL1_scratch72 | 622.3102 [618.4892, 626.1313] | 129.9848 | 362.3407 | 492.3255 | 676.0189 | 47.8750 | 157.3750 | 100.0000% | 99.4167% | 33.3893 |
| RL1_online24 | 625.8896 [621.8975, 629.8818] | 131.9753 | 361.9391 | 493.9144 | 667.3936 | 51.3750 | 151.3750 | 100.0000% | 99.4167% | 32.9961 |
| RL1_offline_only | 677.4407 [670.0945, 684.7869] | 143.8058 | 389.8291 | 533.6349 | 694.0697 | 186.0000 | 199.6250 | 100.0000% | 99.4167% | 33.9963 |
| BC_MPC_student_L1 | 613.6699 [610.6715, 616.6683] | 129.2662 | 355.1375 | 484.4037 | 661.5405 | 43.5000 | 148.7500 | 100.0000% | 99.4167% | 32.5967 |
| BC_MPC_student_L0 | 620.1930 [614.8322, 625.5539] | 131.4019 | 357.3893 | 488.7912 | 661.3027 | 64.0000 | 151.0000 | 100.0000% | 99.4167% | 32.6337 |
| ArchB_L0 | 613.4186 [607.7994, 619.0379] | 124.9163 | 363.5861 | 488.5024 | 678.9776 | 28.1250 | 178.8750 | 100.0000% | 99.4167% | 33.7465 |
| ArchB_L1 | 614.1300 [609.5552, 618.7049] | 123.9330 | 366.2639 | 490.1970 | 676.8361 | 9.8750 | 175.0000 | 100.0000% | 99.4167% | 33.6542 |
| ArchB_plain | 612.4368 [606.9455, 617.9280] | 123.6766 | 365.0835 | 488.7601 | 696.0656 | 18.3750 | 243.0000 | 100.0000% | 99.4167% | 33.8538 |
| ArchB_drop_L0 | 614.7589 [608.5873, 620.9305] | 123.3945 | 367.9698 | 491.3644 | 677.6158 | 29.8750 | 175.7500 | 100.0000% | 99.4167% | 33.8365 |
| ArchB_drop_L1 | 611.7413 [607.4615, 616.0211] | 121.1537 | 369.4339 | 490.5876 | 678.7059 | 16.6250 | 178.5000 | 100.0000% | 99.4167% | 34.0225 |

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
| RL0_hybrid | 827.6507 [814.1642, 841.1371] | 222.0553 | 383.5400 | 605.5953 | 877.3457 | 26.3750 | 25.7500 | 100.0000% | 98.8889% | 20.8571 |
| RL1_hybrid | 813.2757 [802.5989, 823.9525] | 222.9190 | 367.4377 | 590.3567 | 864.0922 | 22.7500 | 23.2500 | 100.0000% | 98.8889% | 20.3425 |
| RL1_hybrid_plain | 846.5084 [838.9486, 854.0682] | 233.1918 | 380.1248 | 613.3166 | 868.0549 | 47.1250 | 26.0000 | 100.0000% | 98.8715% | 20.2211 |
| RL_drop_L0 | 826.4576 [817.8084, 835.1068] | 225.5769 | 375.3038 | 600.8807 | 861.4140 | 28.1250 | 17.5000 | 100.0000% | 98.8628% | 20.4316 |
| RL_drop_L1 | 829.4652 [818.7071, 840.2234] | 224.5175 | 380.4302 | 604.9477 | 857.0915 | 30.2500 | 19.0000 | 100.0000% | 98.8628% | 20.5148 |
| RL1_scratch72 | 812.6724 [801.3726, 823.9722] | 222.5170 | 367.6384 | 590.1554 | 860.7253 | 20.0000 | 16.1250 | 100.0000% | 98.8889% | 20.5348 |
| RL1_online24 | 814.3020 [803.6991, 824.9050] | 223.3560 | 367.5900 | 590.9460 | 838.0256 | 20.3750 | 15.2500 | 100.0000% | 98.8542% | 20.0801 |
| RL1_offline_only | 834.7097 [825.2200, 844.1994] | 224.1882 | 386.3333 | 610.5215 | 879.0504 | 32.0000 | 26.1250 | 100.0000% | 98.8368% | 21.0650 |
| BC_MPC_student_L1 | 802.1941 [788.7254, 815.6628] | 221.9246 | 358.3449 | 580.2695 | 828.7012 | 21.0000 | 14.5000 | 100.0000% | 98.8455% | 19.7991 |
| BC_MPC_student_L0 | 805.7715 [792.0326, 819.5103] | 224.1156 | 357.5404 | 581.6559 | 827.2134 | 27.2500 | 15.5000 | 100.0000% | 98.8455% | 19.6799 |
| ArchB_L0 | 802.0795 [793.2641, 810.8949] | 213.8975 | 374.2844 | 588.1820 | 852.9038 | 9.1250 | 22.8750 | 100.0000% | 98.8542% | 20.7226 |
| ArchB_L1 | 803.5644 [793.0091, 814.1197] | 214.6835 | 374.1973 | 588.8809 | 843.8931 | 8.5000 | 17.1250 | 100.0000% | 98.8628% | 20.6803 |
| ArchB_plain | 801.6296 [791.0539, 812.2053] | 213.7485 | 374.1326 | 587.8811 | 868.8293 | 8.3750 | 44.1250 | 100.0000% | 98.8542% | 20.7583 |
| ArchB_drop_L0 | 805.6251 [794.6801, 816.5701] | 218.0633 | 369.4984 | 587.5617 | 833.6950 | 18.3750 | 16.0000 | 100.0000% | 98.8628% | 20.2005 |
| ArchB_drop_L1 | 803.6255 [793.2105, 814.0404] | 216.2635 | 371.0985 | 587.3620 | 836.6795 | 16.6250 | 13.0000 | 100.0000% | 98.8628% | 20.3595 |

### Forecast companions and empirical negative controls

The fixed and split layouts have zero flexible share and four berths. Both pass rival tokens to the live neural controllers. The table reports actual restricted minus live costs. Signals retain link_one. Launch exposes the speed cap at launch. These rows use the same eight days per stratum. Nonzero paired differences in the captive layouts can reflect differences between fitted policies. These two controls have no prespecified pass threshold.

| Condition (ArchB = paired-branch simulator RL) | MPC live | RL live | BC live | ArchB live | Dropout live | ArchB dropout live | RL1 Y | BC1 Y | ArchB1 Y |
|---|---|---|---|---|---|---|---|---|---|
| signals | +5.2291 [+3.5239, +6.9343] | +11.8979 [+6.7141, +17.0816] | +4.6473 [+2.8738, +6.4207] | -2.1273 [-3.8579, -0.3967] | -5.1381 [-8.2520, -2.0243] | +2.8834 [+0.6027, +5.1641] | 743.20066 | 716.54198 | 717.72611 |
| signals H360 | +7.4387 [+3.8607, +11.0166] | +11.0761 [+5.8166, +16.3356] | +6.5065 [+3.4510, +9.5620] | -2.0865 [-5.0548, +0.8819] | -6.9135 [-10.6944, -3.1326] | +3.0063 [+0.3535, +5.6592] | 665.72691 | 621.66703 | 623.50625 |
| signals H600 | +3.0195 [+1.1946, +4.8445] | +12.7196 [+3.9086, +21.5306] | +2.7880 [+1.0549, +4.5211] | -2.1680 [-5.3548, +1.0188] | -3.3628 [-9.3149, +2.5894] | +2.7605 [+0.4304, +5.0906] | 820.67441 | 811.41693 | 811.94596 |
| launch | +8.4014 [+5.8533, +10.9494] | +13.3390 [+7.4363, +19.2417] | +7.4566 [+4.7020, +10.2112] | -1.7893 [-3.7459, +0.1673] | -2.4407 [-7.1190, +2.2376] | +2.9624 [+0.0933, +5.8316] | 733.90753 | 705.62804 | 709.86065 |
| launch H360 | +10.1202 [+5.8125, +14.4278] | +12.2292 [+2.3731, +22.0853] | +8.9512 [+4.8279, +13.0746] | -0.6857 [-3.6014, +2.2299] | -5.6171 [-13.0596, +1.8255] | +3.7079 [-0.0774, +7.4933] | 654.64449 | 611.41051 | 614.74891 |
| launch H600 | +6.6826 [+2.9256, +10.4395] | +14.4488 [+5.9097, +22.9879] | +5.9620 [+2.7479, +9.1762] | -2.8929 [-5.7783, -0.0075] | +0.7356 [-3.5909, +5.0621] | +2.2169 [-0.5512, +4.9851] | 813.17057 | 799.84557 | 804.97240 |
| fixed | +0.0000 [+0.0000, +0.0000] | -85.1076 [-92.1781, -78.0370] | +5.4037 [+2.1667, +8.6408] | +6.6003 [+0.1712, +13.0295] | -1.6051 [-1.8307, -1.3794] | +0.2411 [-0.7666, +1.2488] | 906.63151 | 811.60760 | 812.75949 |
| fixed H360 | +0.0000 [+0.0000, +0.0000] | -86.7182 [-93.1909, -80.2455] | +4.3585 [+2.1494, +6.5676] | +7.5318 [+1.9644, +13.0992] | -3.2101 [-3.6614, -2.7588] | -0.5123 [-1.6763, +0.6518] | 784.56074 | 691.33266 | 689.96852 |
| fixed H600 | +0.0000 [+0.0000, +0.0000] | -83.4969 [-92.7888, -74.2049] | +6.4490 [-0.1685, +13.0664] | +5.6689 [-6.6133, +17.9511] | +0.0000 [+0.0000, +0.0000] | +0.9945 [-0.5588, +2.5479] | 1028.70228 | 931.88255 | 935.55046 |
| split | +0.0000 [+0.0000, +0.0000] | -85.3295 [-92.5149, -78.1440] | +5.4037 [+2.1667, +8.6408] | +6.6003 [+0.1712, +13.0295] | -1.6051 [-1.8307, -1.3794] | +0.2411 [-0.7666, +1.2488] | 906.85340 | 811.60758 | 812.75949 |
| split H360 | +0.0000 [+0.0000, +0.0000] | -87.0255 [-93.6334, -80.4176] | +4.3585 [+2.1493, +6.5677] | +7.5318 [+1.9644, +13.0992] | -3.2101 [-3.6614, -2.7588] | -0.5123 [-1.6763, +0.6518] | 784.86801 | 691.33262 | 689.96852 |
| split H600 | +0.0000 [+0.0000, +0.0000] | -83.6334 [-93.1018, -74.1650] | +6.4490 [-0.1685, +13.0664] | +5.6689 [-6.6133, +17.9511] | +0.0000 [+0.0000, +0.0000] | +0.9945 [-0.5588, +2.5479] | 1028.83880 | 931.88255 | 935.55046 |

The placebo uses an independent own_skip6 donor for each day and stratum, aligned by the scheduled origin. Only rival event channels change. Positive shuffled minus live cost indicates a benefit from correct alignment. The residual is the restricted twin’s cost minus shuffled cost.

| Arm (ArchB = paired-branch simulator RL) | Live Y | Shuffled Y | Shuffled minus live | Residual gain |
|---|---|---|---|---|
| L_MPC_matched | 707.99560 | 715.47784 | +7.4822 [+5.1400, +9.8245] | -1.7438 [-4.0777, +0.5902] |
| RL1_hybrid | 734.96585 | 735.93408 | +0.9682 [-1.4044, +3.3409] | +11.4284 [+6.7294, +16.1273] |
| BC_MPC_student_L1 | 707.93203 | 714.40426 | +6.4722 [+4.3810, +8.5634] | -1.4220 [-3.6935, +0.8495] |
| ArchB_L1 | 708.84721 | 717.07639 | +8.2292 [+4.6198, +11.8385] | -9.3273 [-12.1927, -6.4619] |

L_MPC_matched lost its positive gain after shuffling (+5.73849 to -1.74375 s/pax).

RL1_hybrid retained a positive gain after shuffling (+12.39661 to +11.42837 s/pax).

BC_MPC_student_L1 lost its positive gain after shuffling (+5.05023 to -1.42199 s/pax).

ArchB_L1 had no positive gain to remove (-1.09815 to -9.32732 s/pax).

### Safeguards by operating cell

Each entry is the worst mean loss across the matched planners and applicable low-compute rivals over eight days. Completion losses are percentage points. The JSON lists all comparator-level losses.

| Pair (ArchB = paired-branch simulator RL) | Cell | Core harm | Background harm | Core loss pp | Background loss pp |
|---|---|---|---|---|---|
| RL | (360, 'sigma_45', 0.5, 0.6) | 13.80703 | 34.19375 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 0.5, 1.0) | 31.65418 | 29.35563 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 0.6) | 28.11113 | 30.77483 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_45', 2.0, 1.0) | 10.38207 | 11.93167 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 0.6) | 16.84251 | 34.80069 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 0.5, 1.0) | 43.34723 | 30.73380 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 0.6) | 33.50664 | 30.99314 | 0.00000 | 0.00000 |
| RL | (360, 'sigma_75', 2.0, 1.0) | 17.06523 | 11.75474 | 0.00000 | 0.00000 |
| RL | (600, 'sigma_75', 0.5, 0.6) | 23.19238 | 40.19459 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_75', 0.5, 1.0) | 10.63887 | 37.61745 | 0.00000 | -0.03472 |
| RL | (600, 'sigma_75', 2.0, 0.6) | 27.94141 | 35.84954 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_75', 2.0, 1.0) | 20.90169 | 27.42977 | 0.00000 | -0.01736 |
| RL | (600, 'sigma_120', 0.5, 0.6) | 25.97331 | 40.19777 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_120', 0.5, 1.0) | 11.08158 | 36.07587 | 0.00000 | -0.03472 |
| RL | (600, 'sigma_120', 2.0, 0.6) | 27.72830 | 37.15365 | 0.00000 | -0.01447 |
| RL | (600, 'sigma_120', 2.0, 1.0) | 23.07454 | 28.43003 | 0.00000 | -0.01736 |
| BC | (360, 'sigma_45', 0.5, 0.6) | 0.19102 | -0.34141 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 0.5, 1.0) | 0.59789 | -0.50630 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 0.6) | 0.02767 | -0.43021 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_45', 2.0, 1.0) | -0.36516 | 0.10958 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 0.6) | 0.63535 | -0.99201 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 0.5, 1.0) | 0.36117 | -0.08865 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 0.6) | 0.28900 | -0.48429 | 0.00000 | 0.00000 |
| BC | (360, 'sigma_75', 2.0, 1.0) | 0.03496 | 0.41260 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 0.5, 0.6) | 0.40603 | 0.24349 | 0.00000 | 0.01447 |
| BC | (600, 'sigma_75', 0.5, 1.0) | 0.75267 | 1.58698 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_75', 2.0, 0.6) | 0.23720 | 0.82133 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_75', 2.0, 1.0) | 1.20762 | 1.58524 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 0.5, 0.6) | -0.37576 | 0.28009 | 0.00000 | 0.01447 |
| BC | (600, 'sigma_120', 0.5, 1.0) | -0.46647 | 0.68490 | 0.00000 | 0.00868 |
| BC | (600, 'sigma_120', 2.0, 0.6) | 0.43641 | 0.77503 | 0.00000 | 0.00000 |
| BC | (600, 'sigma_120', 2.0, 1.0) | 2.60951 | 1.34410 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 0.6) | 3.69486 | 11.77057 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 0.5, 1.0) | 4.49398 | 15.60563 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 0.6) | 3.41322 | 10.17543 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_45', 2.0, 1.0) | 3.77738 | 3.62641 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 0.6) | 3.30033 | 12.25981 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 0.5, 1.0) | 0.82129 | 15.29562 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 0.6) | 6.26758 | 10.25304 | 0.00000 | 0.00000 |
| ArchB | (360, 'sigma_75', 2.0, 1.0) | 4.41445 | 3.73344 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 0.5, 0.6) | 5.68739 | 17.05150 | 0.00000 | 0.04340 |
| ArchB | (600, 'sigma_75', 0.5, 1.0) | 7.66602 | 17.02543 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_75', 2.0, 0.6) | 6.54633 | 11.96976 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_75', 2.0, 1.0) | 6.77038 | 6.98012 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 0.5, 0.6) | 4.56793 | 17.57046 | 0.00000 | 0.04340 |
| ArchB | (600, 'sigma_120', 0.5, 1.0) | 1.37025 | 15.87674 | 0.00000 | -0.00868 |
| ArchB | (600, 'sigma_120', 2.0, 0.6) | 6.78874 | 12.04818 | 0.00000 | 0.00000 |
| ArchB | (600, 'sigma_120', 2.0, 1.0) | 9.32839 | 6.46337 | 0.00000 | 0.00000 |

### Independent action and value diagnostics

At the selected RL1 offline weights we recomputed the core target on the behavior archive. It averaged -2.84767 s/pax with SD 9.83924. It was negative on 58.371% of decisions. The 12,634 reference actions had a mean residual of **-2.8081473141075173 s/pax** and the remaining actions -2.90397 s/pax. The reference prediction is identically zero. Holding these weights, rows and traces fixed, subtracting the mean would have given -14.303497 s/pax on reference actions. The measured expectile minus mean was -11.495350 s/pax.

Both frozen policies use their own Panel A stressed trajectories. Start estimates sum the first-decision mean value and measured initial costs. For each day-cell, 16 evenly spaced core decisions pair a uniform alternative with the reference from the same restored prefix, exogenous tape and policy continuation. MAE compares predicted and realized differences on all pairs. Balanced sign accuracy averages the two class recalls outside the closed ±0.05 s/pax band. Predicted ties select the reference. Core ΔY determines the ROADMAP gate and regret. The companion uses the same predictions and the same 128 pairs, adding background passenger seconds per core passenger. It has its own informative subset under the same tie band.

| Policy (ArchB = paired-branch simulator RL) | Starts | MAPE | Bias | Pairs | Beneficial | Harmful | Predicted cheaper | Coverage | Balanced sign | Paired MAE | Mean regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RL1_hybrid | 16 | 2.753% | -5.19128 | 128 | 36 | 83 | 30 | 92.969% | 57.028% | 2.044241 | 0.320770 |
| ArchB_L1 | 16 | 2.092% | -12.10723 | 128 | 44 | 70 | 33 | 89.062% | 60.325% | 0.891146 | 0.220056 |


| Policy (ArchB = paired-branch simulator RL) | Stationary pairs | Outside band | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|
| RL1_hybrid | 128 | 117 | 55.625% | 2.051436 |
| ArchB_L1 | 128 | 113 | 63.080% | 0.806073 |


| Held-out audit (ArchB = paired-branch simulator RL) | Full episodes | Prefix replays | Suffixes | Wall s |
|---|---|---|---|---|
| RL1_hybrid | 8 | 8 | 256 | 11.76 |
| ArchB_L1 | 8 | 8 | 256 | 12.73 |

### CPU batch-one latency in milliseconds

AMD Ryzen 9 7945HX with Radeon Graphics. One thread. Cold is the first controller request with weights resident. Each subsequent request includes queue and load extraction, ETA lookup, feasible menu, decision and masking on a shared own_skip6 trace. The missed column counts requests exceeding one simulation second.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.920609 | 0.391134 | 0.976515 | 1.022366 | 1.143952 | 0 |
| one_move_MPC | 0.402864 | 0.268358 | 0.355302 | 0.390924 | 0.491521 | 0 |
| BC_MPC_student_L0 | 1.469476 | 0.455944 | 0.534617 | 0.605690 | 0.988154 | 0 |
| BC_MPC_student_L1 | 0.675012 | 0.431775 | 0.517973 | 0.569072 | 0.716081 | 0 |
| RL1_hybrid | 0.712581 | 0.422223 | 0.510459 | 0.576820 | 0.700960 | 0 |
| ArchB_L1 | 0.629840 | 0.419748 | 0.509337 | 0.575400 | 0.654525 | 0 |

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

Exact parity on 72/72 episodes across 80,640 stop visits and 322,560 passengers. Wall time was 13.78 s.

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

### Round 3C → Round 3E

Each entry compares three-seed means on the same eight evaluation days. Lower costs, errors and latencies are better. Higher gains, retention and sign accuracy are better. Changes combine the effects of all revisions. The same panels were used in both rounds, so this comparison is developmental.

The archived Round 3C report has SHA-256 `4af661d39b7fb7b1685e3dd216d7b7e0d954afbe3969a20e5098ec9387ac903b`. Its extracted means and sample SDs are in `round3c_baseline.json`.

| Measure (ArchB = paired-branch simulator RL) | RL | BC | ArchB |
|---|---|---|---|
| Restricted validation Y (s/pax) | 802.2315 → 812.3132 | 789.1251 → 784.5318 | 792.9758 → 785.9453 |
| Live validation Y (s/pax) | 802.8891 → 810.7543 | 784.1612 → 782.1463 | 791.2647 → 785.3471 |
| Restricted evaluation Y (s/pax) | 793.3108 → 803.4897 | 779.2438 → 775.4626 | 782.7940 → 777.3518 |
| Live evaluation Y (s/pax) | 794.6363 → 801.3020 | 775.3065 → 773.5590 | 782.3961 → 777.7772 |
| Live background Y (s/pax) | 826.4991 → 847.1397 | 815.2543 → 813.9017 | 833.1983 → 829.6049 |
| G_learn (s/pax) | -21.2904 → -27.9560 | -1.9605 → -0.2130 | -9.0501 → -4.4312 |
| Gain vs one move (s/pax) | -19.9023 → -26.5679 | -0.5724 → 1.1751 | -7.6620 → -3.0431 |
| Panel A live gain (s/pax) | -1.6015 → 2.3461 | 4.0269 → 1.7358 | 0.3193 → -0.6157 |
| Panel B live gain (s/pax) | -1.0496 → 2.0292 | 3.8477 → 2.0714 | 0.4766 → -0.2350 |
| Stressed retention | 46.30% → -78.63% | 198.36% → 93.47% | 16.42% → -2.91% |
| Anchored retention | -348.90% → -546.68% | 55.18% → 93.39% | -9.71% → -2.91% |
| Start MAPE | 5.56% → 3.60% | N/A | 1.85% → 1.85% |
| Core balanced sign | 51.90% → 53.90% | N/A | 60.33% → 63.23% |
| Core paired MAE (s/pax) | 2.0888 → 2.3874 | N/A | 0.7287 → 0.8638 |
| CPU p99 (ms) | 0.5886 → 0.6690 | 0.5965 → 0.6785 | 0.5995 → 0.6450 |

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
| RL0_hybrid | 803.4897 ± 9.5091 | 802.0797 ± 10.0069 | 804.8996 ± 9.0147 | 740.5931 ± 7.5001 | 653.4461 ± 13.3625 | 827.7401 ± 3.0911 |
| RL1_hybrid | 801.3020 ± 4.6462 | 799.7336 ± 4.5361 | 802.8704 ± 4.8467 | 745.1051 ± 9.9571 | 667.4951 ± 16.4342 | 822.7150 ± 9.1451 |
| RL1_hybrid_plain | 800.4843 ± 8.6560 | 799.2141 ± 7.7888 | 801.7545 ± 9.5231 | 737.4805 ± 18.8068 | 649.1705 ± 19.3175 | 825.7905 ± 18.6493 |
| RL_drop_L0 | 796.1440 ± 3.3622 | 795.1742 ± 2.9564 | 797.1138 ± 3.7872 | 731.2446 ± 7.4377 | 641.0300 ± 7.9797 | 821.4592 ± 7.4393 |
| RL_drop_L1 | 797.3713 ± 2.3979 | 796.0947 ± 2.6036 | 798.6480 ± 2.2028 | 732.1739 ± 8.1772 | 641.5717 ± 9.4531 | 822.7761 ± 7.0026 |
| RL1_scratch72 | 788.8315 ± 1.8104 | 787.1077 ± 1.7255 | 790.5553 ± 2.2364 | 724.3665 ± 6.9052 | 629.5591 ± 7.7522 | 819.1740 ± 6.1389 |
| RL1_online24 | 788.2972 ± 1.6300 | 786.8757 ± 2.3894 | 789.7187 ± 1.0055 | 723.6962 ± 4.4625 | 628.6788 ± 3.4025 | 818.7137 ± 5.5232 |
| RL1_offline_only | 812.6632 ± 2.4339 | 810.5203 ± 2.3075 | 814.8061 ± 2.5617 | 747.6343 ± 7.8704 | 664.9559 ± 10.9658 | 830.3127 ± 5.5252 |
| BC_MPC_student_L1 | 773.5590 ± 0.1353 | 772.1753 ± 0.2053 | 774.9428 ± 0.1618 | 707.9108 ± 0.1057 | 613.2910 ± 0.4424 | 802.5306 ± 0.3045 |
| BC_MPC_student_L0 | 775.4626 ± 0.0678 | 773.9111 ± 0.1195 | 777.0142 ± 0.0174 | 713.2745 ± 0.4142 | 620.8449 ± 0.7428 | 805.7041 ± 0.1827 |
| ArchB_L0 | 777.3518 ± 1.8689 | 775.7156 ± 1.5867 | 778.9880 ± 2.1637 | 708.7172 ± 0.8842 | 613.7734 ± 0.3485 | 803.6610 ± 1.5504 |
| ArchB_L1 | 777.7772 ± 1.5215 | 776.3313 ± 1.5056 | 779.2231 ± 1.5428 | 708.8840 ± 2.8299 | 613.9830 ± 2.4166 | 803.7850 ± 3.2519 |
| ArchB_plain | 777.1362 ± 1.0671 | 775.5822 ± 0.8495 | 778.6903 ± 1.2891 | 707.6701 ± 0.5692 | 612.7760 ± 0.3418 | 802.5642 ± 0.9289 |
| ArchB_drop_L0 | 777.4705 ± 0.1474 | 776.0815 ± 0.3117 | 778.8595 ± 0.0458 | 709.1246 ± 1.1966 | 614.2623 ± 1.4641 | 803.9868 ± 1.4238 |
| ArchB_drop_L1 | 776.5890 ± 0.3611 | 775.0630 ± 0.4896 | 778.1150 ± 0.3216 | 707.3839 ± 0.8214 | 612.2755 ± 1.2982 | 802.4923 ± 1.0405 |

### Paired differences in seconds per passenger

| Contrast (ArchB = paired-branch simulator RL) | Broad | Panel A | Panel B | Stressed | H360 | H600 |
|---|---|---|---|---|---|---|
| MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| RL live | 2.1876 ± 13.8098 | 2.3461 ± 14.3564 | 2.0292 ± 13.3249 | -4.5120 ± 14.6433 | -14.0491 ± 22.3869 | 5.0251 ± 10.8287 |
| BC live | 1.9036 ± 0.0676 | 1.7358 ± 0.1416 | 2.0714 ± 0.1556 | 5.3637 ± 0.3518 | 7.5539 ± 0.9118 | 3.1735 ± 0.4368 |
| ArchB live | -0.4254 ± 1.6142 | -0.6157 ± 1.4950 | -0.2350 ± 1.8005 | -0.1668 ± 2.6734 | -0.2096 ± 2.6141 | -0.1240 ± 2.7818 |
| Tuned MPC live | 2.1184 ± 0.0000 | 1.9726 ± 0.0000 | 2.2641 ± 0.0000 | 5.7385 ± 0.0000 | 7.6818 ± 0.0000 | 3.7952 ± 0.0000 |
| Dropout live | -1.2274 ± 1.4739 | -0.9205 ± 1.5251 | -1.5342 ± 1.7482 | -0.9293 ± 3.9307 | -0.5417 ± 5.8319 | -1.3169 ± 2.5732 |
| ArchB dropout live | 0.8815 ± 0.3172 | 1.0185 ± 0.2766 | 0.7445 ± 0.3644 | 1.7407 ± 0.6653 | 1.9868 ± 0.9120 | 1.4946 ± 0.4922 |
| ArchB prior gain | -0.6410 ± 2.4797 | -0.7491 ± 2.2117 | -0.5328 ± 2.7514 | -1.2139 ± 3.0155 | -1.2069 ± 2.2778 | -1.2209 ± 3.7535 |
| Prior gain | -0.8178 ± 12.9473 | -0.5195 ± 12.1572 | -1.1160 ± 13.7587 | -7.6246 ± 27.4926 | -18.3246 ± 31.6899 | 3.0755 ± 27.6854 |
| Online gain | 11.3612 ± 4.1303 | 10.7867 ± 3.7583 | 11.9357 ± 4.5907 | 2.5292 ± 16.1888 | -2.5392 ± 23.3229 | 7.5977 ± 14.4653 |
| Warm vs 24 | -13.0048 ± 6.2658 | -12.8580 ± 6.8964 | -13.1517 ± 5.6494 | -21.4089 ± 9.7097 | -38.8164 ± 17.3483 | -4.0013 ± 4.3555 |
| Warm vs 72 | -12.4705 ± 4.6761 | -12.6259 ± 5.5026 | -12.3151 ± 3.8602 | -20.7385 ± 8.6659 | -37.9360 ± 18.3037 | -3.5410 ± 3.0344 |
| L0_MPC_matched minus RL1 | -25.8377 ± 4.6462 | -25.7411 ± 4.5361 | -25.9342 ± 4.8467 | -31.3710 ± 9.9571 | -46.4828 ± 16.4342 | -16.2592 ± 9.1451 |
| L_MPC_matched minus RL1 | -27.9560 ± 4.6462 | -27.7138 ± 4.5361 | -28.1983 ± 4.8467 | -37.1095 ± 9.9571 | -54.1646 ± 16.4342 | -20.0544 ± 9.1451 |
| one_move_MPC minus RL1 | -26.5679 ± 4.6462 | -26.4988 ± 4.5361 | -26.6371 ± 4.8467 | -36.4965 ± 9.9571 | -54.1864 ± 16.4342 | -18.8066 ± 9.1451 |
| BC_MPC_student_L1 minus RL1 | -27.7430 ± 4.7566 | -27.5583 ± 4.6293 | -27.9277 ± 5.0078 | -37.1943 ± 10.0228 | -54.2041 ± 16.8655 | -20.1844 ± 8.9269 |
| own_skip6 minus RL1 | -11.1270 ± 4.6462 | -10.1834 ± 4.5361 | -12.0706 ± 4.8467 | -25.0092 ± 9.9571 | -41.6055 ± 16.4342 | -8.4130 ± 9.1451 |
| L0_MPC_matched minus BC1 | 1.9053 ± 0.1353 | 1.8172 ± 0.2053 | 1.9934 ± 0.1618 | 5.8233 ± 0.1057 | 7.7214 ± 0.4424 | 3.9252 ± 0.3045 |
| L_MPC_matched minus BC1 | -0.2130 ± 0.1353 | -0.1554 ± 0.2053 | -0.2707 ± 0.1618 | 0.0848 ± 0.1057 | 0.0396 ± 0.4424 | 0.1301 ± 0.3045 |
| one_move_MPC minus BC1 | 1.1751 ± 0.1353 | 1.0595 ± 0.2053 | 1.2906 ± 0.1618 | 0.6978 ± 0.1057 | 0.0177 ± 0.4424 | 1.3778 ± 0.3045 |
| own_skip6 minus BC1 | 16.6160 ± 0.1353 | 17.3749 ± 0.2053 | 15.8571 ± 0.1618 | 12.1850 ± 0.1057 | 12.5986 ± 0.4424 | 11.7715 ± 0.3045 |
| L0_MPC_matched minus ArchB1 | -2.3128 ± 1.5215 | -2.3388 ± 1.5056 | -2.2869 ± 1.5428 | 4.8501 ± 2.8299 | 7.0294 ± 2.4166 | 2.6708 ± 3.2519 |
| L_MPC_matched minus ArchB1 | -4.4312 ± 1.5215 | -4.3115 ± 1.5056 | -4.5510 ± 1.5428 | -0.8884 ± 2.8299 | -0.6524 ± 2.4166 | -1.1244 ± 3.2519 |
| one_move_MPC minus ArchB1 | -3.0431 ± 1.5215 | -3.0965 ± 1.5056 | -2.9897 ± 1.5428 | -0.2754 ± 2.8299 | -0.6742 ± 2.4166 | 0.1234 ± 3.2519 |
| BC_MPC_student_L1 minus ArchB1 | -4.2182 ± 1.4450 | -4.1560 ± 1.3150 | -4.2803 ± 1.5767 | -0.9732 ± 2.7261 | -0.6919 ± 2.1260 | -1.2545 ± 3.3363 |
| own_skip6 minus ArchB1 | 12.3978 ± 1.5215 | 13.2189 ± 1.5056 | 11.5768 ± 1.5428 | 11.2118 ± 2.8299 | 11.9067 ± 2.4166 | 10.5170 ± 3.2519 |
| Restricted MPC minus RL0 | -28.0253 ± 9.5091 | -28.0872 ± 10.0069 | -27.9634 ± 9.0147 | -26.8590 ± 7.5001 | -32.4337 ± 13.3625 | -21.2843 ± 3.0911 |
| Restricted MPC minus BC0 | 0.0017 ± 0.0678 | 0.0814 ± 0.1195 | -0.0780 ± 0.0174 | 0.4596 ± 0.4142 | 0.1674 ± 0.7428 | 0.7517 ± 0.1827 |
| Restricted MPC minus ArchB0 | -1.8875 ± 1.8689 | -1.7231 ± 1.5867 | -2.0518 ± 2.1637 | 5.0169 ± 0.8842 | 7.2390 ± 0.3485 | 2.7948 ± 1.5504 |
| MPC live W + V | 1.4953 ± 0.0000 | 1.4402 ± 0.0000 | 1.5504 ± 0.0000 | 3.2669 ± 0.0000 | 4.9992 ± 0.0000 | 1.5346 ± 0.0000 |
| RL live W + V | 2.1586 ± 16.4462 | 2.4749 ± 17.2172 | 1.8423 ± 15.6819 | -3.8537 ± 19.4801 | -11.6314 ± 31.5214 | 3.9241 ± 9.9378 |
| Retention margin | 0.4929 ± 13.8098 | 0.7680 ± 14.3564 | 0.2179 ± 13.3249 | -9.1028 ± 14.6433 | -20.1945 ± 22.3869 | 1.9889 ± 10.8287 |
| BC live W + V | 1.5009 ± 0.1103 | 1.3408 ± 0.1716 | 1.6610 ± 0.0491 | 2.8800 ± 0.1092 | 4.6232 ± 0.2355 | 1.1367 ± 0.2385 |
| BC retention margin | 0.2089 ± 0.0676 | 0.1577 ± 0.1416 | 0.2601 ± 0.1556 | 0.7729 ± 0.3518 | 1.4085 ± 0.9118 | 0.1374 ± 0.4368 |
| ArchB live W + V | -2.2514 ± 1.9637 | -2.3752 ± 1.7845 | -2.1277 ± 2.1431 | -1.6486 ± 1.8346 | -0.5751 ± 2.2122 | -2.7222 ± 2.3703 |
| ArchB retention margin | -2.1201 ± 1.6142 | -2.1938 ± 1.4950 | -2.0463 ± 1.8005 | -4.7576 ± 2.6734 | -6.3550 ± 2.6141 | -3.1602 ± 2.7818 |

### Retention and negative controls

Retention divides the paired live gain by the matched MPC gain within each seed. A nonpositive denominator leaves the ratio undefined. Fixed and split are restricted minus live costs. Shuffle loss is shuffled minus live. Residual is restricted minus shuffled. All four control columns use seconds per passenger.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 | Fixed | Split | Shuffle loss | Residual |
|---|---|---|---|---|---|---|---|
| RL | -78.627% ± 255.177% | -182.888% ± 291.427% | 132.406% ± 285.326% | -23.5954 ± 53.9104 | -23.6587 ± 54.0485 | 0.2455 ± 0.7892 | -4.7576 ± 14.0263 |
| BC | 93.469% ± 6.131% | 98.335% ± 11.870% | 83.619% ± 11.509% | -1.9755 ± 6.7445 | -1.9755 ± 6.7445 | 6.8917 ± 0.3692 | -1.5279 ± 0.1825 |
| ArchB | -2.907% ± 46.587% | -2.728% ± 34.030% | -3.268% ± 73.299% | -1.8212 ± 7.3539 | -1.8212 ± 7.3539 | 5.4825 ± 2.8280 | -5.6493 ± 3.3443 |

Matched MPC shuffle loss was 7.4822 ± 0.0000 s/pax. Residual gain was -1.7438 ± 0.0000 s/pax.

Anchored retention below caps the restricted learner’s mean cost at the matched restricted MPC mean in each stratum. This prevents a weak restricted twin from inflating the gain. Both raw and anchored retention must reach 80% in the pooled stressed sample, H360 and H600. A nonpositive matched MPC gain fails the gate.

| Pair (ArchB = paired-branch simulator RL) | Stressed | H360 | H600 |
|---|---|---|---|
| RL | -546.677% ± 173.515% | -605.103% ± 213.937% | -428.417% ± 240.967% |
| BC | 93.385% ± 5.995% | 95.553% ± 9.377% | 83.619% ± 11.509% |
| ArchB | -2.907% ± 46.587% | -2.728% ± 34.030% | -3.268% ± 73.299% |

### Held-out Panel A diagnostics and CPU latency

| Policy (ArchB = paired-branch simulator RL) | Start MAPE | Start bias | Core balanced sign | Core paired MAE | Mean regret | Stationary balanced sign | Stationary paired MAE |
|---|---|---|---|---|---|---|---|
| RL1_hybrid | 3.597% ± 1.946% | -5.6909 ± 18.3052 | 53.898% ± 10.080% | 2.3874 ± 0.3318 | 0.4819 ± 0.1448 | 53.724% ± 10.938% | 2.4317 ± 0.3704 |
| ArchB_L1 | 1.849% ± 0.564% | -10.2925 ± 6.1234 | 63.230% ± 3.407% | 0.8638 ± 0.1128 | 0.2304 ± 0.0715 | 65.211% ± 3.721% | 0.7982 ± 0.1089 |

Round 3B reported −27.74 s/pax on reference actions. The selected offline RL1 checkpoints now have a mean post-fit residual of -1.7252 ± 1.3185 s/pax on reference actions and -1.7533 ± 1.3090 on other actions. At the same Round 3E weights, the previous subtraction gives -17.6340 ± 4.6982 s/pax on reference actions. Matching the continuation and subtraction removes the algebraic expectile–mean shift. Finite samples, value error and the behavior mixture can still give a nonzero reference mean. Only the paired forks compare actions at the same state.

CPU measurements are in milliseconds with 1,000 warm requests per controller per seed.

| Controller (ArchB = paired-branch simulator RL) | Cold | p50 | p95 | p99 | Max | Missed |
|---|---|---|---|---|---|---|
| L_MPC_matched | 1.7211 ± 0.2691 | 0.4146 ± 0.0205 | 1.0085 ± 0.0336 | 1.1199 ± 0.1221 | 1.5026 ± 0.3596 | 0.0000 ± 0.0000 |
| one_move_MPC | 0.4092 ± 0.0078 | 0.2733 ± 0.0056 | 0.3634 ± 0.0076 | 0.4708 ± 0.0742 | 1.1741 ± 1.0608 | 0.0000 ± 0.0000 |
| BC_MPC_student_L0 | 1.7564 ± 0.6635 | 0.4649 ± 0.0089 | 0.5722 ± 0.0392 | 0.7296 ± 0.1126 | 1.3031 ± 0.5874 | 0.0000 ± 0.0000 |
| BC_MPC_student_L1 | 0.7103 ± 0.0309 | 0.4379 ± 0.0055 | 0.5505 ± 0.0298 | 0.6785 ± 0.0953 | 0.8063 ± 0.0871 | 0.0000 ± 0.0000 |
| RL1_hybrid | 0.6941 ± 0.0276 | 0.4293 ± 0.0067 | 0.5437 ± 0.0290 | 0.6690 ± 0.0800 | 1.0091 ± 0.3155 | 0.0000 ± 0.0000 |
| ArchB_L1 | 0.6170 ± 0.0129 | 0.4249 ± 0.0047 | 0.5366 ± 0.0247 | 0.6450 ± 0.0883 | 0.7977 ± 0.1260 | 0.0000 ± 0.0000 |

### Native parity and paired-branch training costs

SUMO 1.25.0 matched 216/216 episodes. The visit difference count was 0/241,920 and the passenger difference count was 0/967,680. Maximum absolute ΔY was 0.000000000 s/pax. The native checks found 0 premature departures, 0 missed alightings, 0 teleports and 0 warnings.

Training costs sum all four independent paired-branch fits for every seed. The base and validation counts include repeated use of the same authorized days across fits. Wall seconds are summed over parallel jobs. This invocation took 1,947.84 s before rendering.

| Arm (ArchB = paired-branch simulator RL) | Base episodes | States | Suffixes | Vehicle s | Decisions | Equivalent episodes | Val episodes | Val vehicle s | Val decisions | Updates | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchB total | 288 | 18,432 | 100,006 | 2,793,692,618 | 31,344,170 | 30,736.38 | 1080 | 98,177,094 | 1,088,640 | 108,000 | 8,998.85 |

### Side-by-side gate decisions

RL uses unbranched trajectories, BC uses supervised MPC labels, and ArchB uses paired-branch simulator RL. BC has no value or counterfactual difference target. N/A marks those two inapplicable gates. Each cell lists seed results in order 42, 43, 44, followed by the all-seed decision. The engineering comparison, strict zero completion loss and shuffle test are reported separately from point superiority and the 0.10 pp completion bound. Independent review remains outstanding.

| Roadmap gate or diagnostic (ArchB = paired-branch simulator RL) | RL | BC | ArchB |
|---|---|---|---|
| Physical integrity | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Matched MPC gain > 0 in both panels | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** | PASS / PASS / PASS → **PASS** |
| Learned live gain > 0 in both panels | FAIL / FAIL / PASS → **FAIL** | PASS / PASS / PASS → **PASS** | PASS / FAIL / FAIL → **FAIL** |
| Raw and anchored retention ≥ 80% pooled, H360 and H600 | FAIL / FAIL / FAIL → **FAIL** | FAIL / PASS / PASS → **FAIL** | FAIL / FAIL / FAIL → **FAIL** |
| Day-shuffle falsification | FAIL / FAIL / FAIL → **FAIL** | PASS / PASS / PASS → **PASS** | PASS / FAIL / FAIL → **FAIL** |
| G_learn ≥ 0 vs full MPC | FAIL / FAIL / FAIL → **FAIL** | FAIL / FAIL / FAIL → **FAIL** | FAIL / FAIL / FAIL → **FAIL** |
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

### Round 3E verification

- **P0-01** All 64,512 learned placebo decisions preserved the recipient's local vector, four own-line slots and their validity bits byte for byte across live, shuffled and restricted views.
- **P1-01** Each of the 9 retention decisions requires positive matched MPC gains and six nonnegative margins. Each seed's scorecard shows the raw and anchored margins for the pooled stressed cells, H360 and H600.
- **P2-02** In 9/9 learned pairs, both checkpoints ran with the restricted mask and a trap donor on 32 training observations without calling it.
