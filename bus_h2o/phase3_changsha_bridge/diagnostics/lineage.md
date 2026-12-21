## Panel 1. What the four projects share

The two Zhang et al. studies share authors and a holding-control question. Only the [offline study](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) uses the Changsha SUMO inputs. The [categorical SAC study](https://academic.oup.com/tse/article/8/2/tdag005/8530551) uses a separate Python corridor.

| Evidence | Original setting | What was verified here | Boundary for Route A |
|---|---|---|---|
| [tdag059, Tables 2–6](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) | 12 directional services, 389 trips, ten 18,000 s SUMO episodes per checkpoint. WSRL selected return −710,544 ± 17,162. WSRL completed-leg time 1,266 ± 18 s, schedule 1,167 ± 11 s. | Reaggregated 3,220 frozen episodes and checked every selected, final and rule mean and SD for six metrics. Checkpoint labels split across some shards. | The 24,000 s bridge uses common controls, demand perturbations and strict sensors. Its starting score borrows the completed-leg definition. |
| [tdag005, abstract and §§4–5](https://academic.oup.com/tse/article/8/2/tdag005/8530551) | Shared categorical SAC on a bidirectional line. Approximate shaped returns −430k versus −530k. | Four workbooks, 28 raw implementation fields. The single archived reward value lacks a run identity and the model directory has no policy weights. No numerical reproduction of that paper is claimed. | No Changsha OD, map, action stream or comparable passenger-time endpoint. |
| Frozen H2Oplus `e5f1f4fb` | Historical v19/v20 on the same map, different traffic and passenger seeds. | Verified five parent checkpoint digests and recomputed the historical reserve scores from Git-verified episode records. | Replacing the realized-demand sensor or replaying holds on changed stop times would change the policy experiment. |
| Route A `c9acb2cf` | Strict event timing, causal arrival prior, full entry cohort. | Rebuilt private nominal XML for both blocks, all three demands and both horizons. | Only the matched controller comparisons enter Panel 2. No Changsha RL fitting. |

### Input lineage and SHA-256

The offline working copy's `eval_revision_metrics.py` selects `sumo-rl/_standalone_f543609/SUMO_ruiguang`. It also reads `offline-sumo/env/network_data/a_sorted_busline_edge.xml`, verified against the matching map below. Route A resolves the separate `sumo-rl/SUMO_ruiguang` tree. The Git snapshots reference external data. For frozen master the evidence is the archived runtime input, demand-source and source-code hash dictionaries. The v19 and v20 development records cover 14 files. The v20 formal records also cover the edge map. The two Git branches have identical archive blobs.

| Shared source path under SUMO_ruiguang | SHA-256 in both trees and historical records |
|---|---|
| `b_network/3_bus_station.add.xml` | `5dc252e76de744add0b6e4d561536546da91a4de83829b5e668360cded29c909` |
| `b_network/5g_changsha_bus_network_with_signal_d.net.xml` | `498b59d067d94b44ff5f204e1fd3df1860d29ad74dfe5586cc71713a7b1cdd9b` |
| `c_social_vehicle_rou/5_design_social_vehicle.rou.xml` | `a9a03ad19c3fb33f4834c908054de314760c5eddf099ec25f4a34f6aa029b8d3` |
| `c_social_vehicle_rou/5_design_social_vehicle_add_addline_lesscar.rou.xml` | `71ee6c18edfcc661f6a7f6d2753b041345c79ce8640025a8f9109e7f2bb62101` |
| `d_bus_rou/2_bus_timetable.rou.xml` | `d3a95542ec58c6347e42b59f0e7839b1f78ff4e13f753eaacebef3bed2b8c680` |
| `e_passenger_rou/3_modified_period_workday_passenger_VC_0805.rou.xml` | `ed15a19b482a2b8e31180ce42cce86f9daa496597de1e596dca9dc72146b859d` |
| `e_passenger_rou/3_modified_transfer_passenger_0805.rou.xml` | `053498bc893e6d79da7efd5eaae96bdf747dcccf865eb5515983d9c8f05c50a0` |
| `online_control/control_sim_traci_period.sumocfg` | `49b2b97e0e6ea41af100cfe5cc169f75f98eca5a7d6540a9b77e62c434c07023` |
| `online_control/initialize_obj/save_obj_bus.add.xml` | `1d12e7e8bcbe552a98757da85ba05a2e7f3232649d017f2e625c25918476a1dd` |
| `online_control/initialize_obj/save_obj_lane.add.xml` | `6d083e597fc8b19cfde874488a4c0921abee738ea3ea1ba1f154611f7f9ccc03` |
| `online_control/initialize_obj/save_obj_line.add.xml` | `3436791192adf67e927873637a61718471dabe1afc03b1b679db4ba0327560aa` |
| `online_control/initialize_obj/save_obj_passenger.add.xml` | `405b6e0d8dd00fe5b03aecd4d67d58076bf33d0c68bc05b1a807ff4aa76fd3ef` |
| `online_control/initialize_obj/save_obj_signal.add.xml` | `4ee961a5d9263b9fc2c8e5ced272f7bb06c80636ffe15bf2b7fae0fa013a4240` |
| `online_control/initialize_obj/save_obj_stop.add.xml` | `afd2d4099971465258e5acc86943ae34ef9191638b72665516b4888687c392b8` |
| `online_control/intersection_delay/a_sorted_busline_edge.xml` | `7d26e30d1a1b81a4a94363dfd6788566ba746a4deb8fef5d73fbca8e051d2332` |

These are the source bytes. The v20 passenger realizations use their own jittered files. The JSON records all historical realization digests and 144 direct checks against cached XML. Route A also rewrites the timetable, bus, line and passenger objects in temporary directories. Finite service preserves the original launches even though the XML serialization changes. Continued service adds 144 launches and background riders. The next table gives the nominal bridge inputs at the published schedule. Shock and dispatch variants are separate from this inventory.

| Block | Demand | Trips | Core + background | Direct XML SHA-256 | Transfer XML SHA-256 |
|---|---:|---:|---:|---|---|
| 9101 | 0.75 | 389 | 11340 + 0 | `b2c4ba57eda9f3863b3043570d2393f65980f2f286d992d4fd43c11abe8070bf` | `6254d73ba08046f0e92b720b8f3b2ee5187112ab2fe9c02cc996bce6815546b8` |
| 9101 | 0.75 | 533 | 11340 + 6826 | `9cc7a080d2ae8d8c9873635b0b19fd1030d8192b13a8f39fd43d79937693a5ff` | `a18b1f8ed3f92135bb73893c81e9a3083787d64d8d8c8a5f1ccbc1db7d05f9ee` |
| 9101 | 1.00 | 389 | 15079 + 0 | `639204230e74c258798391339a0bb85eada04b9352c26e1424f8e9a6299a4fdc` | `3d8d252eb70a12f899fcb8e9584433c142541e20f5bba25e694f33f9ce5f6677` |
| 9101 | 1.00 | 533 | 15079 + 9066 | `406c4e08d69aac4f76711989c784fc62a82dfba3ac56eb7ef86de17522e5b79b` | `d2178d2688e3e266e2e6ee97840a2b7a6001a66d6b909b774444f7217df72b94` |
| 9101 | 1.25 | 389 | 18741 + 0 | `088725b50598a04cdffb0520b11b28e0cd196abf4f18054f0d917eae061f2993` | `7195787d8c8451012f28fcf354514e040816347c47a6df9aebd8000a1b460483` |
| 9101 | 1.25 | 533 | 18741 + 11346 | `511ab1c8a92ffed9859d3df9051ecb2317b864916300ac26b7aedfefbc122bbf` | `f9f12625c80ddae08391f8f4febadeacf01d511c49e95556131175d376fdf919` |
| 9102 | 0.75 | 389 | 11310 + 0 | `b266a585926fbf22a08b7bcd1759dd9a3f0944e5d2ec6b3c3e5f9e728801f25d` | `7c1f4fe60a8b81f5410617a8e1b609a40b61298c96d0abcfca7721b461e32275` |
| 9102 | 0.75 | 533 | 11310 + 6798 | `46e3fcd3370cf7dc3a91539dafff644689664b0acc9ae93e1ce55fe699a17085` | `888223dc7498b3fcac1ddab5d9d0f0a3e4702614d92c6cfe6d2d8b0939a46363` |
| 9102 | 1.00 | 389 | 15079 + 0 | `6596842454bb9d731612cdf7a3f792420fa90731a4f93fdec5e0a2399ef49c91` | `c088c4bcec5fb81c35a1086daa8e9ea1b82f136442c5428bf5e6b8d584c7ece0` |
| 9102 | 1.00 | 533 | 15079 + 9092 | `de78b699c4f8e6fa09ecc61545597f765d595a4677e9ae76135dc06e2d3edf67` | `e0ebb0946d6edcd9206f0e31fdbbb07af4e9e5020148e62bb3d89ab85e4b4132` |
| 9102 | 1.25 | 389 | 18796 + 0 | `e5dee70dfb5445b77c2fa6cc7b727f942bc8b05939ff62d84b537b7d583bcb60` | `e35f61802367bbc4a8550649ac7739f8e97ed186b9a357129d91690c91a62074` |
| 9102 | 1.25 | 533 | 18796 + 11292 | `e4e3379d139895896dfd6c4fcec9dd5b81666277ebb8633948233e36642a41b6` | `bb92e526d86e86195c5f78c16c5716696fb04c0ace7a380e7dc5db9de7f7b062` |

- The 389-trip timetable has SHA-256 `68d1384f2cb7b29ddbd56f9e8f9d623aea2b971f64e03dcad5189a8a3d9c9d69`.
- The 533-trip timetable has SHA-256 `8d48cd3b1c4310b27a23b66b527dbdb22d4e0e12cd144926bd9d756a68ecbf18`.

The separate corridor repository contains no SUMO configuration, network or route XML. Its first worksheet in each workbook gives the following counts excluding the header.

| Python corridor input | Rows | SHA-256 |
|---|---:|---|
| `env/data/passenger_OD.xlsx` | 280 | `a3f19134c14e0930cf8ed0da500b1d7ebfacc2b88676df56049817a10badc59b` |
| `env/data/route_news.xlsx` | 42 | `64b834622655060e749c8990634ef7822020999ede0eed24d1c578d5c27b922b` |
| `env/data/stop_news.xlsx` | 22 | `fd5e83e64a1320294e0f7221e40a97fb873a403564eac50a7b77c9ea15afc9d6` |
| `env/data/time_table.xlsx` | 262 | `f70185306a48ba52b264026706980cd5b7e66b9096c43b57718081e9a54fd1f8` |

### Frozen episode reconstruction

Source `offline-sumo/experiment_output/revision_hold_v3_20260718/analysis/full_episode_eval_data.csv`, SHA-256 `c1ac31de1ab8d4f77d4b199c42d15e5f951a3e31683d387833dbf291c1e37297`. All 2,970 learned episodes reached 18,000 s. Each of the five rules had ten SUMO seeds with five identical policy-seed checks apiece. The independent rule sample size is ten. The reconstruction reads the working copy's v3 manifests and shards directly. It runs no sibling code or checkpoint. The JSON records the source hashes, including files outside the sibling's committed HEAD.

**Checkpoint grouping affects selected results.** `scripts/analyze_revision_results.py` reads shards separately, then groups by `checkpoint_label`. Purely numeric files infer integers. Files containing `final` infer strings. One epoch can consequently have two group means. The observed 313 groups collapse to 297 complete ten-seed groups after matching on the text label. 6 training runs selected partial seed sets. For WSRL seed 42 and online SAC seed 456, the selected epoch 300 fragment included only SUMO seed 2031. All retained shard metrics reconcile with the full-episode file. This difference arises during aggregation.

Published values come from [Tables 3 and 4](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5). Literal columns preserve the shard-derived types. The ten-seed sensitivity joins the two fragments before maximizing the training seed's mean return. Both use the same episodes. Final checkpoints and rule results have no such split. Bracketed dispersion is the sample SD across training seeds. Times are seconds per completed leg.

| Method | Seeds | Published selected / final | Literal selected [SD] | Ten-seed selected [SD] | Literal final | Selected W+V, literal / ten-seed |
|---|---:|---:|---:|---:|---:|---:|
| BC | 5 | -1,209,223 / -1,449,793 | -1,209,223.2 [204,750.5] | -1,209,223.2 [204,750.5] | -1,449,792.8 | 1227.74 / 1227.74 |
| CQL | 5 | -1,017,335 / -1,137,603 | -1,017,335.3 [28,608.6] | -1,017,335.3 [28,608.6] | -1,137,602.6 | 1253.32 / 1253.32 |
| OnlineSAC | 5 | -789,432 / -796,868 | -789,432.5 [31,164.9] | -794,659.1 [32,322.3] | -796,868.2 | 1357.87 / 1361.23 |
| RE-SAC | 5 | -727,432 / -735,626 | -727,431.9 [5,256.5] | -727,431.9 [5,256.5] | -735,625.5 | 1260.47 / 1260.47 |
| RLPD-0.25 | 3 | Sensitivity | -741,321.6 [1,894.2] | -741,916.5 [1,098.1] | -746,556.8 | 1263.44 / 1262.43 |
| RLPD-0.50 | 5 | -729,183 / -740,084 | -729,183.0 [19,676.3] | -729,183.0 [19,676.3] | -740,083.5 | 1282.75 / 1282.75 |
| RLPD-0.75 | 3 | Sensitivity | -736,652.8 [30,168.8] | -736,652.8 [30,168.8] | -739,924.6 | 1259.21 / 1259.21 |
| RLPD-E10 | 5 | -722,980 / -732,784 | -722,979.6 [10,870.1] | -726,276.1 [7,249.0] | -732,784.0 | 1258.87 / 1260.04 |
| RLPD-E10-UTD4 | 5 | Sensitivity | -692,068.8 [13,941.0] | -695,370.5 [9,160.2] | -701,401.0 | 1273.44 / 1273.05 |
| WSRL | 5 | -710,544 / -730,584 | -710,543.9 [17,161.7] | -715,695.5 [10,903.0] | -730,584.0 | 1265.82 / 1266.32 |
| WSRL-E10 | 5 | -772,436 / -778,954 | -772,436.2 [19,491.9] | -772,987.2 [18,746.2] | -778,953.6 | 1260.93 / 1260.72 |

The implementation uses BC imitation, CQL with twin critics and RE-SAC with ten critics, a mean minus two standard deviations penalty and a 0.005 cloning term (100,000 offline steps). Online SAC starts from scratch. WSRL uses a seed-matched 100,000-step advantage-weighted regression warm start. RLPD draws 50% offline samples in its primary replay batches. Their online budgets are 30,000 SUMO decisions. E10 denotes ten critics, UTD4 four updates per new decision. The 0.25 and 0.75 RLPD rows vary the offline fraction. The JSON gives each script and seed from `manifest/train_jobs.json`.

| Rule | Return | W | V | W+V | Recorded legs | TraCI arrivals |
|---|---:|---:|---:|---:|---:|---:|
| adaptive_headway | -731,430.13 | 306.36 | 925.66 | 1,232.02 | 711.90 | 12,560.10 |
| daganzo | -739,124.50 | 301.35 | 926.77 | 1,228.12 | 708.10 | 12,555.40 |
| heuristic_best | -755,663.58 | 299.28 | 936.54 | 1,235.81 | 706.10 | 12,491.10 |
| nohold | -1,653,989.10 | 311.08 | 860.11 | 1,171.18 | 731.30 | 12,666.00 |
| schedule_hold | -1,636,082.25 | 310.95 | 856.41 | 1,167.37 | 732.40 | 12,672.10 |

### Observation, action and outcome contracts

**tdag059.** The offline HDF5 SHA-256 is `f0d9613798b82f868f56c68981fe201a2ce6d9e6d2308ae01ee0c6db88566c49`, matching `paper/revision_evidence_map.md`. It has 3,374,285 transitions and 307,372 observations later than 18,000 s (maximum 22,970 s). No terminal or timeout flag is set. The evaluation horizon therefore does not describe all training rows.

Input order in `env/envs/sumo_gym_env.py` and `eval_revision_metrics.py` is line, bus, within-line stop ordinal, hour index, direction, forward headway, backward headway, waiting, line headway, base dwell, sim time, dynamic forward target minus headway if present else 0, co-line forward headway, co-line backward headway, segment mean speed, previous raw action for same bus else 0. The five category cardinalities are 12, 389, 47, 7 and 2. The 16 raw values become 39 embedding coordinates plus 11 numeric values in `agents/model.py`. The 533-trip configuration exceeds the bus vocabulary. Unknown-ID substitution would conflate buses.

Legacy action timing uses the first eligible stop tick at or after predicted exchange `4 + max(1.5 alighters, 2.5 boarders)`. The bridge skips isolated buses, uses the follower's last recorded forward gap or target, and sets the duration to base plus `clip(30a+30,0,60)` seconds with speed factor 1. Same-bus transitions close at the next distinct station. Return sums those next-event rewards and omits unmatched final actions. Let H and T denote the observed and target headways.

`d_i=abs(H_i-T_i), w=d_f/(d_f+d_b+1e-6), R=T_f/max(T_b,1e-6), P_i=20*tanh((d_i-0.5*T_i)/30) if present and T_i>0 else 0. -w*d_f-(1-w)*d_b-abs(H_f-R*H_b)/(1+R)-max(0,P_f+P_b). One neighbor gives -d_i-max(0,P_i), neither gives -50.`

A leg requires six native fields, numeric board, alight, wait and travel values, and nonnegative wait and travel times. The total averages recorded wait plus `max(0,alight−board)` over such records. A completed transfer leg can count even if the journey is unfinished. A TraCI fallback exists if the native list is empty.

**The archived record set is unusually small.** Across 3,220 rows the number of distinct people with a recorded leg equals the leg count exactly. The native count ranges from 612 to 738 against 12,062 to 12,758 TraCI person arrivals and 15,079 registered people. The sibling bridge removes arrived people before its ten-second passenger update and stores their elapsed time separately. It never calls `passenger_end` to append final legs. The active-passenger updater records a leg on an observed return to a stop. Aggregate counts alone cannot identify every recorded journey. Strict Route A's legacy path appends final on-bus arrivals directly (`bus_h2o/sumo_env/rl_bridge.py`, lines 1246–1266). Native Step 0 in Panel 2 instead copies the ten-second active-rider sampling rule on the strict 24,000 s trajectory. A second ledger counts all observed completed legs. Neither replays the published 18,000 s experiment.

The [printed adaptive formula](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) clips `0.75 e_f − 0.35 e_b` to 0–60 s for `e=T−H`. The implementation rectifies each deficit first. For deficits 10 and −20 s the printed hold is 14.5 s and the implemented hold is 7.5 s. The schedule rule instead clips scheduled arrival minus actual arrival before dwell. The reference heuristic clips the forward deficit when a leader exists. The Daganzo-inspired variant scales it by 0.6.

**tdag005.** [Sections 4 and 5](https://academic.oup.com/tse/article/8/2/tdag005/8530551) describe bus, station, time period, direction, two headways and segment velocity. The supplied shared SAC implementation embeds the first four categories. Its actual observation is bus, last station, floor(t/3600), direction, Hf, Hb, 1.5*queue_next + segment_length/speed_limit, 21 directional speeds. Trips are spaced 360 s apart per direction with a 180 s offset. The last workbook launch is at 46,980 s. Demand updates every 20 s and speeds every 300 s. Reverse-direction OD at X13–X15 is multiplied by 0.4. An eligible bus receives 0–60 s extra dwell after modeled service `4+max(alighters,2 boarders)`. Replay pairs different stations of the same bus. The episode ends when all trips have launched and no buses remain on route.

`d_i=abs(H_i-360), w=d_f/(d_f+d_b+1e-6), -w*d_f-(1-w)*d_b-0.5*abs(H_f-H_b)-20*I(max(d_f,d_b)>180). One neighbor uses -d_i before the same outlier test. Cases with neither neighbor are skipped.`

### Frozen H2Oplus compatibility

The v7 HDF5 SHA-256 is `6724dc9fd00f983d93fe5216bf559ccbdf4bbb70f1f31b7fc1b5146387b93899`. Its 3,284,718 chronological transitions encode 245 raw and 229 canonical fields. Five global fields cover time, simultaneous decision count, within-batch index and network waiting and onboard counts. Each of 16 slots carries activity, line, station, two gaps and targets, stranded and onboard counts, eligible arrival rate, base dwell, presence flags, capacity and previous action. Capacity enters the normalized ratios. The JSON lists exact order and scales. Reward integrates negative `2W+V` between consecutive network decisions. Historical Y divides accrued generalized seconds by departed passengers. The table recomputes it from W and V in every reserve and parent episode, then averages episodes equally.

| Historical archive | SUMO seeds | Reserve | Episodes | Y per departed passenger | Completion |
|---|---|---|---:|---:|---:|
| v19_completion_safety | 7301–7303 | baseline | 45 | 2397.2128 | 96.6927% |
| v19_completion_safety | 7301–7303 | quarter-load-fifty | 45 | 2318.2135 | 97.0464% |
| v19_completion_safety | 7301–7303 | quarter-load-sixty | 45 | 2310.3856 | 97.1135% |
| v20_full_control | 7501–7503 | baseline | 45 | 2400.4491 | 96.6701% |
| v20_full_control | 7501–7503 | quarter-load-sixty | 45 | 2313.5019 | 97.1003% |
| v20_formal_confirmation | 8101–8110 | baseline | 150 | 2484.8581 | 96.1849% |
| v20_formal_confirmation | 8101–8110 | quarter-load-sixty | 150 | 2392.7342 | 96.6504% |

The frozen v19 reserve reuses v14 actors trained with 25,000 simulator events and a v17 20 s floor. v20 wraps v19. The quarter-load guard requires a leader, no active follower, positive estimated arrivals, at most 25% load and progress in [0.15,0.75) of 24,000 s. Frozen `rl_bridge.py` lines 483 and 1193–1230 obtain the rate from the evaluation day's entire OD list. `sim_obj/stop.py` lines 43–59 bin even later entries by hour. Reusing that feature would expose future demand. Substituting the causal prior or changing the progress denominator alters a guard input. No archived row covers block 9101. The causal A2 arm uses physical headways and the frozen prior and must be identified separately from these actors.

**Route A.** Each registered journey contributes all observed waiting at twice weight and all observed riding once, including unfinished riders. For service v2 the action follows observed serial exchange with due exits resolved, a four-second minimum dwell and protection through three seconds after the last exchange. The controls use physical headway feedback, except zero and the independent schedule rule. Headway inputs include the observed gaps, targets and presence flags. A2 adds causal rate and load. MPC shares line, trip, stop, clock, launch, headway, h_H, overlay, budget, handover slack and downstream prior. L0 imputes corridor inputs. L uses load, speed, queues, recent eligible arrivals and competing service ETAs. The JSON includes source paths for each contract. The bridge isolates accounting, door service and continuation within the common controls. It cannot estimate a change in learning performance between these studies.
